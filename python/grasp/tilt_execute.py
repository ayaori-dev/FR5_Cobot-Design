"""Single hexagon or mixed batch, opt-in only. No automatic recovery."""
import json
import time
from collections import deque
from threading import Thread

import bottom_label as bottom
import cv2
import numpy as np
import rclpy
from rviz_preview import RvizPreview
from fairino_msgs.srv import RemoteCmdInterface
from scipy.spatial import ConvexHull, cKDTree

from camera import Camera, DEPTH_FRAMES, median_depth
from hex_tilt_preview import review
from pick_one import (held_path, scan_specs, check_held, command, gripper_state, opening, perform, pose_check,
                      report_scene_mode, require, verify_live, wait_arrival)
from reconstruction import read_view
from scanning import JOINTS, FlangeFeedback, ScanReplay as Replay, wrist_transform, execute_once, stationary_pose
from silhouette import depth_evidence, project, FREE_SPACE_MARGIN
from tilt_geometry import MARGIN, clearance, parts, check_open_descent, open_pad_hits
from tilt_rviz import Planner, check_closure, flange, plan_cycle, publish_paths


def end_state(legs):
    _, goal, _, tr = legs[-1]
    jt = tr.joint_trajectory
    order = [jt.joint_names.index(name) for name in JOINTS]
    return np.asarray(jt.points[-1].positions)[order], goal


def validate_legs(legs, *, return_front=True):
    require(len(legs) == (6 if return_front else 5), '파지 경로 누락')
    for index, (_, _, jaw, trajectory) in enumerate(legs):
        jt = trajectory.joint_trajectory
        require(len(jt.joint_names) == 6 and set(jt.joint_names) == set(JOINTS)
                and len(jt.points) >= 2 and not trajectory.multi_dof_joint_trajectory.points
                and all(len(p.positions) == 6 and np.isfinite(p.positions).all() for p in jt.points),
                'FR5 팔 6축 전용 경로가 아닙니다.')
        require(0 < jaw <= .93 if index in (2, 3) else jaw == 0., 'AG95 개폐 순서 오류')


def recheck(legs, plane, payload, neighbors):
    """Check the payload and gripper path against neighboring points in mm."""
    # Use the XY footprint throughout the vertical lift, including lateral tolerance.
    faces = ConvexHull(payload[:, :2]).equations
    require(not np.any(np.all(neighbors[:, :2] @ faces[:, :2].T + faces[:, 2] < MARGIN+3, axis=1)),
            '상승 물체 주변에 다른 물체가 있습니다.')
    check_closure(legs[1][1], plane, neighbors)
    scene = np.vstack((neighbors, payload))
    for index, (label, _, angle, trajectory) in enumerate(legs):
        obstacles = scene if index in (0, 5) else neighbors
        pieces = list(parts(angle))
        jt = trajectory.joint_trajectory
        order = [jt.joint_names.index(name) for name in JOINTS]
        for point in jt.points:
            pose = flange(np.asarray(point.positions)[order])
            require(min(clearance(pose, plane, obstacles, pieces)) >= MARGIN,
                    f'{label} 주변 점군 간섭')


class CandidateBlocked(ValueError):
    """A pad-specific rejection before motion, not a camera or scene failure."""

    def __init__(self, message, xyz):
        super().__init__(message)
        self.xyz = xyz


class WristDepthMissing(ValueError):
    """Only missing wrist measurements can trigger another stationary capture."""

    def __init__(self, xyz):
        self.xyz = xyz
        super().__init__(f'손목 깊이 부족 {len(xyz)}점')


def sees_free(xyz, depth, k, distortion, pose, *, report=False, latest=None):
    """Require the full 5x5 depth neighborhood to be beyond each point (metres)."""
    k = np.asarray(k).reshape(3, 3)
    if np.any(distortion):
        maps = cv2.initUndistortRectifyMap(k, np.asarray(distortion), None, k,
                                           depth.shape[::-1], cv2.CV_32FC1)
        depth = cv2.remap(depth, *maps, cv2.INTER_NEAREST)
        if latest is not None:
            latest = cv2.remap(latest, *maps, cv2.INTER_NEAREST)
    valid, uv, z = project(xyz, k, pose, depth.shape)
    free = np.zeros(len(xyz), dtype=bool)
    near = depth_evidence(depth)[1][uv]
    free[valid] = near > z + FREE_SPACE_MARGIN
    if report and not free.all():
        require(valid.all(), '열린 패드 검사 지점이 손목 영상 밖에 있습니다.')
        v, u = uv
        h, w = depth.shape
        require(np.all((v >= 2) & (v < h-2) & (u >= 2) & (u < w-2)),
                '손목 검사 영역이 영상 경계에 걸립니다.')
        # A zero in the 5x5 minimum must not mask a nearby surface elsewhere
        # in the patch, including the latest raw frame.
        offsets = np.arange(-2, 3)
        patch = (v[:, None, None]+offsets[:, None], u[:, None, None]+offsets)
        close = np.zeros(len(z), dtype=bool)
        for image in (depth, latest):
            if image is not None:
                values = image[patch]
                close |= np.any((values > 0) & (values <= z[:, None, None]+FREE_SPACE_MARGIN), axis=(1, 2))
        if close.any():
            raise CandidateBlocked(f'열린 패드 간섭 | 손목 깊이 여유 10 mm 이하 {close.sum()}점',
                                   xyz[close])
        raise WristDepthMissing(xyz[~free])
    return free


def wrist_depth(frames):
    """Fill transient holes, but never let a median hide a new near surface."""
    depth = median_depth(frames)
    latest = frames[-1]
    valid = np.isfinite(latest) & (latest > 0)
    depth[valid] = np.minimum(depth[valid], latest[valid])
    recent = np.stack(frames[-3:])
    depth[~np.any(np.isfinite(recent) & (recent > 0), axis=0)] = 0
    return depth


class WristSyncError(ValueError):
    """No fresh wrist batch ending within the worktable time window."""

    def __init__(self, message, xyz):
        super().__init__(message)
        self.xyz = xyz


def wrist_free(wrist, feedback, front, stamp, xyz, *, after):
    # Buffer alongside verify_live so the last wrist frame stays synchronized
    # with the worktable, even when 15 new frames would take over 250 ms.
    samples = deque(maxlen=DEPTH_FRAMES)
    deadline = time.monotonic() + .5
    reason = '대기 시간 초과'
    while time.monotonic() < deadline:
        pair = wrist.read()
        if pair is None:
            time.sleep(.005)
            continue
        ts = wrist.stamp_ns
        if ts <= after or (samples and ts <= samples[-1][0]):
            continue
        if ts > stamp + 250_000_000:
            reason = f'다음 영상 시차 {(ts-stamp)/1e6:+.0f} ms'
            break
        while samples and ts-samples[0][0] > 2_000_000_000:
            samples.popleft()
        samples.append((ts, pair[1]))
        if ts < stamp or len(samples) < DEPTH_FRAMES:
            continue
        if abs(feedback.clock.now().nanoseconds-ts) >= 500_000_000:
            raise WristSyncError('패드 확인용 손목 영상 시간 불일치', xyz)
        flange, _ = feedback.at_rest(ts)
        pose_check(flange, front)
        for t, _ in list(samples)[:-1]:
            pose, _ = feedback.at_rest(t)
            pose_check(pose, front)
            require(np.linalg.norm(pose[:3, 3]-flange[:3, 3]) <= .001 and
                    np.linalg.norm(pose[:3, :3]-flange[:3, :3]) <= .005,
                    '손목 깊이 수집 중 자세 변경')
        depth = wrist_depth([frame for _, frame in samples])
        if abs(feedback.clock.now().nanoseconds-ts) >= 500_000_000:
            raise WristSyncError('손목 깊이 검증 중 영상 지연', xyz)
        print(f'정면 손목 교차 검증 | {DEPTH_FRAMES}장 중앙값 및 최신 깊이 확인', flush=True)
        return sees_free(xyz, depth, wrist.signature['k'], wrist.signature['d'],
                         flange @ wrist_transform(), report=True, latest=samples[-1][1])
    delta = f'{(samples[-1][0]-stamp)/1e6:+.0f} ms' if samples else '수신 없음'
    raise WristSyncError(f'손목 깊이 동기화 실패 | {len(samples)}/{DEPTH_FRAMES}장, '
                         f'마지막 수집 시차 {delta}, {reason} | 기준 0~+250 ms', xyz)


# Extra area to verify from the front, never an allowance for actual overlap.
PAD_PRECHECK_MM = 1.


def vertical_target(folder, goal, model, edges, live, confirm):
    """Never filter model or neighbors. Resolve only repeated worktable artifacts."""
    check_open_descent(model, goal)
    hits = open_pad_hits(live, goal, margin_mm=PAD_PRECHECK_MM)
    if hits.any():
        xyz = live[hits]/1000
        # Only the original target's depth discontinuities can explain spill.
        distance = cKDTree(edges).query(xyz)[0]
        require(np.all(distance < FREE_SPACE_MARGIN), '열린 패드 경로에 기존 깊이 경계 밖의 점 감지')
        votes = np.zeros(len(xyz), dtype=int)
        for name in ('front', 'right', 'left', 'top'):
            with np.load(folder/f'{name}.npz') as view:
                votes += sees_free(xyz, view['depth_m'], view['k'], view['d'], view['base_T_optical'])
        if np.any(votes < 2):
            raise CandidateBlocked('열린 패드 간섭 | 저장 손목 2시점 검증 실패', xyz[votes < 2])
        free = confirm(xyz)
        require(np.all(free), f'열린 패드 간섭 | 현재 손목 영상에서 {np.count_nonzero(~free)}점 미확인')
        print(f'열린 패드 | 경계 {PAD_PRECHECK_MM:g} mm 포함 {len(xyz)}점 모두 저장 손목 2시점 이상 및 현재 손목에서 빈 공간 확인')
    return np.vstack((model, live[~hits]))


def verify_vertical(folder, goal, model, edges, number, observe, confirm):
    """Collect up to three independent synchronized batches before any motion."""
    missing = np.empty((0, 3))
    started = None
    for attempt in range(1, 4):
        observations = observe()
        # A point disappearing from the worktable frame is not proof of clearance.
        live = np.vstack([missing, *(scene[number-1] for scene in observations)]) * 1000
        try:
            target = vertical_target(folder, goal, model, edges, live, confirm)
        except (WristDepthMissing, WristSyncError) as exc:
            if started is None:
                started = time.monotonic()
            # Keep earlier unresolved points across a synchronization miss.
            missing = np.unique(exc.xyz, axis=0)
            if attempt == 3:
                message = f'손목 깊이 3회 검사 실패 | {exc} | 추가 검증 {time.monotonic()-started:.2f}초'
                if isinstance(exc, WristDepthMissing):
                    raise CandidateBlocked(message, missing) from exc
                raise ValueError(message) from exc
            print(f'{exc} | 정지 상태 두 카메라 추가 촬영 {attempt}/2', flush=True)
            continue
        if started is not None:
            print(f'손목 추가 검증 통과 | 추가 촬영 {attempt-1}회, '
                  f'{time.monotonic()-started:.2f}초', flush=True)
        return observations, target


def execute_cycle(motion, send, legs, width, start, front, validate_scene, mode='경사', *,
                  confirmed=False, replacement=None, entry=None, return_front=True, inspection=None, dispatch=None, sorter=None, spec=None):
    validate_legs(legs, return_front=return_front)
    initial = entry if entry is not None else (start, front)

    def ready(state=initial):
        joints, pose = state
        require(np.max(abs(motion.measured()-joints)) < .01, '계획한 연결 또는 정면 관절 자세 불일치')
        pose_check(stationary_pose(motion)[0], pose)
        require(opening(send) >= 98 and gripper_state(send) == 1, 'AG95 완전 열림 필요')

    ready()
    if replacement is not None:
        # Screen the changed candidate before presenting it for a new approval.
        validate_scene()
        replacement()
    if not confirmed:
        answer = input(f'실물 {mode} 파지 | 대상·경로·케이블·작업 공간·비상정지 확인 후 A, 취소 Enter: ')
        require(answer.strip().upper() == 'A', '실행 취소')
        ready()
    check_pose = validate_scene()
    ready()

    def move(index, held=None):
        if index == 0 and sorter is not None and entry is not None:
            ready(end_state(legs[:1]))
            print('다음 물체 상공 확인 | 중복 접근 생략', flush=True)
            return
        label, goal, _, trajectory = legs[index]
        if held is None:
            require(opening(send) >= 98 and gripper_state(send) == 1, '열림 확인 실패')
        else:
            check_held(send, held)
            trajectory = held_path(trajectory, spec)
        print(label, flush=True)
        held_guard = None if held is None else lambda: check_held(send, held)
        execute_once(motion, trajectory, held_guard)
        time.sleep(.4)
        wait_arrival(motion, goal, held_guard)
        if index == 2 and inspection is not None:
            extra, photograph = inspection
            def guard():
                require(not motion.stop.is_set(), '중단 요청')
                check_held(send, held)
            direct = False
            for step, (name, expected, _, path) in enumerate(extra):
                guard()
                print(name, flush=True)
                execute_once(motion, held_path(path, spec), guard)
                time.sleep(.4)
                wait_arrival(motion, expected, guard)
                if step == bottom.PRESENT_STEP:
                    direct = photograph(expected, guard) is True and dispatch is not None
                guard()
                if direct and step + 1 == len(bottom.transfer_prefix(extra)):
                    print('바닥면 라벨 확정 | 검사 높이에서 분류 이송', flush=True)
                    break
        if index in (1, 3):
            # Check the actual flange pose before closing or releasing.
            pose, _ = stationary_pose(motion, guard=held_guard)
            pose_check(pose, goal)
            check_pose(pose)
            if held is not None:
                check_held(send, held)

    transferred = perform(move, send, width, dispatch=dispatch)
    if transferred and sorter is not None and sorter.entry is not None:
        ready(sorter.entry)
        print('분류 이송 및 다음 물체 상공 도착 완료', flush=True)
    elif transferred:
        ready((start, front))
        print('분류 이송 및 정면 복귀 완료', flush=True)
    elif return_front:
        move(5)
        ready((start, front))
        print(f'{mode} 파지, 50 mm 상승, 제자리 놓기 및 정면 복귀 완료')
    else:
        ready(end_state(legs))
        print(f'{mode} 파지, 50 mm 상승, 제자리 놓기 및 상공 후퇴 완료')


def batch_order(folder, models):
    rows = json.loads((folder/'grasp_points.json').read_text())['objects']
    require(sorted(r['id'] for r in rows) == sorted(models), '전체 복원 물체 번호 불일치')
    rows.sort(key=lambda r: (r['grasp'] or {}).get('score', -np.inf), reverse=True)
    return [r['id'] for r in rows]


def remaining_choices(choices, blocked):
    """Never route an open pad back through a rejected location in this cycle."""
    for choice, width in choices:
        _, sign, _, goal, _, _ = choice
        if sign:
            continue
        if open_pad_hits(blocked, goal, margin_mm=PAD_PRECHECK_MM).any():
            print('후보 제외 | 이전 미확인 또는 간섭 지점과 패드 경로 중첩')
            continue
        yield choice, width


def run_tilt(folder, number, *, execute, live_check=False, confirm=None, stop=None, sorting=False, project=None):
    batch = number is None
    print(folder, '| 전체 자동 선택' if batch else f'| 육각기둥 파지 대상 {number}번', flush=True)
    plane, models, matches = review(folder, number, False, execution=execute, batch=batch)
    order = batch_order(folder, models) if batch else [number]
    require(order and all(matches.get(i) for i in order), '물체 판정 또는 파지 후보 없음')
    config = json.loads((folder/'workspace.json').read_text())
    inspect_ids = bottom.pending(folder, models) if batch else set()
    if sorting:
        from sort_transfer import ORIGINAL, Sorter, destination, labels
        require(batch and execute and not live_check, '분류 실행 모드 오류')
        order, codes = labels(folder, order)
        if project is not None:
            order = project.order(order, codes)
        print('분류 순서', order, flush=True)
    inspections = {}
    def scene_for(i):
        return np.vstack([np.asarray(unassigned).reshape(-1, 3)*1000,
                          *(v for j, v in models.items() if j != i)])
    def inspect_options(i):
        if i not in inspect_ids:
            return {}

        def plan_inspection(planner, display, legs):
            print(f'물체 {i} | 미확인 라벨 바닥면 검사 계획', flush=True)
            inspections[i] = bottom.plan(node, display, legs, models[i], scene_for(i), config, planner)
        return dict(inspect_path=plan_inspection)

    unassigned = []
    points, objects, _, depth, *_ = read_view(folder, 'worktable', config, obstacles=unassigned)
    if live_check:
        edge_mask = depth_evidence(depth)[0]
        edges = [points[obj.pixels][edge_mask[obj.pixels]] for obj in objects]
        clouds = [points[obj.pixels] for obj in objects]
    require(sorted(models) == list(range(1, len(objects)+1)), '스캔 물체 ID 불일치')
    with np.load(folder/'front.npz') as scan:
        start = scan['joints_rad']
        front = scan['base_T_flange']
    require(start.shape == (6,) and front.shape == (4, 4) and np.isfinite(start).all()
            and np.isfinite(front).all(), '정면 스캔 자세 오류')
    rclpy.init()
    node = rclpy.create_node('ag95_tilt_execute')
    feedback = motion = worker = None
    try:
        pub = RvizPreview(node, stop)
        plans, displays, entries = {}, [], {}
        # Wrist cross-validation needs the saved front viewpoint for every pick.
        linked = batch and not sorting and not live_check and len(order) > 1
        entry = None
        for i in order:
            return_front = not linked or i == order[-1]
            entries[i] = (entry, return_front)
            print(f'물체 {i} 계획 중', flush=True)
            display, legs, width, sign = plan_cycle(
                node, start, front, matches[i], plane, models[i],
                entry=entry, return_front=return_front, **inspect_options(i))
            validate_legs(legs, return_front=return_front)
            entry = None if return_front else end_state(legs)
            plans[i] = (legs, width, sign)
            displays.append(display)
        if not sorting:
            publish_paths(pub, displays)
        for i, (_, width, sign) in plans.items():
            mode = f'{sign*30:+d}° 경사' if sign else '복원 파지점'
            print(f'물체 {i} | {mode} | 예상 폭 {width:.1f} mm')
        if not execute:
            print('RViz 전체 경로 미리보기 완료. 실제 이동 및 그리퍼 명령 없음.')
            return
        if inspect_ids:
            from scan_labels import detector
            model = detector()
            fixed_rgb = Camera(node)
        feedback = FlangeFeedback(node.get_clock(), use_rpc=True, retry_slow_sample=True)
        motion = Replay(node, feedback)
        if stop is not None:
            motion.stop = stop
        sorter = Sorter(node, codes, motion, config, start, front, pub, confirm, project=project) if sorting else None
        specs = project.specs if project is not None else scan_specs(folder)
        if sorter is not None:
            sorter.specs = specs
        report_scene_mode(live_check)
        camera = Camera(node, depth_only=True) if live_check else None
        wrist = (Camera(node, "wrist", depth_only=True, queue_size=2*DEPTH_FRAMES)
                 if live_check and any(not sign for _, _, sign in plans.values()) else None)
        client = node.create_client(RemoteCmdInterface, '/fairino_remote_command_service')
        worker = Thread(target=rclpy.spin, args=(node,), daemon=True)
        worker.start()
        require(client.wait_for_service(timeout_sec=4.) and motion.execute.wait_for_server(timeout_sec=4.),
                '그리퍼 또는 팔 제어 서비스 없음')
        time.sleep(.8)

        def send(text):
            return command(motion, client, text)

        # The horizontal sweep applies only to vertical grips. Both modes
        # additionally check the full 3D path immediately before each pick.
        pending = [(i, legs[0][1], None if sign else legs[1][1])
                   for i, (legs, _, sign) in plans.items()] if batch else []
        if inspect_ids:
            bottom.camera_ready(fixed_rgb, config)
        if batch:
            require(np.max(abs(motion.measured()-start)) < .01, '스캔 정면 자세에서 시작하세요.')
            require(opening(send) >= 98 and gripper_state(send) == 1, 'AG95 완전 열림 필요')
            if live_check:
                verify_live(camera, node, config, clouds, (), pending)
            if not sorting:
                detail = f'물체 {sorted(inspect_ids)} 바닥면 회전 검사 포함 | ' if inspect_ids else ''
                answer = (confirm or input)(detail + '전체 실물 파지 | 스캔 당시 배치·모든 경로·주변 공간·비상정지 확인 후 A, 취소 Enter: ')
                require(answer.strip().upper() == 'A', '실행 취소')

        planner = None
        completed = []
        from project_run import DeferNormal
        queue = list(order)
        deferred = set()
        while queue:
            i = queue.pop(0)
            seq = order.index(i)
            legs, width, sign = plans[i]
            entry, return_front = entries[i]
            print(f'물체 {i} 시작 ({len(completed)+1}/{len(order)})', flush=True)

            def validate_scene():
                if i in inspections:
                    bottom.camera_ready(fixed_rgb, config)
                after = None

                def observe():
                    nonlocal after
                    require(not motion.stop.is_set(), '중단 요청')
                    after = node.get_clock().now().nanoseconds
                    return verify_live(camera, node, config, clouds, tuple(completed), pending)

                require(not motion.stop.is_set(), '중단 요청')
                target_points = models[i]
                neighbors = [p for j, p in models.items() if j != i]
                if unassigned:
                    neighbors.append(np.asarray(unassigned)*1000)
                if live_check:
                    if sign == 0:
                        observations, target_points = verify_vertical(
                            folder, legs[1][1], models[i], edges[i-1], i, observe,
                            lambda xyz: wrist_free(wrist, feedback, front, camera.stamp_ns, xyz, after=after))
                    else:
                        observations = observe()
                    neighbors.extend(points*1000 for scene in observations
                                     for j, points in enumerate(scene, 1) if j != i)
                if sign == 0:
                    check_open_descent(target_points, legs[1][1])
                all_points = np.vstack([np.empty((0, 3)), *neighbors])
                recheck(legs, plane, models[i], all_points)
                if i in inspections:
                    bottom.verify(inspections[i], legs[1][1], plane, models[i], all_points)

                def check_pose(pose):
                    check_closure(pose, plane, all_points)
                    if sign == 0:
                        check_open_descent(target_points, pose)

                return check_pose

            inspection_result = None

            def photograph(expected, guard):
                nonlocal inspection_result
                face = bottom.transform(bottom.support(models[i], plane), legs[1][1], expected)
                try:
                    inspection_result = bottom.inspect(
                        motion, fixed_rgb, model, config, face, guard,
                        allow_unlabeled=not sorting or codes[i] == 'unknown')
                except cv2.error as exc:
                    print(f'바닥면 영상 처리 실패 | {exc}', flush=True)
                    inspection_result = dict(code='unknown', hits=[], frames=0)
                if sorting:
                    inspection_result = bottom.sorting_result(codes[i], inspection_result)
                return sorting and (project is not None or destination(inspection_result['code']) != ORIGINAL)

            dispatch = None
            if sorting:
                if planner is None:
                    planner = Planner(node)
                    planner.wait = motion.wait
                require(not motion.stop.is_set(), '중단 요청')
                expected = sorter.entry[0] if sorter.entry is not None else start
                require(np.max(abs(motion.measured()-expected)) < .01, '분류 시작 관절 자세 불일치')
                sorter.next_pick = (end_state(plans[queue[0]][0][:1])
                                    if queue else None)
                validate_scene()
                args = (i, planner, send, plane, models[i], scene_for(i), displays[seq], legs, inspections.get(i, []))
                if project is None:
                    transfer = sorter.prepare(*args)
                else:
                    try:
                        transfer = project.prepare(sorter, *args, width)
                    except DeferNormal as exc:
                        if i in deferred or motion.stop.is_set():
                            raise
                        if sorter.entry is not None:
                            from sort_transfer import verify_empty
                            verify_empty(legs[5][3], project.solids())
                            sorter.before_survey(legs, displays[seq], send)
                        deferred.add(i)
                        queue.append(i)
                        if pending:
                            pending.append(pending.pop(0))
                        print(f'물체 {i} | {exc} | 같은 회차 나머지 처리 후 재탐색', flush=True)
                        continue
                    except ValueError as exc:
                        if not str(exc).startswith('버퍼 배치 불가'):
                            raise
                        sorter.before_survey(legs, displays[seq], send)
                        next_pick, sorter.next_pick = sorter.next_pick, None
                        if not project.unload(sorter, planner, send, np.vstack([scene_for(i),models[i]]), early=True):
                            raise
                        sorter.next_pick = next_pick
                        transfer = project.prepare(sorter, *args, width)

                entry = sorter.entry

                def dispatch(held):
                    require(not motion.stop.is_set(), '중단 요청')
                    return transfer(inspection_result, held)

            blocked = np.empty((0, 3))
            replacement = None
            while True:
                try:
                    opts = {'inspection': (inspections[i], photograph)} if i in inspections else {}
                    if specs.get(i):
                        opts['spec'] = specs[i]
                    if dispatch is not None:
                        opts.update(dispatch=dispatch, sorter=sorter)
                    execute_cycle(motion, send, legs, width, start, front, validate_scene,
                                  mode=f'{sign*30:+d}° 경사' if sign else '수직',
                                  confirmed=batch and replacement is None, replacement=replacement,
                                  entry=entry, return_front=return_front, **opts)
                    break
                except CandidateBlocked as exc:
                    # Only raised by the stationary wrist/pad check in validate_scene.
                    if not live_check or sign or motion.stop.is_set():
                        raise
                    print(f'물체 {i} | {exc} | 정면에서 대체 파지 탐색', flush=True)
                    blocked = np.vstack((blocked, exc.xyz*1000))
                    if planner is None:
                        planner = Planner(node)
                        # The execution worker already spins this node.
                        planner.wait = motion.wait
                    choices = remaining_choices(matches[i], blocked)
                    display, legs, width, sign = plan_cycle(
                        node, start, front, choices, plane, models[i], planner=planner, **inspect_options(i))
                    validate_legs(legs)
                    if batch:
                        pending[0] = (i, legs[0][1], legs[1][1])
                    replacement = lambda: publish_paths(pub, [display])

            if inspection_result is not None:
                bottom.record(folder, i, inspection_result, expected=codes[i] if sorting else 'unknown')
            completed.append(i)
            pending = pending[1:]
            print('완료한 물체', completed, flush=True)
        if project is not None:
            if project.data['count']==project.data['target']:
                project.unload(sorter,planner,send,np.asarray(unassigned).reshape(-1,3)*1000)
            project.finish()
        if batch:
            print('전체 물체 처리 및 정면 복귀 완료')
    finally:
        if motion is not None:
            motion.stop.set()
        if feedback is not None:
            feedback.stop.set()
        rclpy.try_shutdown()
        if worker is not None:
            worker.join(timeout=2)
        node.destroy_node()
