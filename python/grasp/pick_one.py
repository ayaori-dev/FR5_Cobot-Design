"""Preview one or all AG95 pick, lift and replacement cycles."""
import argparse
from copy import deepcopy
import json
import time
from threading import Thread

import numpy as np
import rclpy
from route_planning import PartialPathError
from rviz_preview import RvizPreview
from fairino_msgs.srv import RemoteCmdInterface
from geometry_msgs.msg import Pose
from moveit_msgs.msg import DisplayTrajectory
from moveit_msgs.srv import GetCartesianPath, GetPositionFK
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree

from camera import Camera, DEPTH_FRAMES, median_depth
from scanning import TRAVEL_SCALING, TRAVEL_ACCELERATION, FlangeFeedback, JOINTS, ScanReplay as Replay, workspace
from scanning import FEEDBACK_TIMEOUT, execute_once, stationary_pose
from reconstruction import latest, load_shapes, read_view, saved_obstacles
from grasp_planning import (pick_targets, MIN_NEIGHBOR_MM, OPEN_TIP_M,
                            require, sweep_clearance_mm)
from segmentation import segment

JAW = 'ag95_left_outer_knuckle_joint'
STAGES = ('상공 접근', '수직 하강', '50 mm 상승', '제자리 복귀', '수직 후퇴')


LARGE_CYLINDER_MM = 60.
CYLINDER_SPEED = .65


def scan_specs(folder):
    path = folder/'reconstruction.json'
    if not path.exists():
        return {}
    return {r['id']: r.get('spec') for r in json.loads(path.read_text())['objects']}


def held_path(trajectory, spec):
    """Stretch time only while carrying a large cylinder. Leave shared plans untouched."""
    from packing import dimensions, SIZES
    shape = (spec or {}).get('shape')
    if shape != 'CYL' and not (shape in SIZES and shape.startswith('C')):
        return trajectory
    diameter = dimensions(spec)[0]
    if diameter < LARGE_CYLINDER_MM:
        return trajectory
    print(f'원통형 Ø{diameter:.1f} mm | 파지 중 속도 {CYLINDER_SPEED:.0%}', flush=True)
    slowed = deepcopy(trajectory)
    for point in slowed.joint_trajectory.points:
        duration = point.time_from_start
        ns = duration.sec * 10**9 + duration.nanosec
        duration.sec, duration.nanosec = divmod(round(ns / CYLINDER_SPEED), 10**9)
        point.velocities = [v * CYLINDER_SPEED for v in point.velocities]
        point.accelerations = [a * CYLINDER_SPEED**2 for a in point.accelerations]
    return slowed


def load_batch(number=None, pick_all=False, *, folder=None):
    folder = folder or latest()
    config = json.loads((folder/'workspace.json').read_text())
    data = json.loads((folder/'grasp_points.json').read_text())
    require(data['frame'] == 'base_link', '파지 좌표계 오류')
    points, objects, *_ = read_view(folder, 'worktable', config)
    clouds = [points[obj.pixels] for obj in objects]
    with np.load(folder/'front.npz') as frame:
        front = frame['joints_rad']
        flange = frame['base_T_flange']
    require(np.isfinite(front).all() and np.isfinite(flange).all(), '스캔 자세 오류')
    rows = data["objects"]
    require(sorted(row["id"] for row in rows) == list(range(1, len(objects)+1)),
            "스캔 물체 번호 누락 또는 중복. 다시 복원하세요.")
    selected = select_rows(rows, number, pick_all)
    print(folder, flush=True)
    # Keep the worktable observation separate for live scene verification.
    merged = load_shapes(folder)
    require(len(merged) == len(objects), '작업대와 복원 물체 수 불일치. 다시 복원하세요.')
    extra = saved_obstacles(folder)
    if len(extra):
        merged.append(extra)
    jobs = [(item["id"], *pick_targets(item, config, objects, merged, flange)) for item in selected]
    return config, clouds, front, flange, jobs


def select_rows(rows, number, pick_all):
    valid = [row for row in rows if row["grasp"] and (number is None or row["id"] == number)]
    require(valid and (not pick_all or len(valid) == len(rows)), '파지 후보가 없는 물체가 있습니다.')
    require(len(set(row["id"] for row in valid)) == len(valid), '중복된 물체 번호')
    valid.sort(key=lambda row: row["grasp"]["score"], reverse=True)
    return valid if pick_all else valid[:1]


def load_scene(number):
    config, clouds, front, _, jobs = load_batch(number)
    return config, clouds, front, *jobs[0][1:]


class CountMismatch(ValueError):
    """A segmented cloud count differs from the reference."""


class SurfaceMismatch(ValueError):
    """A surface discrepancy can be rechecked while stationary."""


def comparison_surface(points):
    """Exclude isolated samples only from the median-to-median surface metric."""
    # Fourth nearest includes the query point itself. Keep sparse observations
    # intact if filtering would discard over 10% or leave too little support.
    distances = cKDTree(points).query(points, k=[4])[0][:, 0]
    keep = distances <= .003
    if keep.sum() < max(60, .90 * len(points)):
        return points
    return points[keep]


def check_scene(clouds, current, completed=(), pending=(), *, filter_surface=False):
    """Keep all target checks. Re-check placed objects as nearby obstacles."""
    if len(current) != len(clouds):
        raise CountMismatch(f'작업대 검출 수 불일치 | 기준 {len(clouds)}개, 관측 {len(current)}개')
    # Bidirectional comparison also rejects a newly occluded or rotated object.
    remaining = list(current)
    ordered = []
    mismatches = []
    for number, a in enumerate(clouds, 1):
        k = min(range(len(remaining)), key=lambda i: np.linalg.norm(remaining[i].mean(0)-a.mean(0)))
        b = remaining.pop(k)
        ordered.append(b)
        delta = np.linalg.norm(a.mean(0)-b.mean(0))
        # Recheck every live neighbor, including objects still awaiting a pick.
        for target_id, above, grasp in pending:
            # Inclined paths use full 3D checks in tilt_execute.recheck.
            if target_id == number or grasp is None:
                continue
            tip = grasp[:3, 3] - [0, 0, OPEN_TIP_M]
            yaw = np.degrees(np.arctan2(grasp[1, 0], grasp[0, 0]))
            gap = sweep_clearance_mm(b*1000, tip*1000, yaw)
            require(gap >= MIN_NEIGHBOR_MM and b[:, 2].max() <= above[2, 3]-.25,
                    f'물체 {number}가 물체 {target_id} 접근 영역과 간섭합니다. '
                    f'수평 여유 {gap:.1f} mm, 상공 높이도 확인하세요.')
        # Preserve original points for motion, clearance and downstream pad checks.
        surface_a, surface_b = (comparison_surface(a), comparison_surface(b)) if filter_surface else (a, b)
        pairs = ((surface_a, surface_b), (surface_b, surface_a))
        if number in completed and pending:
            # A placed object can turn, but must remain upright in its own area.
            require(delta < .015 and abs(np.percentile(a[:, 2], 97)-np.percentile(b[:, 2], 97)) < .005,
                    f'완료 물체 {number} 이동 또는 높이 변경. 다시 스캔하세요.')
            for x, y in pairs:
                require(np.percentile(cKDTree(x).query(y)[0], 95) < .015,
                        f'완료 물체 {number} 표면 변경. 다시 스캔하세요.')
            continue
        require(delta < .005, f'물체 {number} 중심 이동 {delta*1000:.1f} mm. 다시 스캔하세요.')
        error = max(np.percentile(cKDTree(x).query(y)[0], 95) for x, y in pairs)
        require(np.isfinite(error), f'물체 {number} 표면 좌표 오류')
        if error >= .006:
            mismatches.append(f'물체 {number} 표면 불일치 (95백분위 {error*1000:.2f} mm, '
                              f'기준 6 mm 미만, 중심 차이 {delta*1000:.2f} mm)')
    # Finish all movement and clearance checks before considering another frame.
    if mismatches:
        raise SurfaceMismatch(' / '.join(mismatches))
    return ordered


def verify_live(camera, node, config, clouds, completed=(), pending=()):
    # The batch size belongs to the scan, not the camera calibration.
    config = dict(config)
    config.pop('expected_count', None)

    def observe(depth):
        points, objects = segment(camera, depth, config)
        return [points[obj.pixels] for obj in objects]

    print(f'작업대 깊이 확인 중 | {DEPTH_FRAMES}장씩 중앙값 계산 | 저장·실시간 표면 공간 필터', flush=True)
    clock = node.get_clock()
    stamp = clock.now().nanoseconds
    deadline = time.monotonic()+10
    count = 0
    rejected = 0
    count_miss = False
    last_error = None
    frames = []
    discarded = 0
    while time.monotonic() < deadline:
        frame = camera.read()
        if frame is None or camera.stamp_ns <= stamp:
            time.sleep(.005)
            continue
        stamp = camera.stamp_ns
        age = clock.now().nanoseconds-stamp
        require(age > -500_000_000 and workspace.load(camera) == config,
                '작업대 카메라 시간 또는 영역 불일치')
        if age >= 500_000_000:
            continue
        # Keep the 2 s span limit. Expire old samples instead of aborting
        # the entire pick sequence on a transient camera gap.
        while frames and stamp-frames[0][0] > 2_000_000_000:
            frames.pop(0)
            discarded += 1
            count = 0
            if discarded == 1:
                print('작업대 깊이 수신 지연 | 정지 상태에서 최신 영상 수집 중', flush=True)
        frames.append((stamp, frame[1]))
        if len(frames) < DEPTH_FRAMES:
            continue
        observed = observe(median_depth([depth for _, depth in frames]))
        frames.clear()
        source = '15장 중앙값'
        try:
            ordered = check_scene(clouds, observed, completed, pending, filter_surface=True)
            # A late movement must not be hidden by the temporal median.
            # Match the latest frame to the median using the same strict limits.
            source = '마지막 원본 영상'
            recent = check_scene(ordered, observe(frame[1]), (), pending)
        except (CountMismatch, SurfaceMismatch) as exc:
            if isinstance(exc, CountMismatch) and count_miss:
                raise CountMismatch(f'{source} | {exc} | 두 묶음 연속 불일치. '
                                    '작업 영역과 깊이 영상을 확인하세요.') from exc
            count_miss = isinstance(exc, CountMismatch)
            count = 0
            rejected += 1
            last_error = f'{source} | {exc}'
            if rejected == 1 or count_miss:
                print(f'정지 상태에서 새 영상 확인 중 | {last_error}', flush=True)
            if rejected >= 6:
                break
            continue
        require(abs(clock.now().nanoseconds-stamp) < 500_000_000, '검증 중 깊이 영상 지연')
        count_miss = False
        count += 1
        if count == 2 and time.monotonic() <= deadline:
            print('표면 확인 완료 | 15장 중앙값 연속 2회 통과', flush=True)
            return ordered, recent
    if last_error:
        raise ValueError(f'{last_error} | 중앙값 연속 2회 확인 실패. 다시 스캔하세요.')
    raise ValueError(f'작업대 깊이 수집 시간 초과 | {count}/2회 통과, 최근 2초 내 {len(frames)}/15장, 만료 {discarded}장')


def command(motion, client, text):
    require(not motion.stop.is_set(), '중단 요청')
    return motion.wait(client.call_async(RemoteCmdInterface.Request(cmd_str=text)), 3.).cmd_res


def opening(send):
    status, fault, value = map(int, send('GetGripperCurPosition()').split(','))
    require(status == fault == 0 and 0 <= value <= 100, 'AG95 위치 피드백 오류')
    return value  # 100 open in the installed feedback node


def gripper_state(send):
    # AG-95 manual, register 0x0201. This driver returns result,fault,state.
    reply = send('GetGripperMotionDone()')
    require(reply != '0,0,3', 'AG95 물체 놓침 감지. 추가 이동 중지')
    require(reply in ('0,0,0', '0,0,1', '0,0,2'), 'AG95 동작 오류 '+reply)
    return int(reply[-1])


def check_held(send, held):
    require(gripper_state(send) == 2, 'AG95 파지 상태 해제. 추가 이동 중지')
    require(abs(opening(send)-held) <= 2, 'AG95 개도 변화. 추가 이동 중지')


def grip(send, width=None):
    close = width is not None
    before = opening(send)
    require(before >= 98 if close else 3 < before < 97, 'AG95 시작 개도 오류')
    action, target = ('닫기', 0) if close else ('열기', 100)
    print(f'AG95 {action} | 목표 {target}% | 시작 개도 {before}%', flush=True)
    require(send(f'MoveGripper(1,{target},20,20)') == '0', 'AG95 명령 실패')
    deadline = time.monotonic()+7
    stable = []
    pos, done = before, "미수신"
    while time.monotonic() < deadline:
        time.sleep(.15)
        done = gripper_state(send)
        pos = opening(send)
        # Padded jaws make the reported opening unsuitable for sizing objects.
        good = (3 < pos < 97 and before-pos >= 4) if close else pos >= 98
        if done == (2 if close else 1) and good:
            stable.append(pos)
            if len(stable) >= 3 and np.ptp(stable[-3:]) <= 1:
                return pos
        else:
            stable.clear()
    raise ValueError(f'AG95 {action} 확인 실패 | 개도 {before}% → {pos}% | 완료 응답 {done}. 추가 이동 중지')


def pose_error(actual, expected):
    return (np.linalg.norm(actual[:3, 3]-expected[:3, 3]),
            Rotation.from_matrix(actual[:3, :3].T @ expected[:3, :3]).magnitude())


def pose_check(actual, expected):
    distance, angle = pose_error(actual, expected)
    require(distance <= .003 and angle <= .015,
            f'플랜지 목표 위치 또는 방향 불일치 | {distance*1000:.2f} mm, {np.degrees(angle):.3f}°')


def fk_pose(motion, fk, joints):
    req = GetPositionFK.Request(fk_link_names=['fairino_flange'])
    req.header.frame_id = 'base_link'
    req.robot_state.is_diff = True
    req.robot_state.joint_state.name = JOINTS
    req.robot_state.joint_state.position = joints.tolist()
    # Only repeat this read-only FK query, never an execution or gripper command.
    for attempt in range(1, 4):
        future = fk.call_async(req)
        try:
            reply = motion.wait(future, 3.)
            break
        except TimeoutError as exc:
            future.cancel()
            if attempt == 3:
                raise TimeoutError('MoveIt /compute_fk 3회 응답 시간 초과 | move_group 상태를 확인하세요.') from exc
            print(f'MoveIt /compute_fk 응답 지연 (3초) | 플랜지 위치 재조회 {attempt}/2', flush=True)
    require(reply.error_code.val == 1 and reply.pose_stamped and
            reply.pose_stamped[0].header.frame_id == 'base_link', '플랜지 FK 실패')
    p = reply.pose_stamped[0].pose
    v, q = p.position, p.orientation
    result = np.eye(4)
    result[:3, 3] = [v.x, v.y, v.z]
    result[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    return result


# MoveIt velocity and acceleration fractions, average flange displacement in m/s.
BOTTOM_PROFILE = (.24, .45, .225)
HANDLING_PROFILE = (.10, .12, .100)
TRANSIT_PROFILE = (TRAVEL_SCALING, TRAVEL_ACCELERATION, .150)


def plan_leg(motion, cart, fk, joints, target, angle, distance, *, transit=False, bottom=False, via=None, fine=False):
    require(not (transit and bottom), '상공 이동과 바닥면 검사 속도 중복 지정')
    profile = TRANSIT_PROFILE if transit else HANDLING_PROFILE
    scaling, acceleration, linear_limit = BOTTOM_PROFILE if bottom else profile
    joint_limit = 3.15 * scaling
    waypoints = []
    for pose in ([target] if via is None else [via, target]):
        waypoint = Pose()
        v, q = waypoint.position, waypoint.orientation
        v.x, v.y, v.z = (pose[:3, 3] - .100*pose[:3, 2]).tolist()
        q.x, q.y, q.z, q.w = Rotation.from_matrix(pose[:3, :3]).as_quat().tolist()
        waypoints.append(waypoint)
    req = GetCartesianPath.Request(group_name='fairino5_v6_group', link_name='wrist3_link',
                                   waypoints=waypoints, max_step=.0015 if fine else .003, avoid_collisions=True,
                                   jump_threshold=3., max_velocity_scaling_factor=scaling,
                                   max_acceleration_scaling_factor=acceleration)
    req.header.frame_id = 'base_link'
    req.start_state.is_diff = True
    req.start_state.joint_state.name = JOINTS + [JAW]
    req.start_state.joint_state.position = [*joints.tolist(), float(angle)]
    reply = motion.wait(cart.call_async(req), 12.)
    jt = reply.solution.joint_trajectory
    require(reply.error_code.val == 1, f'MoveIt 직선 경로 응답 오류 {reply.error_code.val}')
    require(0 <= reply.fraction <= 1, 'MoveIt 직선 경로 비율 오류')
    if reply.fraction < .999999:
        raise PartialPathError(f'직선 경로 실패 {reply.fraction:.3f}')
    require(len(jt.points) >= 2 and set(jt.joint_names) == set(JOINTS), '직선 경로 관절 정보 오류')
    path = np.array([p.positions for p in jt.points])[:, [jt.joint_names.index(j) for j in JOINTS]]
    times = np.array([p.time_from_start.sec+p.time_from_start.nanosec*1e-9 for p in jt.points])
    require(np.isfinite(path).all() and np.max(abs(path[0]-joints)) < .005
            and np.max(abs(np.diff(path, axis=0))) < .09 and times[0] >= 0
            and np.all(np.diff(times) > 0), '궤적 관절 또는 시간 오류')
    pose_check(fk_pose(motion, fk, path[-1]), target)
    scale = max(1., np.max(abs(np.diff(path, axis=0))/np.diff(times)[:, None])/joint_limit,
                distance/(times[-1]-times[0])/linear_limit)
    for point, t in zip(jt.points, times):
        duration = point.time_from_start
        duration.sec, duration.nanosec = divmod(round(t*scale*1e9), 10**9)
        point.velocities = (np.asarray(point.velocities)/scale).tolist()
        point.accelerations = (np.asarray(point.accelerations)/scale**2).tolist()
    return reply.solution, path[-1]


def wait_arrival(motion, target, held_check=None, timeout=FEEDBACK_TIMEOUT):
    pose, _ = stationary_pose(motion, guard=held_check, timeout=timeout, settling=True)
    pose_check(pose, target)


def perform(move, send, width, *, dispatch=None):
    require(opening(send) >= 98, 'AG95를 완전히 열고 시작하세요.')
    move(0)
    require(opening(send) >= 98, '접근 중 개도가 변했습니다.')
    move(1)
    held = grip(send, width)
    check_held(send, held)
    print(f'닫힘 후 개도 {held}% | 상승 시작', flush=True)
    move(2, held)
    for _ in range(10):
        time.sleep(.2)
        check_held(send, held)
    if dispatch is not None and dispatch(held):
        return True
    move(3, held)
    check_held(send, held)
    grip(send)
    move(4)
    print('제자리 놓기 및 후퇴 완료')


def sequence(jobs, visit, verify, pick_all):
    completed = []
    for number, width, targets in jobs:
        require(number not in completed, '이미 처리한 물체입니다.')
        verify(tuple(completed))
        print(f'물체 {number} 시작 ({len(completed)+1}/{len(jobs)})', flush=True)
        visit(number, width, targets)
        completed.append(number)
        print('완료한 물체', completed, flush=True)
    print('전체 물체 처리 및 정면 복귀 완료' if pick_all else '단일 물체 처리 및 정면 복귀 완료')


def report_scene_mode(live_check):
    if live_check:
        print('실시간 카메라 검사 사용', flush=True)
    else:
        print('저장 스캔만 사용 | 물체 이동·새 장애물 자동 감지 없음. 배치가 바뀌면 취소하고 다시 스캔하세요.', flush=True)


def run(node, feedback, scene, execute, pick_all=False, *, live_check=False, specs=None):
    config, clouds, front, front_pose, jobs = scene
    motion = Replay(node, feedback)
    report_scene_mode(live_check)
    camera = Camera(node, depth_only=True) if live_check else None
    cart = node.create_client(GetCartesianPath, '/compute_cartesian_path')
    fk = node.create_client(GetPositionFK, '/compute_fk')
    gripper = node.create_client(RemoteCmdInterface, '/fairino_remote_command_service')
    pub = RvizPreview(node, motion.stop)
    worker = Thread(target=rclpy.spin, args=(node,), daemon=True)
    worker.start()

    def send(text):
        return command(motion, gripper, text)

    def at_front(completed=()):
        require(np.max(abs(motion.measured()-front)) < .01, '스캔 정면 자세에서 시작하세요.')
        require(opening(send) >= 98, 'AG95 완전 열림 필요')
        pose_check(stationary_pose(motion)[0], front_pose)
        if live_check:
            pending = [(number, targets[0], targets[1]) for number, _, targets in jobs
                       if number not in completed]
            verify_live(camera, node, config, clouds, completed, pending)
        require(np.max(abs(motion.measured()-front)) < .01, '정면 자세 변경')

    try:
        for client in (cart, fk, gripper):
            require(client.wait_for_service(timeout_sec=4.), f'{client.srv_name} 서비스 없음')
        time.sleep(.8)
        joints = motion.measured()
        prev = fk_pose(motion, fk, joints)
        pose_check(stationary_pose(motion)[0], prev)
        if pick_all and not execute and np.max(abs(joints-front)) >= .01:
            print('저장된 정면 자세 기준 미리보기 전용')
            joints = front.copy()
            prev = fk_pose(motion, fk, joints)
            pose_check(prev, front_pose)
        else:
            at_front()
        display = DisplayTrajectory()
        display.trajectory_start.joint_state.name = JOINTS
        display.trajectory_start.joint_state.position = joints.tolist()
        paths = {}

        def append_leg(label, target, angle=0., *, transit=False):
            nonlocal joints, prev
            print(label, '계획 중', flush=True)
            distance = np.linalg.norm(target[:3, 3]-prev[:3, 3])
            trajectory, joints = plan_leg(motion, cart, fk, joints, target, angle, distance, transit=transit)
            display.trajectory.append(trajectory)
            prev = target
            return trajectory

        def return_leg():
            tr = append_leg('정면 복귀', front_pose, transit=True)
            require(np.max(abs(joints-front)) < .008, '정면 복귀 관절 불일치')
            return tr

        for number, width, targets in jobs:
            print(f'물체 {number}', flush=True)
            legs = []
            for i, target in enumerate(targets):
                angle = .93*(1-width/95) if i in (2, 3) else 0.
                legs.append(append_leg(STAGES[i], target, angle, transit=i == 0))
            legs.append(return_leg())
            paths[number] = legs
        pub.publish(display)
        if not execute:
            time.sleep(.5)
            print('RViz 팔 경로 미리보기 완료. 실제 이동 및 그리퍼 명령 없음.')
            return
        require(input('스캔 당시 배치·경로·주변 공간·비상정지 확인 후 실제 동작은 A, 취소는 Enter: ').strip().upper() == 'A',
                '실행 취소')

        def follow(tr, target, held=None):
            guard = None if held is None else lambda: check_held(send, held)
            execute_once(motion, tr, guard)
            time.sleep(.4)
            wait_arrival(motion, target, guard)

        def go_front(tr):
            require(opening(send) >= 98 and gripper_state(send) == 1, '복귀 전 열림 확인 실패')
            print('정면 복귀', flush=True)
            follow(tr, front_pose)
            require(np.max(abs(motion.measured()-front)) < .01, '정면 복귀 확인 실패')

        def visit(number, width, targets):
            legs = paths[number]

            def move(index, held=None):
                print(STAGES[index], flush=True)
                tr = legs[index] if held is None else held_path(legs[index], (specs or {}).get(number))
                follow(tr, targets[index], held)

            perform(move, send, width)
            go_front(legs[-1])

        sequence(jobs, visit, at_front, pick_all)
    finally:
        motion.stop.set()
        rclpy.try_shutdown()
        worker.join(timeout=2)


def main(argv=None, *, expected_folder=None, confirm=None, stop=None, project=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--all', action='store_true', help='전체 순차 파지 · 누운 육각기둥은 경사 우선, 나머지는 일반 파지')
    selection.add_argument('--id', type=int, help='최신 스캔 물체 번호. 기본은 최고 점수')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--execute', action='store_true', help='미리보기 후 A 입력 시 실물 동작')
    mode.add_argument('--offline', action='store_true', help='로봇 연결 없이 저장된 좌표 확인')
    mode.add_argument('--tilt-preview', action='store_true', help='--id로 누운 육각기둥 하나의 경사 우선·복원 파지점 대체 경로 표시')
    mode.add_argument('--tilt-execute', action='store_true', help='--id 한 개 경사 우선·복원 파지점 대체 파지, 경로 표시 후 A 입력 시 실물 실행')
    parser.add_argument('--live-check', action='store_true', help='저장 스캔에 더해 실행 전 카메라로 물체를 재검사')
    parser.add_argument('--sort', action='store_true', help='EXECUTE 라벨 분류 이송 (--all --execute)')
    args = parser.parse_args(argv)
    if args.sort and not (args.all and args.execute and not args.live_check):
        parser.error('--sort는 --all --execute 조합에서 사용하세요.')
    if args.live_check and not (args.execute or args.tilt_execute):
        parser.error('--live-check는 --execute 또는 --tilt-execute와 함께 사용하세요.')
    if args.all and not args.offline and not (args.tilt_execute or args.tilt_preview):
        from tilt_execute import run_tilt
        folder = latest()
        if expected_folder is not None:
            require(folder == expected_folder, '최신 스캔이 변경되었습니다. 다시 스캔하세요.')
        run_tilt(folder, None, execute=args.execute, live_check=args.live_check,
                 confirm=confirm, stop=stop, sorting=args.sort, project=project)
        return
    if args.all and args.offline:
        print('저장된 일반 파지 좌표만 표시합니다. 경사 선택은 --all 미리보기에서 확인하세요.')
    if args.tilt_execute:
        if args.id is None or args.id < 1:
            parser.error('--tilt-execute에는 양수 --id 하나가 필요합니다.')
        from tilt_execute import run_tilt
        run_tilt(latest(), args.id, execute=True, live_check=args.live_check)
        return
    if args.tilt_preview:
        if args.id is None:
            parser.error('--tilt-preview에는 --id가 필요합니다.')
        from hex_tilt_preview import review
        review(latest(), args.id, True)
        return
    folder = latest()
    scene = load_batch(args.id, args.all, folder=folder)
    if args.offline:
        for number, _, targets in scene[-1]:
            poses = list(zip(STAGES, targets))
            poses.append(('정면 복귀', scene[3]))
            for stage, pose in poses:
                print(number, stage, '플랜지 XYZ mm', np.round(pose[:3, 3]*1000, 1))
        return
    rclpy.init()
    node = rclpy.create_node('ag95_pick_one')
    feedback = FlangeFeedback(node.get_clock(), use_rpc=True, retry_slow_sample=True)
    try:
        run(node, feedback, scene, args.execute, args.all, live_check=args.live_check,
            specs=scan_specs(folder) if args.execute else None)
    finally:
        feedback.stop.set()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, TimeoutError, OSError, EOFError, KeyboardInterrupt) as exc:
        raise SystemExit(f'중단 | {exc} | 자동 재시도 및 자동 해제 없음')
