"""Present an unidentified object's original support face to the fixed RGB-D camera."""
from copy import deepcopy
import json
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from pick_one import JOINTS, JAW, plan_leg, pose_check, require
from tilt_geometry import clearance, parts, MARGIN
from tilt_rviz import flange, Planner


def pending(folder, models):
    path = folder/'labels.json'
    if not path.exists():
        return set()
    rows = json.loads(path.read_text())['objects']
    if not rows:
        return set()
    require(sorted(row['id'] for row in rows) == sorted(models), '라벨 물체 번호 불일치')
    return {row['id'] for row in rows if row['code'] == 'unknown'}


def support(payload, plane):
    # Fill the hidden underside down to the measured support plane (mm).
    hull = cv2.convexHull(payload[:, :2].astype(np.float32)).reshape(-1, 2)
    return np.column_stack((hull, hull @ plane[:2]+plane[2]*1000))


def transform(points, grasp, pose):
    return ((points-grasp[:3, 3]*1000) @ grasp[:3, :3] @ pose[:3, :3].T
            + pose[:3, 3]*1000)


def projected(face, camera):
    T = np.asarray(camera['transform'])
    xyz = (face/1000-T[:3, 3]) @ T[:3, :3]
    require(np.isfinite(xyz).all() and xyz[:, 2].min() > .15, '바닥면 카메라 거리 부족')
    uv = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3),
                           np.asarray(camera['k']).reshape(3, 3), np.asarray(camera['d']))[0].reshape(-1, 2)
    require(np.all(uv >= 8) and np.all(uv < np.asarray(camera['shape'][::-1])-8),
            '바닥면이 작업대 카메라 시야 밖입니다.')
    return cv2.convexHull(uv.astype(np.float32))


def goals(grasp, lift, payload, plane, camera, degrees):
    base = support(payload, plane)
    center = (payload.max(0)+payload.min(0))/2000
    raised = lift.copy()
    raised[2, 3] = grasp[2, 3] + .20-center[2]
    require(raised[2, 3] > lift[2, 3]+.02, '바닥면 촬영 높이 범위 초과')
    poses = [raised]
    # Centre the carried object inside the calibrated worktable camera frustum.
    presentation = np.array([.72, center[1]*.25, .255])
    direction = np.asarray(camera['transform'])[:3, 3]-presentation
    axis = np.array([direction[1], -direction[0], 0.])
    require(np.linalg.norm(axis) > .1, '바닥면 촬영 방향 오류')
    for fraction in (.5, 1.):
        rot = Rotation.from_rotvec(axis/np.linalg.norm(axis)*np.deg2rad(degrees*fraction)).as_matrix()
        pose = raised.copy()
        pose[:3, :3] = rot @ grasp[:3, :3]
        pivot = (1-fraction)*np.r_[center[:2], .20] + fraction*presentation
        pose[:3, 3] = pivot + rot @ (grasp[:3, 3]-center)
        poses.append(pose)
    face = transform(base, grasp, poses[-1])
    projected(face, camera)
    normal = rot @ np.r_[plane[:2], -1.]
    ray = np.asarray(camera['transform'])[:3, 3]-face.mean(0)/1000
    require(normal @ ray > .80*np.linalg.norm(ray)*np.linalg.norm(normal), '바닥면 촬영 각도 부족')
    return poses + poses[-2::-1] + [lift]


PRESENT_STEP = 1


def transfer_prefix(extra):
    """Stop after restoring orientation. Only a return to source needs the last descent."""
    require(len(extra) == 4, '바닥면 검사 경로 누락')
    return extra[:-1]


def turn_gap_mm(swept, obstacles):
    """Distance from the current load bounds to observed vertical columns (mm).

    A depth point can be the top of a solid stack. Include the space below
    it, even when the camera cannot see the side facing the carried object.
    """
    if not len(obstacles):
        return np.inf
    lo, hi = swept.min(axis=0), swept.max(axis=0)
    dx = np.maximum(0., np.maximum(lo[0]-obstacles[:, 0], obstacles[:, 0]-hi[0]))
    dy = np.maximum(0., np.maximum(lo[1]-obstacles[:, 1], obstacles[:, 1]-hi[1]))
    dz = np.maximum(0., lo[2]-obstacles[:, 2])
    return float(np.sqrt(np.min(dx*dx + dy*dy + dz*dz)))


def verify(extra, grasp, plane, payload, others):
    # Recompute the load bounds at each interpolated pose on both turns.
    # During vertical travel preserve the original footprint and check side gaps.
    from itertools import product
    xyz = np.vstack((payload, support(payload, plane)))
    box = np.array(list(product(*zip(xyz.min(0), xyz.max(0)))))
    required = MARGIN+3
    pieces = list(parts(extra[0][2]))
    for i, (_, _, jaw, tr) in enumerate(extra):
        jt = tr.joint_trajectory
        order = [jt.joint_names.index(n) for n in JOINTS]
        require(len(jt.joint_names) == 6 and not tr.multi_dof_joint_trajectory.points and jaw > 0,
                '바닥면 검사 경로 형식 오류')
        previous = None
        for point in jt.points:
            end = np.asarray(point.positions)[order]
            if previous is None:
                previous = end
            steps = max(1, int(np.ceil(np.max(abs(end-previous))/.008)))
            for q in np.linspace(previous, end, steps+1)[1:]:
                pose = flange(q)
                require(min(clearance(pose, plane, others, pieces)) >= required, '바닥면 검사 중 그리퍼 간섭')
                swept = transform(box, grasp, pose)
                require(np.min(swept[:, 2]-swept[:, :2]@plane[:2]-1000*plane[2]) >= required,
                        '바닥면 검사 중 작업대 간섭')
                if i in (0, len(extra)-1):
                    require(np.max(np.linalg.norm(swept[:, :2]-box[:, :2], axis=1)) <= 3.,
                            '검사 상승 중 수평 이탈')
                else:
                    gap = turn_gap_mm(swept, others)
                    require(gap >= required,
                            f'바닥면 회전 중 이웃 물체 간섭 | {extra[i][0]} '
                            f'간격 {gap:.2f} mm, 필요 {required:g} mm')
            previous = end


def plan(node, display, legs, payload, others, config, planner=None):
    planner = planner or Planner(node)
    grasp = legs[1][1]
    _, lift, jaw, tr = legs[2]
    jt = tr.joint_trajectory
    start = np.array(jt.points[-1].positions)[[jt.joint_names.index(n) for n in JOINTS]]
    plane = np.asarray(config['plane'])
    for degrees in (105, 100, 98):
        joints, prev = start, lift
        extra = []
        try:
            raised, mid, face, back_mid, restored, lowered = goals(
                grasp, lift, payload, plane, config['camera'], degrees)
            # Each turn is one Cartesian request. MoveIt times both halves together.
            route = (('검사 높이 상승', None, raised),
                     ('작업대 카메라 제시', mid, face),
                     ('원래 방향 복원', back_mid, restored),
                     ('50 mm 상공 복귀', None, lowered))
            for label, via, goal in route:
                poses = (prev, goal) if via is None else (prev, via, goal)
                distance = sum(np.linalg.norm(b[:3, 3]-a[:3, 3]) for a,b in zip(poses, poses[1:]))
                trajectory, joints = plan_leg(planner, planner.cart, planner.fk, joints, goal, jaw,
                                               distance, bottom=True, via=via)
                pose_check(flange(joints), goal)
                extra.append((label, goal, jaw, trajectory))
                prev = goal
            require(np.max(abs(joints-start)) < .005, '바닥면 검사 후 연결 자세 불일치')
            verify(extra, grasp, plane, payload, others)
        except ValueError as exc:
            print(f'바닥면 {degrees}° 후보 제외 | {exc}', flush=True)
            continue
        for index, (_, _, _, trajectory) in enumerate(extra, 3):
            copy = deepcopy(trajectory)
            copy.joint_trajectory.joint_names.append(JAW)
            for point in copy.joint_trajectory.points:
                point.positions.append(float(jaw))
                for field in (point.velocities, point.accelerations, point.effort):
                    if field:
                        field.append(0.)
            display.trajectory.insert(index, copy)
        durations = [tr.joint_trajectory.points[-1].time_from_start for _, _, _, tr in extra]
        seconds = sum(t.sec + t.nanosec*1e-9 for t in durations)
        print(f'작업대 카메라 바닥면 검사 {degrees}° 왕복 경로 포함 | 예상 이동 {seconds:.1f}초 (촬영·대기 제외)', flush=True)
        return extra
    raise ValueError('검증된 바닥면 검사 경로 없음')


def inside_face(hit, mask, depth, rays, origin, face):
    region = np.zeros_like(mask)
    cv2.fillConvexPoly(region, np.rint(hit.quad).astype(np.int32), 1)
    pixels = region.astype(bool)
    if not pixels.any() or mask[pixels].mean() < .90:
        return False
    normal = np.linalg.svd(face-face.mean(0), full_matrices=False)[2][-1]
    points = origin + rays[pixels]*depth[pixels, None]
    error = abs((points-face.mean(0)/1000) @ normal)
    return np.mean((depth[pixels] > 0) & (error < .012)) >= .65


# N0 is the normal class assigned without a confirmed sticker.
UNLABELED = 'N0'


def inspect(motion, camera, model, config, face, guard, *, allow_unlabeled=True):
    from scan_labels import sample, winning_label
    shape = tuple(config['camera']['shape'])
    mask = np.zeros(shape, np.uint8)
    footprint = projected(face, config['camera'])
    cv2.fillConvexPoly(mask, np.rint(footprint).astype(np.int32), 1)
    pixels = mask.astype(bool)
    normal = np.linalg.svd(face-face.mean(0), full_matrices=False)[2][-1]
    projected_rays = camera.rays[pixels] @ normal
    offset = (camera.origin - face.mean(0)/1000) @ normal
    bare_frames = 0
    after = motion.node.get_clock().now().nanoseconds
    deadline = time.monotonic()+3.
    votes = {}
    frames = 0
    while frames < 8 and time.monotonic() < deadline:
        require(not motion.stop.is_set(), '중단 요청')
        pair = camera.read(after_ns=after)
        if pair is None:
            time.sleep(.02)
            continue
        guard()
        after = camera.stamp_ns+1
        image, depth = pair
        frames += 1
        seen = set()
        # Keep depth coverage for diagnostics only.
        z = depth[pixels]
        visible = z.size and np.mean((z > 0) & (abs(offset + projected_rays*z) < .012)) >= .65
        if visible:
            bare_frames += 1
        for hit in model.detect(image):
            if hit.label_id in seen or hit.similarity < .82:
                continue
            if inside_face(hit, mask, depth, camera.rays, camera.origin, face):
                seen.add(hit.label_id)
                votes.setdefault(hit.label_id, []).append(sample(image, hit, 'worktable'))
    guard()
    result = dict(frames=frames, hits=[], code='unknown')
    if votes:
        counts = {code: len(hits) for code, hits in votes.items()}
        result['code'] = winning_label(counts, minimum=2)
        print(f"바닥면 라벨 득표 {counts} → {result['code']}", flush=True)
    elif allow_unlabeled and frames > 0:
        result.update(code=UNLABELED, bare_frames=bare_frames)
        print(f'바닥면 검사 {frames}장 | 깊이 확인 {bare_frames}장 | 유효 라벨 미검출 → 일반 N0', flush=True)
    if result['code'] == 'unknown':
        reason = ('라벨 검출 1장' if votes else '검사 영상 수신 실패' if not frames
                  else '스캔 라벨 충돌')
        result['diagnostic'] = dict(reason=reason, visible_frames=bare_frames, frames=frames)
        print(f'바닥 라벨 미확인 | {reason} | 유효 바닥면 {bare_frames}/{frames}장', flush=True)
    else:
        for hits in votes.values():
            best = max(hits, key=lambda h: h['similarity'])
            best.update(bottom=True, detected_frames=len(hits), total_frames=frames)
            result['hits'].append(best)
    return result


def sorting_result(expected, result):
    """Preserve actual detections and conflicts, default a final unknown to normal."""
    if expected != 'unknown' or result['code'] != 'unknown':
        return result
    print('바닥 검사 후 라벨 미확인 → 일반 N0', flush=True)
    return dict(result, code=UNLABELED, assumed_normal=True)


def record(folder, number, result, *, expected='unknown'):
    path = folder/'labels.json'
    data = json.loads(path.read_text())
    row, = [r for r in data['objects'] if r['id'] == number]
    require(row['code'] == expected and expected in ('unknown', 'conflict'), '검사 중 기존 라벨이 변경되었습니다.')
    if expected == 'conflict':
        row['scan_hits'] = row.get('hits', [])
    row.update(code=result['code'], hits=result['hits'], bottom_frames=result['frames'])
    if 'diagnostic' in result:
        row['bottom_diagnostic'] = result['diagnostic']
    else:
        row.pop('bottom_diagnostic', None)
    if result.get('assumed_normal'):
        row['assumed_normal'] = True
    elif row['code'] == UNLABELED:
        row['bare_frames'] = result['bare_frames']
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)
    print(f"물체 {number} | 작업대 바닥면 검사 {result['frames']}장 | {row['code']}", flush=True)


def camera_ready(camera, config):
    deadline = time.monotonic()+4
    while time.monotonic() < deadline:
        if camera.read(latest=True) is not None:
            require(camera.signature == config['camera'], '작업대 카메라 설정 또는 보정값 변경')
            return
        time.sleep(.03)
    raise ValueError('바닥면 검사용 작업대 RGB·깊이 수신 실패')
