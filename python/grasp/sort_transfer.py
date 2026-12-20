"""Preplan label-dependent transfers in base_link. Scene coordinates in mm."""
from copy import deepcopy
from dataclasses import dataclass
import json
import time

import cv2
import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

import bottom_label
from route_planning import PartialPathError
import loading_collision as collision
from camera import DEPTH_FRAMES, median_depth
from pick_one import (held_path, JAW, JOINTS, check_held, grip, gripper_state, opening,
                      plan_leg, pose_check, require, wait_arrival)
from scanning import FEEDBACK_TIMEOUT, execute_once, retry_read, stationary_pose
from tilt_geometry import MARGIN, clearance, parts
from tilt_rviz import animate_jaw, check_closure, flange

BUFFER = '버퍼'
BOX = '적재함'
ORIGINAL = '원래 자리'


def destination(code):
    if code == bottom_label.UNLABELED:
        return BOX
    if code in ('unknown', 'conflict'):
        return ORIGINAL
    require(isinstance(code, str) and len(code) == 2 and code[0] in 'FNH'
            and code[1] in '12345', f'지원하지 않는 라벨 {code}')
    return BUFFER if code[0] == 'F' else BOX


def labels(folder, order):
    rows = json.loads((folder/'labels.json').read_text())['objects']
    require(sorted(r['id'] for r in rows) == sorted(order), '스캔과 라벨 물체 번호 불일치')
    from scan_labels import SINGLE_VIEW_MIN, verdict
    codes = {}
    for row in rows:
        code = row['code']
        if code == bottom_label.UNLABELED:
            require(not row.get('hits') and (row.get('bottom_frames', 0) > 0
                    or (row.get('assumed_normal') and row.get('bottom_frames') == 0)),
                    f"물체 {row['id']} 무라벨 검사 근거 부족")
        elif destination(code) != ORIGINAL:
            # Older scans may have accepted a single weak template match.
            hits = row.get('hits', [])
            if verdict(hits) != code or not any(
                    h['similarity'] >= SINGLE_VIEW_MIN or
                    (h['view'] == 'worktable' and h.get('detected_frames', 1) >= 2)
                    for h in hits if h['code'] == code):
                raise ValueError(f"물체 {row['id']} 라벨 근거 부족 | 다시 스캔하세요.")
        codes[row['id']] = code
    return sorted(order, key=lambda i: destination(codes[i]) != ORIGINAL), codes


def options(code):
    if code == 'conflict':
        return (BUFFER,)
    return (BUFFER, BOX) if code == 'unknown' else (destination(code),)


class FloorMeasurementError(ValueError):
    """Insufficient floor evidence in a single depth batch."""


class LowBufferFloor(FloorMeasurementError):
    def __init__(self, offset):
        self.offset = offset
        super().__init__(f'바닥 높이 불일치 | 기준면 대비 {offset*1000:+.2f} mm')


def consistent_low_floor(mask, depth, delta, offset):
    # Require broad support, including the far side of the wrist view.
    y, x = np.nonzero(mask)
    quadrants = (x >= np.median(x)).astype(int) + 2*(y >= np.median(y))
    valid = (depth[mask] > 0) & (abs(delta) < .015)
    for q in range(4):
        region = quadrants == q
        errors = delta[region & valid] - offset
        if (len(errors) < max(20, .30*region.sum()) or abs(np.median(errors)) > .002
                or np.mean(abs(errors) <= .004) < .75):
            return False
    return True


def recover_floor(camera, depth, config, *, stacked=False, repick=False,
                  wrist_buffer=False, previous_offset=None):
    """Keep raised points, missing depths and occluded floor cells unavailable."""
    require(config['camera'] == camera.signature, '목적지 카메라 보정 변경 | 영역 재등록 필요')
    plane = np.array(config['plane'])
    mask = cv2.fillConvexPoly(np.zeros(depth.shape, np.uint8), np.int32(config['corners']), 1).astype(bool)
    rays = camera.rays[mask]
    normal = np.r_[-plane[:2], 1.]
    expected = (plane[2]-camera.origin@normal)/(rays@normal)
    floor = camera.origin + rays*expected[:, None]
    pts = camera.origin + rays*depth[mask][:, None]
    delta = pts@normal-plane[2]
    clear = (depth[mask] > 0) & (abs(delta) < .010)
    correction = 0.
    if stacked:
        require(np.mean(depth[mask]>0)>.55, '적재함 유효 깊이 부족')
    else:
        coverage = clear.sum() / max(1, clear.size)
        if coverage <= .30:
            valid = np.count_nonzero(depth[mask] > 0) / max(1, clear.size)
            raise FloorMeasurementError(
                f'바닥 관측 부족 | 바닥 {coverage:.2%} (30% 초과 필요), 유효 깊이 {valid:.2%}')
        offset = float(np.median(delta[clear]))
        if (wrist_buffer and -.008 <= offset <= -.005
                and consistent_low_floor(mask, depth, delta, offset)):
            if previous_offset is None or abs(previous_offset-offset) > .001:
                raise LowBufferFloor(offset)
            # Only raise measured points. Never lower targets or clear blocked rays.
            correction = -offset
            delta = delta + correction
            clear &= abs(delta) < .010
            if clear.mean() <= .30 or abs(np.median(delta[clear])) >= .005:
                raise FloorMeasurementError('보정 후 바닥 관측 부족')
            print(f'버퍼 바닥 2회 확인 | {previous_offset*1000:+.2f}, {offset*1000:+.2f} mm'
                  f' | 이번 점군 Z +{correction*1000:.2f} mm 보정', flush=True)
        elif not abs(offset) < .005:
            raise FloorMeasurementError(
                f'바닥 높이 불일치 | 기준면 대비 {offset*1000:+.2f} mm (절댓값 5 mm 미만 필요)')
    blocked = ~clear
    # Ignore only isolated invalid pixels surrounded by observed floor.
    image = np.zeros(depth.shape, np.uint8)
    image[mask] = blocked
    _, ids, stats, _ = cv2.connectedComponentsWithStats(image)
    blocked &= (stats[ids[mask], cv2.CC_STAT_AREA] >= 6) | ((depth[mask] > 0) & (delta > .010))
    if stacked and not repick:
        # Apply after connected-component filtering so nearby invalid pixels
        # cannot disappear just because an edge return was corrected.
        from loading_floor import matching_edge
        blocked &= ~matching_edge(config, mask, floor, delta, depth[mask])
    if repick:
        # A measured elevated return is retained at its actual XYZ. Its ray's
        # intersection with the floor is not a second obstacle during pickup.
        # Unknown depths remain blocked, as do all shadows for placement.
        blocked &= ~((depth[mask] > 0) & (delta > .010))
    # A tall object can project outside the taped polygon even while its
    # footprint is inside it. Include elevated returns around the boundary.
    world = camera.origin + camera.rays*depth[..., None]
    world[..., 2] += correction
    elevated = world[(depth > 0) & (world@normal-plane[2] > .010)]
    limits = ConvexHull(np.asarray(config['vertices_m'])[:, :2]).equations
    nearby = np.all(elevated[:, :2] @ limits[:, :2].T + limits[:, 2] <= .04, axis=1)
    return np.vstack((floor[blocked], elevated[nearby]))*1000


def read_depth(camera, motion, frames=None):
    clock = motion.node.get_clock()
    after = clock.now().nanoseconds
    deadline = time.monotonic()+6
    depths = []
    while len(depths) < DEPTH_FRAMES:
        require(not motion.stop.is_set() and time.monotonic() < deadline, '목적지 깊이 수집 중단')
        pair = camera.read(after_ns=after)
        if pair is None:
            time.sleep(.01)
            continue
        if frames is not None and pair[0] is not None:
            frames.append(pair)
        depths.append(pair[1])
        after = camera.stamp_ns+1
    require(abs(clock.now().nanoseconds-after) < 500_000_000, '목적지 깊이 지연')
    return median_depth(depths)


def observe(camera, config, motion, wrist=False, *, stacked=False, frames=None, previous_offset=None):
    from buffer_area import check_pose, viewpoint
    depth = read_depth(camera, motion, frames)
    if wrist:
        check_pose(viewpoint(), motion.feedback.at_rest(camera.stamp_ns))
    return recover_floor(camera, depth, config, stacked=stacked, repick=frames is not None,
                         wrist_buffer=wrist, previous_offset=previous_offset)


@dataclass
class Area:
    config: dict
    obstacles: np.ndarray
    solids: tuple = ()
    released: object = None
    roof: dict = None

    @property
    def plane(self):
        return np.array(self.config['plane'])

    @property
    def corners(self):
        return np.array(self.config['vertices_m'])*1000


def height(plane, xy):
    return xy @ plane[:2] + plane[2]*1000


def placements(payload, plane, area, *, loading=False, cargo=None):
    """Try well separated positions, retaining the original support face."""
    contact = None
    if loading and (cargo is not None or len(payload) >= 80):
        from packing import measure, outline, support_ok, has_geometry
        spec = cargo if cargo is not None else measure(payload, plane)
        if has_geometry(spec):
            contact = outline(spec, True)
    points = area.corners[:, :2]
    sides = ConvexHull(points).equations
    lo, hi = points.min(0), points.max(0)
    grid = np.mgrid[lo[0]:hi[0]:15., lo[1]:hi[1]:15.].reshape(2, -1).T
    center = (np.asarray(cargo['center']) if cargo is not None else
              (payload[:, :2].min(0)+payload[:, :2].max(0))/2)
    aligned = cargo is not None and not cargo['shape'].startswith('C')
    if aligned:
        edge_angle = cv2.minAreaRect(np.float32(points))[2]
        period = 60 if cargo['shape'].startswith('HEX') and not cargo['pose'] else 90
    base = bottom_label.support(payload, plane)
    origin = np.r_[center, height(plane, center)]
    hull = payload[ConvexHull(payload[:, :2]).vertices]
    tree = cKDTree(area.obstacles[:, :2]) if len(area.obstacles) else None
    axis = np.linalg.svd(points-points.mean(0), full_matrices=False)[2][0]
    ranked = []
    for xy in grid:
        if np.max(sides[:, :2]@xy+sides[:, 2]) > -20:
            continue
        yaw = np.arctan2(*xy[::-1])-np.arctan2(*center[::-1])
        if aligned:
            # Choose the sector nearest the radial transfer to limit wrist travel.
            offset = edge_angle-cargo['yaw']
            yaw = np.deg2rad(offset + period*round((np.rad2deg(yaw)-offset)/period))
        rot = Rotation.from_euler('z', yaw).as_matrix()
        move = np.eye(4)
        move[:3, :3] = rot
        move[:3, 3] = np.r_[xy, height(area.plane, xy)]-rot@origin
        foot = base @ rot.T + move[:3, 3]
        # Keep the lowest support vertex just above the destination plane.
        move[2, 3] += 1.5 + np.max(height(area.plane, foot[:, :2])-foot[:, 2])
        footprint = (hull @ rot.T + move[:3, 3])[:, :2]
        edge = -np.max(footprint @ sides[:, :2].T + sides[:, 2])
        if edge < 12 and (contact is None or not support_ok(
                contact @ rot[:2,:2].T + move[:2,3], [points])):
            continue
        radius = np.linalg.norm(footprint-xy, axis=1).max()
        gap = tree.query(xy)[0]-radius if tree else 200.
        if gap < 20:
            continue
        # Prefer an end of the long axis, leaving room for subsequent objects.
        offset = abs((xy-points.mean(0))@axis)
        score = min(edge, 23.)+min(gap, 60.)+.06*offset-.015*np.linalg.norm(xy)
        move[:3, 3] /= 1000
        ranked.append((score, move))
    ranked.sort(key=lambda x: -x[0])
    tried = []
    for _, move in ranked:
        xy = (move[:3,:3]@origin + move[:3,3]*1000)[:2]
        if all(np.linalg.norm(xy-p) > 25 for p in tried):
            tried.append(xy)
            yield move


def endpoint(leg):
    jt = leg[3].joint_trajectory
    return np.array(jt.points[-1].positions)[[jt.joint_names.index(j) for j in JOINTS]]


def shifted(pose, dz):
    out = pose.copy()
    out[2, 3] += dz
    return out


def poses_for(move, legs, target_z, source_z, front, *, bypass=False):
    _, grasp, _, _ = legs[1]
    drop = move @ grasp
    high = shifted(grasp, target_z-source_z)
    upper = shifted(drop, high[2,3]-drop[2,3])
    # Follow the same tool axis as the validated grasp while opening and exiting.
    retreat = move @ legs[0][1]
    middle = Rotation.from_matrix(move[:3,:3]).as_rotvec()/2
    midway = high.copy()
    midway[:3,:3] = Rotation.from_rotvec(middle).as_matrix() @ high[:3,:3]
    xy = high[:2,3]+upper[:2,3]
    # The usual 580 mm arc crosses the wrist-only buffer. For an unobserved
    # buffer try an inner waypoint, then check the entire planned trajectory.
    midway[:2,3] = xy/np.linalg.norm(xy)*(.30 if bypass else .58)
    return [('이송 높이 상승', high), ('이송 경유', midway), ('배치 상공', upper),
            ('배치 하강', drop), ('개방 후 후퇴', retreat),
            ('후퇴 상승', shifted(retreat, high[2,3]-retreat[2,3])),
            ('빈 그리퍼 경유', midway), ('정면 복귀', front)]


@dataclass
class Route:
    name: str
    legs: list
    display: object
    obstacles: np.ndarray
    plane: np.ndarray
    placed: np.ndarray
    release: int = 3
    arrival: tuple = None


def corridor_height(obstacles, waypoints, radius):
    """Estimate cruise height along the nominal flange path, all inputs in mm."""
    highest = 0.
    for a,b in zip(waypoints,waypoints[1:]):
        delta = b-a
        offset = obstacles[:,:2]-a
        fraction = np.clip(offset @ delta / max(delta @ delta, 1e-12), 0., 1.)
        near = np.linalg.norm(offset-fraction[:,None]*delta,axis=1) <= radius+MARGIN
        if near.any():
            highest = max(highest, obstacles[near,2].max())
    return highest


def local_height(obstacles, footprint, floor_z):
    """Conservative XY bounds of the current tool or load, including clearance."""
    lo = footprint[:,:2].min(0)-MARGIN
    hi = footprint[:,:2].max(0)+MARGIN
    xy = obstacles[:,:2]
    near = (xy[:,0]>=lo[0]) & (xy[:,0]<=hi[0]) & (xy[:,1]>=lo[1]) & (xy[:,1]<=hi[1])
    return max(floor_z, obstacles[near,2].max()) if near.any() else floor_z


def sampled_poses(tr):
    jt = tr.joint_trajectory
    order = [jt.joint_names.index(j) for j in JOINTS]
    path = np.array([point.positions for point in jt.points])[:, order]
    samples = [path[0]]
    for a, b in zip(path, path[1:]):
        steps = max(1, int(np.ceil(np.max(abs(b-a))/.01)))
        samples.extend(np.linspace(a, b, steps+1)[1:])
    for joints in samples:
        yield flange(joints)


def verify_empty(tr, solids):
    if solids:
        model = collision.tool_model(parts(0.))
        previous = None
        for pose in sampled_poses(tr):
            collision.check_pose('버퍼 촬영', pose, solids, model, previous=previous)
            previous = pose


def verify_pick_solids(legs, extra, solids, payload, plane, obstacles):
    if not solids and not len(obstacles):
        return
    grasp = legs[1][1]
    collision.check_opening('파지', grasp, solids)
    load = np.vstack((payload, bottom_label.support(payload, plane)))
    load = load[ConvexHull(load).vertices]
    tree = collision.camera_tree(obstacles)
    prefix = bottom_label.transfer_prefix(extra) if extra else []
    for index, (label, _, angle, tr) in enumerate([*legs[:3], *prefix]):
        model = collision.tool_model(parts(angle))
        previous = None
        for pose in sampled_poses(tr):
            cargo = bottom_label.transform(load, grasp, pose) if index >= 2 else None
            collision.check_pose(label, pose, solids, model, cargo, tree=tree, previous=previous)
            previous = pose


def verify_transfer(leg, idx, start, support, source, dest, obstacles, floor_z, load,
                    solids=(), released=None):
    label, goal, angle, tr = leg
    pieces = list(parts(angle))
    model = collision.tool_model(pieces)
    tool = model[0]
    plane = source if idx == 0 else dest
    tree = collision.camera_tree(obstacles)
    previous = None
    for pose in sampled_poses(tr):
        cargo = bottom_label.transform(load, start, pose) if idx <= 3 else None
        collision.check_pose(label, pose, solids, model, cargo, released if idx >= 4 else None,
                             tree, previous)
        previous = pose
        floor, gap = clearance(pose, plane, obstacles, pieces)
        require(min(floor, gap) >= MARGIN, f'{label} 그리퍼 간섭')
        if idx <= 3:
            base = bottom_label.transform(support, start, pose)
            if idx in (0, 3):
                intended = bottom_label.transform(support, start, goal)
                require(np.linalg.norm(base[:, :2]-intended[:, :2], axis=1).max() <= 3,
                        f'{label} 수직 이탈')
                require(np.min(base[:, 2]-height(plane, base[:, :2])) >= -.5, f'{label} 바닥 간섭')
            else:
                highest = local_height(obstacles, cargo, floor_z)
                require(cargo[:,2].min() >= highest+MARGIN, '이송 중 물체 높이 부족')
        elif idx >= 5:
            world = tool @ pose[:3,:3].T + pose[:3,3]*1000
            lowest = world[:,2].min()
            highest = local_height(obstacles, world, floor_z)
            require(lowest >= highest+MARGIN,
                    f'{label} 후퇴 여유 부족 | 그리퍼 Z {lowest:.1f} mm, 경로 내 필요 Z {highest+MARGIN:.1f} mm')


class BufferSurveyNeeded(ValueError):
    """A route cannot be verified without current wrist depth."""


def check_buffer_bypass(region, legs, grasp, payload):
    """Exclude the full vertical column, including the 40 mm observation halo."""
    from itertools import product
    faces = ConvexHull(region).equations
    # A separating buffer edge must exist for every sampled tool/load box.
    def corners(points):
        return np.array(list(product(*zip(points.min(0),points.max(0)))))

    tool = corners(np.vstack([piece for angle in np.linspace(0.,.93,12)
                              for piece in parts(angle)]))
    load = corners((payload-grasp[:3,3]*1000)@grasp[:3,:3])
    local = np.vstack((tool,load))
    for _,_,_,tr in legs:
        jt = tr.joint_trajectory
        order = [jt.joint_names.index(j) for j in JOINTS]
        prev = np.asarray(jt.points[0].positions)[order]
        for point in jt.points:
            end = np.asarray(point.positions)[order]
            steps = max(1,int(np.ceil(np.max(abs(end-prev))/.01)))
            for i in range(1,steps+1):
                pose = flange(prev+(end-prev)*(i/steps))
                xy = local@pose[:2,:3].T+pose[:2,3]*1000
                if not np.any(np.min(xy@faces[:,:2].T+faces[:,2],axis=0)>40+MARGIN):
                    raise BufferSurveyNeeded('이송 경로가 버퍼 인접 영역을 통과합니다.')
            prev = end


def build_route(planner, name, area, plane, payload, others, start, front, display, legs, extra,
                move, *, bypass=False, buffer_region=None, next_pick=None, search=None):
    from route_planning import RouteSearch
    if search is None:
        search = RouteSearch()
    # Only plan alternatives here. deliver() sends the selected route once.
    require(not bypass or buffer_region is not None, '버퍼 우회 검사 영역 누락')
    modes = (True, False) if name == BOX else (False,)
    # One placement and one immutable scene only. Never share with another move.
    verified = set()
    for direct in modes:
        for target in ((next_pick, None) if next_pick is not None else (None,)):
            try:
                result = _plan_route(planner, name, area, plane, payload, others, start, front,
                                     display, legs, extra, move, bypass=bypass, direct=direct,
                                     next_pick=target, search=search, verified=verified)
                if bypass:
                    load = np.vstack((payload, bottom_label.support(payload, plane)))
                    check_buffer_bypass(buffer_region, [*legs[:3], *result.legs], legs[1][1], load)
                return result
            except ValueError as exc:
                if str(exc) in ('중단 요청', 'Stopped by operator'):
                    raise
                if target is not None:
                    print(f'다음 물체 직행 제외 | {exc} | 정면 복귀 검토', flush=True)
                elif direct:
                    print(f'적재함 직행 제외 | {exc} | 경유 경로 검토', flush=True)
                else:
                    raise


def _plan_route(planner, name, area, plane, payload, others, start, front, display, legs, extra,
                move, *, bypass, direct, next_pick, search, verified):
    grasp = legs[1][1]
    support = bottom_label.support(payload, plane)
    src_z = np.min(support[:,2])/1000
    placed = payload @ move[:3,:3].T + move[:3,3]*1000
    obstacles = np.vstack((others, area.obstacles))
    floor_z = max(area.corners[:,2].max(), 0.)
    # Keep the full load envelope, including its hidden underside and tilted sides.
    load = np.vstack((payload,support))
    load = load[ConvexHull(load).vertices]
    prefix = bottom_label.transfer_prefix(extra) if extra else []
    source = prefix[-1] if prefix else legs[2]
    joints, prev = endpoint(source), source[1]
    restored_z = prev[2, 3] - grasp[2, 3] + src_z
    # XY waypoints are independent of cruise height. Use the corridor only
    # for planning. Verification below always sees the complete scene.
    trial = poses_for(move, legs, restored_z, src_z, front, bypass=bypass)
    cruise = (0,2,5,6,7) if direct else (0,1,2,5,6,7)
    if next_pick is not None:
        cruise = tuple(i for i in cruise if i != 6)
        trial[7] = ('다음 물체 상공 직행', next_pick[1])
    waypoints = [trial[i][1][:2,3]*1000 for i in cruise]
    tool = np.vstack(list(parts(0))) @ grasp[:3,:3].T
    radius = max(np.linalg.norm(tool[:,:2],axis=1).max(),
                 np.linalg.norm(load[:,:2]-waypoints[0],axis=1).max())
    highest = max(floor_z, placed[:,2].max(), corridor_height(obstacles, waypoints, radius))
    transit_z = max(.17, (highest+50)/1000, restored_z)
    route = poses_for(move, legs, transit_z, src_z, front, bypass=bypass)
    if next_pick is not None:
        route[7] = trial[7]
    # The drop pose is independent of the cruise height and return path.
    if 'opening' not in verified:
        collision.check_opening("배치 개방", route[3][1], area.solids)
        check_closure(route[3][1], area.plane, obstacles)
        verified.add('opening')
    # Keep canonical stage indices for clearance checks, even without the ascent.
    first = 1 if prefix and transit_z == restored_z else 0
    transfers = []
    after_release = np.vstack((obstacles, placed))
    steps = list(enumerate(route[first:], start=first))
    if area.roof is not None:
        steps.insert(6-first, (5, (ROOF_VIEW, roof_view(area.roof, area.plane))))
    for index, (label, goal) in steps:
        if (direct and index == 1) or (next_pick is not None and index == 6):
            continue
        if direct and index == 2:
            label = '적재함 상공 직행'
        angle = legs[2][2] if index <= 3 else 0.
        distance = np.linalg.norm(prev[:3,3]-goal[:3,3])
        transit = index in (1, 2) or index >= 5
        key = (index, label, tuple(joints), tuple(goal.flat), angle, distance, transit)
        try:
            tr, joints = search.leg(plan_leg, planner, joints, goal, angle, distance, transit=transit)
        except PartialPathError as first_error:
            if name != BOX:
                raise
            # Replan the complete segment from its original joints. Never use a partial result.
            try:
                tr, joints = search.leg(plan_leg, planner, joints, goal, angle, distance,
                                        transit=transit, fine=True)
            except PartialPathError as retry_error:
                raise PartialPathError(f'{label} | 3 mm {first_error} | 1.5 mm {retry_error}') from retry_error
            print(f'{label} | {first_error} | 1.5 mm 간격 재계획 완료', flush=True)
        pose_check(flange(joints), goal)
        leg = (label, goal, angle, tr)
        if key not in verified:
            scene = after_release if index >= 5 else obstacles
            verify_transfer(leg, index, grasp, support, plane, area.plane, scene, floor_z, load,
                            area.solids, area.released)
            verified.add(key)
        transfers.append(leg)
        if index == 3:
            release = len(transfers)-1
        prev = goal
    if next_pick is None:
        require(np.max(abs(joints-start)) < .008, '이송 후 정면 관절 불일치')
    else:
        require(np.max(abs(joints-next_pick[0])) < .005, '다음 파지 시작 관절 불일치')
    preview = deepcopy(display)
    del preview.trajectory[3+len(prefix):]
    for step, (_, goal, angle, tr) in enumerate(transfers):
        copy = deepcopy(tr)
        jt = copy.joint_trajectory
        jt.joint_names.append(JAW)
        for p in jt.points:
            p.positions.append(float(angle))
            for field in (p.velocities, p.accelerations, p.effort):
                if field:
                    field.append(0.)
        if step == release:
            animate_jaw(jt, angle, 0., goal, area.plane, obstacles)
        preview.trajectory.append(copy)
    return Route(name, transfers, preview, obstacles, area.plane, placed, release=release, arrival=next_pick)


def plan_transfer(planner, name, area, plane, payload, others, start, front, display, legs, extra, cargo=None, next_pick=None):
    error = '경계와 기존 물체 사이에 빈 공간 부족'
    for count, move in enumerate(placements(payload, plane, area, loading=name == BOX, cargo=cargo)):
        if count >= 8:
            break
        try:
            return build_route(planner, name, area, plane, payload, others, start, front,
                               display, legs, extra, move, next_pick=next_pick)
        except ValueError as exc:
            error = str(exc)
            print(f'{name} 배치 후보 제외 | {error}', flush=True)
    raise ValueError(f'{name} 배치 불가 | {error}')


ROOF_VIEW = '적재 윗면 손목 확인'


def roof_view(row, plane):
    from scanning import wrist_transform
    xy = np.asarray(row['center'])
    optical = np.diag([1., -1., -1., 1.])
    optical[:3,3] = np.r_[xy, height(plane,xy)+row['top']+330]/1000
    return optical @ np.linalg.inv(wrist_transform())


def wrist_roof(camera, motion, goal):
    from scanning import wrist_transform
    def capture():
        depth = read_depth(camera, motion)
        measured, _ = motion.feedback.at_rest(camera.stamp_ns)
        pose_check(measured, goal)
        transform = measured @ wrist_transform()
        ok = depth > 0
        points = camera.optical_rays[ok]*depth[ok,None]
        return (points @ transform[:3,:3].T + transform[:3,3])*1000
    return retry_read(motion, capture, FEEDBACK_TIMEOUT)


def deliver(route, motion, send, held, *, inspect=None, spec=None):
    """Follow the selected preview only. Never release on an unverified arrival."""
    for idx, (label, goal, _, trajectory) in enumerate(route.legs):
        def guard():
            require(not motion.stop.is_set(), '중단 요청')
            if idx <= route.release:
                check_held(send, held)
            else:
                require(opening(send) >= 98 and gripper_state(send) == 1, '배치 후 개방 확인 실패')
        guard()
        print(f'{route.name} | {label}', flush=True)
        if idx <= route.release:
            trajectory = held_path(trajectory, spec)
        execute_once(motion, trajectory, guard)
        time.sleep(.4)
        wait_arrival(motion, goal, guard)
        guard()
        if label == ROOF_VIEW:
            require(idx > route.release and inspect is not None, '손목 검증 순서 오류')
            inspect(goal)
            guard()
        if idx == route.release:
            measured, _ = stationary_pose(motion, guard=guard)
            pose_check(measured, goal)
            check_closure(measured, route.plane, route.obstacles)
            guard()
            grip(send)


def observe_buffer(wrist, saved, motion, frames):
    previous_offset = None
    # The pose must match the new image, so discard the entire failed batch.
    def capture():
        batch = []
        options = {'frames': batch} if frames is not None else {}
        if previous_offset is not None:
            options["previous_offset"] = previous_offset
        points = observe(wrist, saved, motion, wrist=True, **options)
        return points, batch

    for attempt in range(2):
        try:
            points, batch = retry_read(motion, capture, FEEDBACK_TIMEOUT)
            break
        except FloorMeasurementError as exc:
            if attempt or motion.stop.is_set():
                raise FloorMeasurementError(f'버퍼 {exc}') from exc
            if isinstance(exc, LowBufferFloor):
                previous_offset = exc.offset
            print(f'버퍼 {exc} | 같은 자세에서 새 깊이 {DEPTH_FRAMES}장 재측정', flush=True)
    if frames is not None:
        frames.extend(batch)
    return points


def run_survey(motion, send, fixed, config, display, checks, start, q, goal, front, capture):
    error = None
    for idx, target in enumerate((goal, front)):
        require(np.max(abs(motion.measured()-(q if idx else start))) < .01, '촬영 출발 자세 불일치')
        checks[idx]()
        require(fixed.signature == config['camera'], '작업대 보정 변경 | 다시 스캔하세요.')
        require(opening(send) >= 98 and gripper_state(send) == 1, 'AG95 완전 열림 필요')
        require(not motion.stop.is_set(), '중단 요청')
        motion.execute_checked(display.trajectory[idx])
        time.sleep(.5)
        wait_arrival(motion, target)
        if not idx:
            try:
                obstacles = capture()
            except ValueError as exc:
                # Finish only the approved empty return when sensing fails.
                error = exc
    if error is not None:
        raise error
    return obstacles


def survey_floor(sorter, planner, send, box, center, solids):
    """Inspect a missing loading footprint before pickup, returning to the same joints."""
    from front_return import plan_home
    from scanning import DisplayTrajectory
    motion = sorter.motion
    start, front = sorter.entry if sorter.entry is not None else (sorter.start, sorter.front)
    floor = height(box.plane, np.asarray(center))
    top = max([0.] + [s.hi[2] - floor for s in solids])
    goal = roof_view(dict(center=center, top=top), box.plane)
    display = DisplayTrajectory()
    display.trajectory_start.joint_state.name = JOINTS
    display.trajectory_start.joint_state.position = start.tolist()
    checks = []
    pieces = list(parts(0.))
    model = collision.tool_model(pieces)
    tree = collision.camera_tree(box.obstacles)
    try:
        _, q = plan_leg(planner, planner.cart, planner.fk, start, goal, 0.,
                        np.linalg.norm(front[:3,3]-goal[:3,3]), transit=True)
        pose_check(flange(q), goal)
        for a, b in ((start, q), (q, start)):
            tr, check = plan_home(motion, sorter.fixed, None, sorter.config, a, b, scan_speed=True)
            previous = None
            for pose in sampled_poses(tr):
                collision.check_pose('적재함 촬영', pose, solids, model, tree=tree, previous=previous)
                require(min(clearance(pose, box.plane, box.obstacles, pieces)) >= MARGIN,
                        '적재함 촬영 그리퍼 간섭')
                previous = pose
            display.trajectory.append(tr)
            checks.append(check)
    except ValueError as exc:
        require(not motion.stop.is_set(), '중단 요청')
        print(f'손목 바닥 촬영 경로 제외 | {exc}', flush=True)
        return None
    sorter.pub.publish(display)
    approve(sorter.confirm, '빈 그리퍼로 적재함 바닥을 촬영한 뒤 출발 자세로 복귀합니다.')
    return run_survey(motion, send, sorter.fixed, sorter.config, display, checks, start, q,
                      goal, front, lambda: wrist_roof(sorter.wrist, motion, goal))


def survey(motion, pub, confirm, send, fixed, config, wrist, start, front, *, frames=None,
           connection=None, solids=()):
    """Preview the empty-gripper round trip before taking the wrist depth sample."""
    from buffer_area import viewpoint, CONFIG
    from front_return import plan_home
    from scanning import DisplayTrajectory
    goal, q = viewpoint()
    saved = json.loads(CONFIG.read_text())
    def round_trip(origin):
        display = DisplayTrajectory()
        display.trajectory_start.joint_state.name = JOINTS
        display.trajectory_start.joint_state.position = origin.tolist()
        checks = []
        for a, b in ((origin, q), (q, origin)):
            tr, check = plan_home(motion, fixed, None, config, a, b, scan_speed=True)
            verify_empty(tr, solids)
            display.trajectory.append(tr)
            checks.append(check)
        return display, checks

    if connection is not None and connection[0].entry is not None:
        sorter, legs, previous = connection
        try:
            display, checks = round_trip(sorter.entry[0])
        except ValueError as exc:
            # Only planning may fall back. Never replay a failed movement.
            require(not motion.stop.is_set(), '중단 요청')
            print(f'버퍼 촬영 직행 제외 | {exc}', flush=True)
            if solids:
                verify_empty(legs[5][3], solids)
            sorter.before_survey(legs, previous, send)
            display, checks = round_trip(start)
        else:
            start, front = sorter.entry
    else:
        display, checks = round_trip(start)
    pub.publish(display)
    approve(confirm, '빈 그리퍼로 버퍼 촬영 자세까지 이동한 뒤 출발 자세로 복귀합니다. 버퍼 위쪽 이동 공간을 확인하세요.')
    obstacles = run_survey(motion, send, fixed, config, display, checks, start, q, goal, front,
                           lambda: observe_buffer(wrist, saved, motion, frames))
    return Area(saved, obstacles)


def approve(confirm, text):
    print(text, flush=True)
    answer = (confirm or input)('분류 이송 | '+text+' | RViz 경로·주변 공간·비상정지 확인 후 A, 취소 Enter: ')
    require(answer.strip().upper() == 'A', '실행 취소')


class Sorter:
    entry = None
    next_pick = None

    def publish_route(self, display):
        if self.entry is not None:
            display = deepcopy(display)
            del display.trajectory[0]
            display.trajectory_start.joint_state.position = [*self.entry[0].tolist(), 0.]
        self.pub.publish(display)

    def before_survey(self, legs, display, send):
        if self.entry is None:
            return
        # The survey round trip is validated from front. Reuse the checked
        # empty return from the same overhead pose, without descending.
        _, goal, _, tr = legs[5]
        jt = tr.joint_trajectory
        q = np.asarray(jt.points[0].positions)[[jt.joint_names.index(j) for j in JOINTS]]
        require(np.max(abs(q-self.entry[0])) < .005, '버퍼 촬영 복귀 연결 불일치')
        preview = deepcopy(display)
        preview.trajectory_start.joint_state.position = [*q.tolist(), 0.]
        del preview.trajectory[:-1]
        self.pub.publish(preview)
        approve(self.confirm, '버퍼 촬영을 위한 정면 복귀')
        def guard():
            require(not self.motion.stop.is_set(), '중단 요청')
            require(opening(send) >= 98 and gripper_state(send) == 1, 'AG95 완전 열림 필요')
        guard()
        require(np.max(abs(self.motion.measured()-q)) < .01, '버퍼 촬영 출발 관절 불일치')
        pose_check(stationary_pose(self.motion)[0], self.entry[1])
        execute_once(self.motion, tr, guard)
        wait_arrival(self.motion, goal, guard)
        self.entry = None

    def __init__(self, node, codes, motion, config, start, front, pub, confirm, *, project=None):
        from camera import Camera
        from buffer_area import viewpoint, CONFIG
        from scanning import wrist_transform
        from workspace import LOADING_CONFIG
        self.motion, self.config = motion, config
        self.pub, self.confirm = pub, confirm
        self.start, self.front = start, front
        self.codes = codes
        needed = {name for code in codes.values() for name in options(code)}
        if project is not None:
            needed.update((BOX,BUFFER))
        self.reserved = {name: [] for name in needed}
        self.buffer = None
        if BOX in needed:
            self.box_config = json.loads(LOADING_CONFIG.read_text())
            self.box = Camera(node, 'loading_box', depth_only=True, queue_size=DEPTH_FRAMES)
        if BUFFER in needed:
            transform = viewpoint()[0] @ wrist_transform()
            require(np.allclose(transform, json.loads(CONFIG.read_text())['camera']['transform']),
                    '버퍼 자세 또는 보정 변경 | 영역 재등록 필요')
            recheck = project is not None and (
                any(destination(c)==ORIGINAL for c in codes.values()) or
                any(destination(row['code'])==ORIGINAL for row in project.in_zone(BUFFER)))
            self.wrist = Camera(node, 'wrist', transform=transform, depth_only=not recheck,
                                queue_size=DEPTH_FRAMES)
            self.fixed = Camera(node, depth_only=True, queue_size=DEPTH_FRAMES)

    def prepare(self, number, planner, send, plane, payload, others, display, legs, extra):
        code = self.codes[number]
        require(bool(extra) == (code == 'unknown'), '라벨 검사 경로와 판정 불일치')
        needed = options(code)
        areas = {}
        if BUFFER in needed:
            if self.buffer is None:
                self.buffer = survey(self.motion, self.pub, self.confirm, send, self.fixed,
                                     self.config, self.wrist, self.start, self.front,
                                     connection=(self, legs, display))
            areas[BUFFER] = self.buffer
        if BOX in needed:
            areas[BOX] = Area(self.box_config, observe(self.box, self.box_config, self.motion))
        # A previously placed object remains reserved even if a new view misses it.
        routes = {}
        cargo = None
        if payload is not None and len(payload)>=80:
            from packing import has_geometry, measure
            from placement_pose import carried
            spec = getattr(self, "specs", {}).get(number) or measure(payload,plane)
            if has_geometry(spec):
                cargo,payload,_,estimate = carried(spec,legs[1][1],payload)
                if estimate['turn']:
                    from tilt_execute import recheck
                    nearby = np.vstack([others,*(a.obstacles for a in areas.values())])
                    recheck(legs,plane,payload,nearby)
                    if extra:
                        bottom_label.verify(extra,legs[1][1],plane,payload,nearby)
        for name, area in areas.items():
            all_points = np.vstack([others, *(a.obstacles for k, a in areas.items() if k != name),
                                    *(p for k, group in self.reserved.items() if k != name for p in group)])
            scene = Area(area.config, np.vstack([area.obstacles, *self.reserved[name]]))
            routes[name] = plan_transfer(planner, name, scene, plane, payload, all_points,
                                         self.start, self.front, display, legs, extra, cargo, self.next_pick)
        previews = [(k, r.display) for k, r in routes.items()]
        if code == 'unknown':
            previews.append((ORIGINAL, display))
        for index, (name, preview) in enumerate(previews, 1):
            self.publish_route(preview)
            prefix = '바닥면 검사 후 ' if extra else ''
            branch = {BUFFER:'불일치' if code == 'conflict' else '취급주의', BOX:'일반·중량', ORIGINAL:'미확인·불일치'}[name]
            approve(self.confirm, f'물체 {number} ({index}/{len(previews)}) {prefix}{branch} → {name}. '
                    '모든 후보 승인 후 한 경로만 실행합니다. 남은 물체와 목적지 상태를 유지하세요.')

        def dispatch(result, held):
            label = code if result is None else result['code']
            name = BUFFER if code == 'conflict' else destination(label)
            print(f'물체 {number} | {label} → {name}', flush=True)
            if name == ORIGINAL:
                self.entry = None
                return False
            route = routes[name]
            if cargo is not None:
                from project_run import verify_grip
                start_pose = bottom_label.transfer_prefix(extra)[-1][1] if extra else legs[2][1]
                verify_grip(dict(cargo,id=number,alignment=estimate,transfer_start=start_pose),
                            self,send,held)
            deliver(route, self.motion, send, held, spec=cargo)
            self.entry = route.arrival if self.next_pick is not None else None
            self.reserved[name].append(route.placed)
            if name == BUFFER:
                self.buffer = None
            return True
        return dispatch

