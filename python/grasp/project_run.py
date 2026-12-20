"""Physical batch bookkeeping. A move is counted only after placement."""
import json
from route_planning import PartialPathError, RouteSearch, diverse, remaining_branches
from pathlib import Path
from dataclasses import replace
from loading_collision import Solid, check_camera_path
from scipy.spatial import ConvexHull
import cv2
import numpy as np

from packing import (BOX, BUFFER, ROOT, has_geometry, batch, boundary, choices,
                     outline, priority, rotation, contacts, checked_stack, LEVEL_TOL, MIN_MARGIN, UnsupportedCenter)
from pick_one import require
from placement_pose import (PartialRoof, carried, confirm_carry, height, mask, observe_item,
                            validate_placement)


RELEASE_GAP_MM = 1.5


class DeferNormal(ValueError):
    """No verified normal placement before pickup."""


def unresolved_floor(floor, rows, config):
    """Keep blocked floor rays unless a verified load lies between camera and floor."""
    transform = np.asarray(config.get('camera', {}).get('transform'), float)
    if not len(floor) or transform.shape != (4, 4) or not np.isfinite(transform).all():
        return floor
    eye = transform[:3, 3] * 1000
    plane = np.asarray(config['plane'])
    h = height(eye[None], plane)[0]
    for row in rows:
        if not row.get('placement', {}).get('actual') or not 0 <= row['z'] < row['top'] < h:
            continue
        # Project the entire convex solid, including the waist of a lying hex.
        vertices = Solid(row, plane).xyz
        scale = h / (h - height(vertices, plane))
        shadow = eye[:2] + (vertices[:, :2] - eye[:2]) * scale[:, None]
        floor = floor[~mask(floor, shadow)]
        if not len(floor):
            break
    return floor


def merge_floor(scene, wrist):
    """Use positive floor observations only. Preserve both cameras' raised returns."""
    from scipy.spatial import cKDTree
    wrist = wrist[np.isfinite(wrist).all(axis=1)]
    wrist = wrist[mask(wrist, boundary(scene.config), 40)]
    levels = height(wrist, scene.plane)
    clear = wrist[abs(levels) < 10]
    points = scene.obstacles
    missing = abs(height(points, scene.plane)) < 1e-6
    if len(clear):
        missing[missing] = cKDTree(clear[:, :2]).query(points[missing, :2])[0] <= 1.5
    else:
        missing[:] = False
    raised = wrist[levels >= 10]
    print(f'손목 바닥 확인 | 누락 해소 {missing.sum()}점, 돌출 관측 {len(raised)}점', flush=True)
    return replace(scene, obstacles=np.vstack((points[~missing], raised)))


def needs_wrist(row, existing, config):
    """Predict visibility of the roof, including the calibrated depth crop."""
    cam = config.get('camera')
    if not cam:
        return False
    plane = np.asarray(config['plane'])
    xy = outline(row, True)
    roof = np.column_stack((xy, xy@plane[:2]+plane[2]*1000+row['top']))
    transform = np.asarray(cam['transform'])
    origin = transform[:3,3]*1000
    local = (roof-origin)@transform[:3,:3]
    if np.min(local[:,2]) < 280 or not mask(roof,boundary(config),40).all():
        return True
    pixels = cv2.projectPoints(local, np.zeros(3), np.zeros(3),
                               np.asarray(cam['k'],float).reshape(3,3),
                               np.asarray(cam.get('d', []),float))[0].reshape(-1,2)
    if (pixels < 3).any() or (pixels >= np.array(cam['shape'][::-1])-3).any():
        return True
    # Project the upper outline of taller columns onto the candidate roof plane.
    eye = float(height(origin[None,:],plane)[0])
    for other in existing:
        if other['top'] <= row['top']:
            continue
        if eye <= other['top']:
            return True
        base = outline(other)
        shadow = origin[:2]+(base-origin[:2])*(eye-row['top'])/(eye-other['top'])
        hull = cv2.convexHull(np.float32(np.vstack((base,shadow))))
        if cv2.intersectConvexConvex(hull,xy)[0] > 0:
            return True
    return False


def rank_loading(plans, region, preferred, existing=(), config=None):
    """Reserve floor until the five heavy items are down, then balance heights."""
    faces = ConvexHull(region).equations

    reserve = sum(p['code'].startswith('H') for p in existing) < 5
    inward = region.mean(axis=0)
    inward = inward/max(1.,np.linalg.norm(inward))

    def rank(plan):
        distance = (np.linalg.norm(np.subtract(plan['center'], preferred['center']))
                    if preferred else 0.)
        edges = 0
        offset = float("inf")
        if not plan['z']:
            gaps = -(outline(plan) @ faces[:, :2].T + faces[:, 2]).max(axis=0)
            if gaps.min() >= -.001:
                edges = np.count_nonzero(gaps <= 1.)
                offset = round(float(sum(sorted(gaps)[:2])), 2)
        normal = plan['code'].startswith('N')
        stack = bool(plan['z'])
        on_heavy = stack and any(existing[j]['code'].startswith('H')
                                 for j in contacts([*existing,plan],len(existing),region))
        # Prefer filling the far side before a tall near column blocks access.
        reach = float(np.dot(plan['center'],inward))
        blind = stack and config is not None and needs_wrist(plan,existing,config)
        return (normal and reserve and not stack, int(plan['top']//25), blind, not on_heavy,
                -edges, offset, -int(reach//40), -plan['score'], distance)
    plans.sort(key=rank)


def same_placement(a, b):
    return (np.linalg.norm(np.subtract(a['center'], b['center'])) <= 3
            and abs(a['top'] - b['top']) <= 3
            and abs(a['yaw'] - b['yaw']) <= 5)


def placement_pose(row):
    """Object centre in base XY, roof height above the registered floor, yaw in degrees."""
    x, y = row['center']
    return dict(x_mm=float(x), y_mm=float(y), top_mm=float(row['top']), yaw_deg=float(row['yaw']))


def pose_text(pose):
    return (f"XY ({pose['x_mm']:.1f}, {pose['y_mm']:.1f}) mm · "
            f"윗면 {pose['top_mm']:.1f} mm · 방향 {pose['yaw_deg']:.1f}°")


def measure_box_roof(row, plane, previous, capture, on_partial=None):
    """Retry only a partial roof. Each capture is a fresh 15-frame median."""
    partials = []
    attempts = 4
    for attempt in range(1, attempts + 1):
        points = capture()
        try:
            return observe_item(row, points, plane, previous)
        except PartialRoof as error:
            # Do not merge a moving object or extrapolate an unobserved surface.
            if not all(same_placement(error.estimate, old.estimate) for old in partials):
                partials.clear()
            partials.append(error)
            if on_partial:
                on_partial(error.estimate, str(error))
            reason = str(error)
        if len(partials) > 1:
            try:
                merged = np.vstack([part.samples for part in partials])
                found = observe_item(row, merged, plane, previous)
                require(all(same_placement(found, part.estimate) for part in partials),
                        '적재함 윗면 통합 실측 불일치')
                print(f"적재함 #{row['id']} | 윗면 {len(partials)}회 통합 확인", flush=True)
                return found
            except PartialRoof as error:
                reason = f'통합 {len(partials)}회 | {error}'
                if (attempt == attempts and row.get('zone') == BOX
                        and all(same_placement(error.estimate, part.estimate) for part in partials)):
                    print(f"적재함 #{row['id']} | {reason} | 위치·높이 일치, 추가 적재 전 윗면 재확인",
                          flush=True)
                    return dict(error.estimate, roof_recheck=True)
        if attempt < attempts:
            print(f"적재함 #{row['id']} | {reason} | 새 깊이 영상 재측정 {attempt}/{attempts-1}",
                  flush=True)
    raise ValueError(f'{reason} | {attempts}회 측정 후 중단')


def recheck_roofs(existing, points, plane):
    """Re-evaluate provisional roofs once per fresh destination survey."""
    unavailable = set()
    for row in existing:
        if not row.get('roof_recheck'):
            continue
        others = [other for other in existing if other['id'] != row['id']]
        try:
            found = observe_item(row, points, plane, others)
            require(same_placement(found, row), '윗면 위치·높이·방향 변경')
        except ValueError as error:
            unavailable.add(row['id'])
            print(f"적재함 #{row['id']} | 윗면 재확인 실패 | {error} | 다른 위치 탐색", flush=True)
    return unavailable


def measured_support(existing, candidate, region, points, levels):
    """Limit each planned patch to the observed roof before testing all layers."""
    rows = [*existing,candidate]
    measured,heights = {},[]
    count = 0
    for j,part in contacts(rows,len(existing),region).items():
        keep = mask(points,part) & (abs(levels-existing[j]['top'])<5)
        count += keep.sum()
        if keep.sum()<12:
            return False
        hull = cv2.convexHull(np.float32(points[keep,:2])).reshape(-1,2)
        if cv2.contourArea(hull)<=0:
            return False
        measured[j] = hull
        heights.append(np.median(levels[keep]))
    if count<40 or not heights or np.ptp(heights)>LEVEL_TOL or abs(max(heights)-candidate['z'])>LEVEL_TOL:
        return False
    try:
        checked_stack(rows,region,measured)
    except ValueError:
        return False
    return True


def verify_grip(row, sorter, send, held):
    from pick_one import check_held
    from scanning import stationary_pose
    motion = sorter.motion
    measured, _ = stationary_pose(motion, guard=lambda: check_held(send, held))
    confirm_carry(row, held, measured, np.array(row['transfer_start']))
    check_held(send, held)
    require(not motion.stop.is_set(), '중단 요청')


def rigid(item, candidate, source, dest, payload):
    """Preserve the grasped pose, rotating only around base Z."""
    from bottom_label import support
    move = np.eye(4)
    yaw = candidate['yaw']-item['yaw']
    R = rotation(yaw)
    move[:2,:2] = R.T
    move[:2,3] = (np.array(candidate['center'])-item['center']@R)/1000
    feet = support(payload,source)
    transformed = feet@move[:3,:3].T+move[:3,3]*1000
    move[2,3] = (candidate['z']+RELEASE_GAP_MM-height(transformed,dest).min())/1000
    return move


def annotated(row, config):
    p = outline(row)
    plane = np.asarray(config['plane'])
    return dict(row,polygon=np.column_stack((p,p@plane[:2]+plane[2]*1000+row['top'])).tolist())


def buffer_label(row, frames, camera, plane):
    """Use only distinct, synchronized wrist views of the registered buffer slot."""
    from scan_labels import detector, wrist_hits, winning_label
    from collections import Counter
    if not frames or row['code']=='conflict':
        return row['code']
    model = detector()
    votes = []
    for color,depth in frames[::2]:
        frame_codes = set()
        for hit in wrist_hits(model,color):
            pixels = cv2.fillConvexPoly(np.zeros(depth.shape,np.uint8),
                                       np.rint(hit.quad).astype(np.int32),1).astype(bool)
            valid = pixels & (depth>0)
            xyz = (camera.origin+camera.rays[valid]*depth[valid,None])*1000
            h = height(xyz,plane)
            matched = mask(xyz,outline(row),2) & (h>10) & (h<=row['top']+6)
            if matched.sum()>=max(12,.8*pixels.sum()):
                frame_codes.add(hit.label_id)
        votes.extend(frame_codes)
    return winning_label(Counter(votes), minimum=2)


class Project:
    def __init__(self, folder, target, emit, path=None):
        self.folder = Path(folder)
        self.emit = emit
        self.path = path or ROOT/'result/packing.json'
        self.data = json.loads(self.path.read_text()) if self.path.exists() else dict(
            count=0, target=target, rows=[], scans=[])
        self.rows = self.data['rows']
        require(self.data['target']==target and not self.data.get('inflight') and not self.data.get('active_scan')
                and self.folder.name not in self.data['scans'], '이전 이송 상태 또는 스캔 중복 확인 필요')
        self.specs = {r['id']:r['spec'] for r in json.loads((self.folder/'reconstruction.json').read_text())['objects']}
        require(len(self.specs)==min(3,target-self.data['count']), '공급 수량 변경 | 다시 스캔하세요.')
        for number, spec in self.specs.items():
            require(has_geometry(spec), f'물체 {number} 실측 형상 정보 부족 | 다시 스캔하세요.')
        self.configs = {zone:json.loads((ROOT/'config'/f'{key}_workspace.json').read_text())
                        for zone,key in ((BOX,'loading_box'),(BUFFER,'buffer'))}
        require(self.data.get('areas',self.configs)==self.configs,'영역 설정 변경 | 기존 작업과 대조 필요')
        self.data['areas'] = self.configs

    def save(self):
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.data,ensure_ascii=False,indent=2))
        tmp.replace(self.path)
        self.emit(self.data)

    def order(self, order, codes):
        base = max((r['id'] for r in self.rows), default=0)
        self.items = {i:dict(self.specs[i],code=codes[i],id=base+i,source_id=i)
                      for i in order}
        ready = [p for p in self.items.values() if priority(p) in (1,2)]
        plans,_ = batch(ready,boundary(self.configs[BOX]),self.in_zone(BOX))
        self.preferred = {p['id']:p for p in plans}
        sequence = [p['source_id'] for p in plans]
        return sorted(order,key=lambda i:(priority(self.items[i]),sequence.index(i) if i in sequence else 4))

    def in_zone(self,zone):
        return [p for p in self.rows if p['zone']==zone]

    def solids(self, exclude=None):
        return tuple(Solid(r, self.configs[r['zone']]['plane']) for r in self.rows
                     if r['id'] != exclude)

    def candidates(self, item, zone, scene, plane, payload, reject):
        region = boundary(scene.config)
        plans = choices(item,region,self.in_zone(zone),buffer=zone==BUFFER,fixed=True, reject=reject)
        if zone == BOX:
            rank_loading(plans, region, self.preferred.get(item['id']), self.in_zone(BOX), scene.config)
        points = scene.obstacles
        levels = height(points,scene.plane)
        # recover_floor projects unobserved rays onto the floor. These are
        # unavailable support cells, not physical walls outside the footprint.
        shadows = abs(levels) < 1e-6
        measured = points[~shadows]
        unknown = points[shadows]
        if zone == BOX:
            unknown = unresolved_floor(unknown, self.in_zone(BOX), scene.config)
            count = int(shadows.sum()) - len(unknown)
            if count:
                print(f'적재함 바닥 | 실측 적재물에 가린 {count}점 기록 반영, 미확인 {len(unknown)}점 유지', flush=True)

        def overhead(goal, poly, gap, reason):
            hits = (levels > goal['z'] + 6) & mask(points, poly, gap)
            if not hits.any():
                return False
            reject(dict(goal, interference=points[hits]), reason)
            return True

        def blocked(poly, gap):
            if zone == BUFFER:
                return '바닥 점유 또는 깊이 누락' if mask(points, poly, gap).any() else None
            if mask(measured, poly, gap).any():
                return '바닥 주변 실측 장애물'
            if mask(unknown, poly).any():
                return '접지 영역 내 깊이 누락 또는 가림'
            return None

        existing = self.in_zone(zone)
        unavailable = recheck_roofs(existing, points, scene.plane) if zone == BOX else set()
        tried = []
        for p in diverse(plans) if zone == BOX else plans:
            xy = np.asarray(p['center'])
            poly = outline(p)
            separation = 15 if zone == BUFFER else (5 if p['z'] else 1.9)
            if any(np.linalg.norm(xy-old)<separation and yaw==p['yaw'] for old,yaw in tried):
                reject(p, '근접 후보 중복')
                continue
            if not p['z']:
                reason = blocked(poly, 12 if zone == BUFFER else 0)
                if reason:
                    reject(p, reason)
                    continue
            else:
                if overhead(p, poly, 8, '적재 높이 위 간섭'):
                    continue
                if unavailable and any(existing[j]['id'] in unavailable
                                       for j in contacts([*existing,p],len(existing),region)):
                    reject(p, '윗면 재확인 미통과')
                    continue
                if not measured_support(existing,p,region,points,levels):
                    reject(p, '실측 지지면 부족')
                    continue
            offered = False
            period = 60 if item['shape'].startswith('HEX') and not item['pose'] else 180
            angles = p['yaw']+np.arange(0,360,period)
            ideal = item['yaw']+np.degrees(np.arctan2(*xy[::-1])-np.arctan2(*item['center'][::-1]))
            if item['shape'].startswith('C'):
                angles = ideal + np.array([0, 180, 90, -90, 45, -45, 135, -135])
            else:
                angles = sorted(angles,key=lambda a:abs((a-ideal+180)%360-180))
            for angle in angles:
                goal = dict(p,zone=zone,yaw=float(angle))
                move = rigid(item,goal,plane,scene.plane,payload)
                xyz = payload@move[:3,:3].T + move[:3,3]*1000
                if zone==BUFFER and not mask(xyz,region,-3).all():
                    reject(goal, '버퍼 경계 이탈')
                    continue
                hull = cv2.convexHull(np.float32(xyz[:,:2])).reshape(-1,2)
                if not p['z'] and (reason := blocked(hull,10)):
                    reject(goal, '이송 물체 외곽 | '+reason)
                    continue
                if p['z'] and overhead(goal, hull, 10, '이송 물체 외곽 간섭'):
                    continue
                if not offered:
                    tried.append((xy,p['yaw']))
                    offered = True
                yield move,goal

    def plan(self, item, planner, zone, scene, plane, payload, others, sorter, display, legs, extra, *, bypass=False, search=None):
        from sort_transfer import build_route, BufferSurveyNeeded, verify_pick_solids
        from bottom_label import transfer_prefix, verify
        from tilt_execute import recheck
        if search is None:
            search = RouteSearch(sorter.motion.stop)
        item, payload, alignment, estimate = carried(item,legs[1][1],payload)
        start_pose = transfer_prefix(extra)[-1][1] if extra else legs[2][1]
        if estimate['turn']:
            nearby = np.vstack((others,scene.obstacles))
            recheck(legs,plane,payload,nearby)
            if extra:
                verify(extra,legs[1][1],plane,payload,nearby)
        solids = self.solids(exclude=item['id'])
        verify_pick_solids(legs, extra, solids, payload, plane, np.vstack((others,scene.obstacles)))
        log = self.folder / 'placement_candidates.jsonl'
        print(f"물체 {item['id']} | {zone} 배치 후보 기록 {log}", flush=True)
        with log.open('a', encoding='utf-8') as stream:
            def record(candidate, reason, selected=False):
                event = dict(id=int(item['id']), code=item['code'], zone=zone, bypass=bypass,
                             center_mm=list(map(float, candidate['center'])),
                             z_mm=float(candidate['z']), yaw_deg=float(candidate['yaw']),
                             selected=selected, reason=reason)
                if 'interference' in candidate:
                    hits = candidate['interference']
                    event.update(hit_count=len(hits), hit_xyz_mm=hits.tolist())
                stream.write(json.dumps(event, ensure_ascii=False) + '\n')

            error = '빈 공간 또는 지지면 부족'
            attempts = 0
            partial_sites = []
            extra_sites = []
            for move,goal in self.candidates(item,zone,scene,plane,payload,record):
                require(not sorter.motion.stop.is_set(),'중단 요청')
                site = np.array([*goal['center'], goal['z']], dtype=float)
                if attempts >= 32:
                    if not partial_sites or attempts >= 48:
                        record(goal, f"경로 탐색 {attempts}회 한도")
                        break
                    # Avoid spending the entire extension rotating at one unreachable roof.
                    if any(np.linalg.norm(site-old) < 10 for old in partial_sites):
                        record(goal, "직선 경로 실패 위치 인접 후보 제외")
                        continue
                    if sum(np.linalg.norm(site-old) < 10 for old in extra_sites) >= 2:
                        record(goal, "대체 위치 회전 2회 한도")
                        continue
                try:
                    region = None
                    if bypass:
                        region = np.vstack([boundary(self.configs[BUFFER]),
                                            *(outline(r) for r in self.in_zone(BUFFER))])
                    check_camera_path(move @ legs[0][1], move @ legs[1][1], solids)
                    wrist = zone == BOX and needs_wrist(goal,self.in_zone(BOX),scene.config)
                    area = replace(scene, solids=solids, released=Solid(goal,scene.plane),
                                   roof=goal if wrist else None)
                    if attempts >= 32:
                        if not extra_sites:
                            print('적재함 직선 경로 실패 | 다른 위치 추가 탐색', flush=True)
                        extra_sites.append(site)
                    attempts += 1
                    route = build_route(planner,zone,area,plane,payload,others,sorter.start,sorter.front,
                                        display,legs,extra,move,bypass=bypass,buffer_region=region,
                                        next_pick=sorter.next_pick, search=search)
                    if bypass:
                        print('버퍼 우회 경로 확인 | 손목 촬영 생략',flush=True)
                    row = annotated(dict(goal,wrist_check=wrist),scene.config)
                    if wrist:
                        print('적재함 시야 제한 | 배치 후 손목 윗면 촬영 경로 포함',flush=True)
                    row.update(matrix=(move@alignment).tolist(),alignment=estimate,
                               transfer_start=start_pose.tolist(),grasp=route.legs[route.release][1].tolist(),
                               above=route.legs[route.release+1][1].tolist(),angle=legs[2][2],
                               scan=item.get('scan',self.folder.name))
                    record(goal, "경로 선택", selected=True)
                    return route,row
                except BufferSurveyNeeded as exc:
                    record(goal, str(exc))
                    raise
                except ValueError as exc:
                    record(goal, str(exc))
                    if sorter.motion.stop.is_set() or str(exc) in ("중단 요청","Stopped by operator"):
                        raise
                    if zone == BOX and attempts <= 32 and isinstance(exc, PartialPathError):
                        partial_sites.append(site)
                    error = str(exc)
            if bypass:
                raise BufferSurveyNeeded(error)
            if zone == BOX and item['code'].startswith('N') and not attempts:
                raise DeferNormal(f'일반 물체 지지면 또는 배치 공간 부족 | {error}')
            raise ValueError(f'{zone} 배치 불가 | {error}')

    def preview(self,row):
        self.emit(dict(self.data,next=[dict(row,pending=True)]))

    def begin(self, number):
        self.data['active_scan'] = self.folder.name
        self.data['inflight'] = dict(scan=self.folder.name,number=number)
        self.save()

    def record_target(self, row):
        """Persist only the dispatched route, never a speculative label branch."""
        target = placement_pose(row)
        record = dict(id=row['id'], zone=row['zone'], code=row['code'], target=target,
                      measurements=[])
        preferred = getattr(self, 'preferred', {}).get(row['id'])
        if preferred and row['zone'] == BOX:
            record['preferred'] = placement_pose(preferred)
            print(f"적재함 #{row['id']} 최초 후보 | {pose_text(record['preferred'])}", flush=True)
        self.data['inflight']['placement'] = record
        self.save()
        print(f"{row['zone']} #{row['id']} 최종 목표 | {pose_text(target)}", flush=True)

    def deliver_checked(self, route, row, sorter, send, held):
        from sort_transfer import deliver, wrist_roof
        if not row.get('wrist_check'):
            return deliver(route, sorter.motion, send, held, spec=row)

        def inspect(goal):
            row['_verified'] = self.measure(row,sorter,self.data['inflight']['placement'],
                                           lambda: wrist_roof(sorter.wrist,sorter.motion,goal))
        deliver(route, sorter.motion, send, held, inspect=inspect, spec=row)

    def measure(self, row, sorter, record, capture):
        def log_measurement(found, reason=None):
            pose = placement_pose(found)
            delta = {key: value-record['target'][key] for key,value in pose.items()}
            record['measurements'].append(dict(pose=pose, delta=delta, partial_reason=reason))
            self.save()
            status = '면적 부족 추정' if reason else '실측'
            print(f"적재함 #{row['id']} {status} | {pose_text(pose)} | 목표 대비 "
                  f"ΔX {delta['x_mm']:+.1f} · ΔY {delta['y_mm']:+.1f} · "
                  f"Δ높이 {delta['top_mm']:+.1f} mm · Δ방향 {delta['yaw_deg']:+.1f}°", flush=True)
        config = sorter.box_config
        plane = np.asarray(config['plane'])
        previous = self.in_zone(BOX)
        def measure():
            found = measure_box_roof(
                row, plane, previous, capture,
                on_partial=log_measurement)
            log_measurement(found)
            margin = validate_placement(found,previous,config,post_release=True)
            return dict(found, support_margin_mm=margin)
        actual = None
        low_margin = False
        for attempt in range(1,5):
            try:
                latest = measure()
            except UnsupportedCenter as exc:
                # An invalid observation breaks the consecutive pair.
                actual = None
                low_margin = True
                if attempt == 4:
                    raise
                print(f"적재함 {exc} | 정지 상태 재측정 {attempt+1}/4",flush=True)
                continue
            margin = latest['support_margin_mm']
            low_margin |= margin < MIN_MARGIN
            if low_margin:
                print(f"적재함 #{row['id']} 기둥 보수적 여유 {margin:.2f} mm | "
                      f"추정 중심 지지면 내부 | 측정 {attempt}/4",flush=True)
            if attempt == 1 and not (low_margin or latest['shift_mm']>5 or abs(latest['turn_deg'])>5):
                actual = latest
                break
            if actual is not None and same_placement(actual,latest):
                actual = latest
                print(f"적재함 #{row['id']} 실측 위치 반영 | {pose_text(placement_pose(actual))}",
                      flush=True)
                break
            diff = '연속 유효 측정 부족'
            if actual is not None:
                delta_xy = np.linalg.norm(np.subtract(latest['center'], actual['center']))
                diff = (f"중심 {delta_xy:.1f} mm · 높이 {abs(latest['top']-actual['top']):.1f} mm"
                        f" · 방향 {abs(latest['yaw']-actual['yaw']):.1f}°")
            if attempt == 4:
                raise ValueError(f'적재함 연속 실측 불일치 | 4회 측정 | {diff}')
            print(f"적재함 #{row['id']} | {diff} | 재측정 {attempt+1}/4",flush=True)
            actual = latest
        if low_margin:
            actual['stack_locked'] = True
            print(f"적재함 #{row['id']} 연속 실측 확인 | 지지 여유 기준 미달 관측 · "
                  "해당 기둥 추가 적재 금지 | 다른 위치 탐색", flush=True)
        record['actual'] = placement_pose(actual)
        return annotated(actual,config)

    def commit(self, row, sorter, replacing=None):
        from sort_transfer import observe
        record = self.data['inflight'].get('placement')
        if row['zone']==BOX:
            if record is None:
                self.record_target(row)
                record = self.data['inflight']['placement']

            if row.get('wrist_check'):
                require('_verified' in row, '손목 윗면 확인 누락')
                row = row.pop('_verified')
            else:
                row = self.measure(row,sorter,record,lambda: observe(
                    sorter.box,sorter.box_config,sorter.motion,stacked=True))
        if record is not None:
            row = dict(row, placement=record)
        if replacing is not None:
            self.rows.remove(replacing)
        else:
            self.data['count'] += 1
        self.rows.append(row)
        self.data.pop('inflight')
        self.save()

    def finish(self):
        self.data.pop('active_scan', None)
        self.data['scans'].append(self.folder.name)
        self.save()


    def prepare(self, sorter, number, planner, send, plane, payload, others, display, legs, extra, width):
        from sort_transfer import Area, survey, approve, BufferSurveyNeeded
        item = self.items[number]
        require(bool(extra)==(item['code']=='unknown'), '검사 경로와 라벨 불일치')
        branches = (remaining_branches(self.data.get('target'), self.rows, self.items.values())
                    if extra else ['?' if item['code']=='conflict' else item['code'][0]])
        require(bool(branches), '남은 공급 라벨 없음 | 적재 기록 확인 필요')
        if extra:
            print(f"바닥 검사 전 계획 분기 | {', '.join(branches)}", flush=True)
        from tilt_execute import recheck

        # START begins with an empty buffer. Box deliveries do not change it,
        # including when the next supply batch creates a new sorter.
        if (sorter.buffer is None and not self.data.get('inflight')
                and self.data['count'] == len(self.rows)
                and all(row.get('zone') == BOX for row in self.rows)):
            print('버퍼 보관 기록 0개 | 손목 촬영 생략', flush=True)
            sorter.buffer = Area(self.configs[BUFFER], np.empty((0, 3)))
        inspected = False
        wrist = None

        def read_box():
            nonlocal inspected, wrist
            from sort_transfer import survey_floor
            box = self.box_scene(sorter)
            if wrist is not None:
                return merge_floor(box, wrist)
            if (inspected or branches in (['F'], ['?']) or not len(box.obstacles)
                    or not np.any(abs(height(box.obstacles, box.plane)) < 1e-6)):
                return box
            cargo, envelope, _, _ = carried(item, legs[1][1], payload)
            missing = []

            def rejected(candidate, reason):
                if not missing and '접지 영역 내 깊이 누락' in reason:
                    missing.append(candidate)

            for kind in branches:
                if kind == 'F':
                    continue
                missing.clear()
                options = self.candidates(dict(cargo, code=kind), BOX, box, plane, envelope, rejected)
                if next(options, None) is None and missing:
                    inspected = True
                    wrist = survey_floor(sorter, planner, send, box, missing[0]['center'], self.solids())
                    if wrist is not None:
                        return merge_floor(box, wrist)
                    break
            return box

        routes = {}
        if sorter.buffer is None and not extra and branches[0] in ('H','N'):
            # Verify the bypass before pickup.
            box = read_box()
            recheck(legs,plane,payload,np.vstack((others,box.obstacles)))
            try:
                routes[branches[0]] = self.plan(item,planner,BOX,box,plane,payload,
                                               others,sorter,display,legs,extra,bypass=True)
            except BufferSurveyNeeded as exc:
                if sorter.motion.stop.is_set():
                    raise
                print(f'버퍼 우회 불가 | {exc} | 촬영 후 기존 경로 검토',flush=True)

        if not routes:
            if sorter.buffer is None:
                reason = '바닥 라벨 검사 후 분기' if extra else ('취급주의 배치' if branches[0]=='F' else '이송 경로 확인')
                print(f'버퍼 촬영 | {reason}',flush=True)
                sorter.buffer = survey(sorter.motion,sorter.pub,sorter.confirm,send,sorter.fixed,
                                       sorter.config,sorter.wrist,sorter.start,sorter.front,
                                       connection=(sorter,legs,display),solids=self.solids())
            box = read_box()
            self.verify_scene(BUFFER,sorter.buffer)
            zones = {BOX:box,BUFFER:sorter.buffer}
            scene_points = np.vstack((others, box.obstacles, sorter.buffer.obstacles))
            recheck(legs, plane, payload, scene_points)
            if extra:
                from bottom_label import verify
                verify(extra, legs[1][1], plane, payload, scene_points)
            search = RouteSearch(sorter.motion.stop)
            for kind in branches:
                if kind in ('F','?'):
                    targets = [BUFFER]
                elif kind=='N':
                    targets = [BOX]
                else:
                    targets = [BOX,BUFFER]
                for zone in targets:
                    scene = zones[zone]
                    surrounding = np.vstack([others,zones[BOX if zone==BUFFER else BUFFER].obstacles])
                    try:
                        if zone==BUFFER and BUFFER in routes:
                            plan = routes[BUFFER]
                        else:
                            with search.measure(kind, zone):
                                plan = self.plan(item if kind=='?' else dict(item,code=kind),planner,zone,scene,plane,payload,
                                                 surrounding,sorter,display,legs,extra,search=search)
                        routes[kind] = plan
                        if zone==BUFFER:
                            routes[BUFFER] = plan
                        break
                    except ValueError as exc:
                        if sorter.motion.stop.is_set() or zone==targets[-1]:
                            raise
                        print(f'적재함 보류 | {exc} | 버퍼 검토',flush=True)
            if extra:
                # Conflicting reads still need a destination after all F items are accounted for.
                if BUFFER not in routes:
                    surrounding = np.vstack([others, zones[BOX].obstacles])
                    with search.measure('미확인', BUFFER):
                        routes[BUFFER] = self.plan(dict(item, code='unknown'), planner, BUFFER,
                                                   zones[BUFFER], plane, payload, surrounding,
                                                   sorter, display, legs, extra, search=search)
                routes['?'] = routes[BUFFER]
        for route,row in {id(r):r for r in routes.values()}.values():
            self.preview(row if extra else dict(row,code=item['code']))
            sorter.publish_route(route.display)
            approve(sorter.confirm,f"물체 {number} → {row['zone']} 경로 계획 완료")
        self.begin(number)

        def dispatch(result,held):
            code = item['code'] if result is None else result['code']
            branch = code[0] if code not in ('unknown','conflict') else '?'
            require(branch in routes, f'바닥 검사 결과 {code} | 사전 계획에 없는 라벨, 공급 수량 확인 필요')
            route,row = routes[branch]
            row = dict(row,code=code,width=width)
            self.record_target(row)
            self.preview(row)
            verify_grip(row,sorter,send,held)
            self.deliver_checked(route,row,sorter,send,held)
            if row['zone'] == BUFFER:
                sorter.buffer = None
            self.commit(row,sorter)
            sorter.entry = route.arrival
            return True
        return dispatch

    def box_scene(self, sorter):
        from sort_transfer import Area, observe
        from scipy.spatial import cKDTree

        def read():
            box = Area(sorter.box_config,observe(sorter.box,sorter.box_config,sorter.motion,stacked=True))
            self.verify_scene(BOX,box)
            return box

        original = read()
        rows = self.in_zone(BOX)
        if not rows:
            return original
        pts = original.obstacles
        levels = height(pts,original.plane)
        # Compare each sample to the highest nearby recorded roof only.
        tops = np.full(len(pts), -np.inf)
        owners = np.zeros(len(pts), dtype=int)
        for row in rows:
            near = mask(pts, outline(row), 12) & (row['top'] > tops)
            tops[near] = row['top']
            owners[near] = row['id']
        indices = np.flatnonzero(np.isfinite(tops) & (levels > tops + 6))
        if not len(indices):
            return original
        suspects = pts[indices]
        print(f'적재함 윗면 간섭 의심 {len(indices)}점 | 새 깊이 15장씩 두 번 확인', flush=True)
        clear = np.ones(len(indices), dtype=bool)
        readings = []
        observations = []
        for _ in range(2):
            fresh = read().obstacles
            observations.append(fresh)
            fresh_levels = height(fresh, original.plane)
            tree = cKDTree(fresh[:, :2])
            neighbors = tree.query_ball_point(suspects[:, :2], 5)
            counts = []
            for i, local in enumerate(neighbors):
                delta = fresh_levels[local] - tops[indices[i]]
                high = np.count_nonzero(delta > 6)
                roof = np.count_nonzero(abs(delta) < 5)
                counts.append([high, roof])
                clear[i] &= high == 0 and roof >= 3
            readings.append(counts)

        # A missing return alone never clears a point. Keep new obstacles from either pass.
        keep = np.ones(len(pts), dtype=bool)
        keep[indices[clear]] = False
        retained = pts[keep]
        for fresh in observations:
            novel = cKDTree(retained).query(fresh)[0] > 1.
            retained = np.vstack((retained, fresh[novel]))
        if getattr(self, 'folder', None) is not None:
            event = dict(count=len(indices), xyz_mm=suspects.tolist(),
                         support_ids=owners[indices].tolist(), top_mm=tops[indices].tolist(),
                         high_roof_counts=readings, cleared=clear.tolist())
            with (self.folder / 'placement_interference.jsonl').open('a', encoding='utf-8') as stream:
                print(json.dumps(event, ensure_ascii=False), file=stream)
        print(f'적재함 윗면 재측정 | 제외 {clear.sum()}점, 유지 {(~clear).sum()}점', flush=True)
        return replace(original, obstacles=retained)

    def verify_scene(self,zone,scene):
        """Verify recorded items without discarding obstacles used for routing."""
        region = boundary(scene.config)
        pts = scene.obstacles
        levels = height(pts,scene.plane)
        inside = mask(pts,region,-4) & (levels>14)
        pts, levels = pts[inside], levels[inside]
        rows = self.in_zone(zone)
        hidden = set()
        for i in sorted(range(len(rows)),key=lambda j:rows[j]['z'],reverse=True):
            item = rows[i]
            above = levels>item['z']+10
            visible = mask(pts,outline(item),10) & above & (levels<=item['top']+10)
            if np.count_nonzero(visible)<25:
                if (zone == BOX and item.get('wrist_check') and item.get('placement',{}).get('actual')
                        and needs_wrist(item,rows,scene.config)):
                    # Retain the measured solid as an obstacle. Stacking still needs fresh support.
                    print(f"{zone} #{item['id']} | 고정 시야 제한, 손목 실측 기록 유지",flush=True)
                    continue
                require(i in hidden, f"{zone} #{item['id']} 실측 누락")
                print(f"{zone} #{item['id']} | 상단 물체에 가려짐, 기존 배치 기록 유지",flush=True)
            if item['z']:
                # Require depth evidence above a recorded contact patch.
                for lower,part in contacts(rows,i,region).items():
                    if np.count_nonzero(mask(pts[above],part))>=25:
                        hidden.add(lower)

    def unload(self, sorter, planner, send, other_points, early=False):
        from sort_transfer import Area, survey, approve
        from tilt_rviz import path, check_closure
        from tilt_execute import execute_cycle, recheck
        import open3d as o3d
        source = None
        for original in sorted(self.in_zone(BUFFER),key=priority):
            if early and not original['code'].startswith('F'):
                continue
            needs_label = not priority(original)
            if source is None:
                frames = []
                source = survey(sorter.motion,sorter.pub,sorter.confirm,send,sorter.fixed,
                                sorter.config,sorter.wrist,sorter.start,sorter.front,frames=frames,solids=self.solids())
                self.verify_scene(BUFFER,source)
                sorter.buffer = None
            if needs_label:
                original['code'] = buffer_label(original,frames,sorter.wrist,source.plane)
                self.save()
                print(f"버퍼 #{original['id']} 라벨 재확인 | {original['code']}",flush=True)
                if not priority(original):
                    continue
            box = self.box_scene(sorter)
            actual = observe_item(original,source.obstacles,source.plane)
            offset = np.subtract(actual['center'],original['center'])
            require(np.linalg.norm(offset)<3 and abs(actual['turn_deg'])<=5 and abs(actual['top']-original['top'])<4,'버퍼 물체 이동 | 재검사 필요')
            grasp = np.array(original['grasp'])
            above = np.array(original['above'])
            # The stored release pose is above the supporting plane.
            shift = np.r_[offset, offset @ source.plane[:2] - RELEASE_GAP_MM]
            grasp[:3,3] += shift/1000
            above[:3,3] += shift/1000
            saved = ROOT/'result'/original['scan']/'objects'/f"object_{original['source_id']:02}_shape.ply"
            points = np.asarray(o3d.io.read_point_cloud(str(saved)).points)*1000
            require(len(points)>80,'저장 점군 누락')
            matrix = np.array(original['matrix'])
            payload = points@matrix[:3,:3].T+matrix[:3,3]*1000
            payload += shift
            from scipy.spatial import cKDTree
            # The observed surface extends past the ideal catalogue boundary.
            # Classify only points matching the stored, transformed scan.
            dist = cKDTree(payload).query(source.obstacles)[0]
            elevated = height(source.obstacles,source.plane)>10
            seen = mask(source.obstacles,outline(actual),5) & elevated
            require(seen.sum()>=30 and np.percentile(dist[seen],95)<6,'버퍼 재파지 표면 불일치')
            target = (elevated & (dist<6)) | (~elevated & mask(source.obstacles,outline(actual),2))
            others = np.vstack((other_points,source.obstacles[~target]))
            scene = np.vstack((others,box.obstacles))
            try:
                check_closure(grasp,source.plane,scene)
                display,legs = path(planner,sorter.start,sorter.front,above,grasp,
                                    original['angle'],source.plane,scene,payload)
                route,row = self.plan(actual,planner,BOX,box,source.plane,payload,others,sorter,display,legs,[])
            except ValueError as exc:
                if sorter.motion.stop.is_set():
                    raise
                print(f"버퍼 #{original['id']} 적재 보류 | {exc}",flush=True)
                continue
            def validate():
                recheck(legs,source.plane,payload,scene)
                return lambda pose:check_closure(pose,source.plane,scene)
            validate()
            self.preview(row)
            sorter.pub.publish(route.display)
            approve(sorter.confirm,f"버퍼 #{row['id']} 적재 경로 확인")
            self.begin(original['id'])
            self.record_target(row)
            def dispatch(held):
                verify_grip(row,sorter,send,held)
                self.deliver_checked(route,row,sorter,send,held)
                return True
            execute_cycle(sorter.motion,send,legs,original['width'],sorter.start,sorter.front,
                          validate,mode='버퍼 재파지',confirmed=True,dispatch=dispatch,spec=original)
            self.commit(row,sorter,replacing=original)
            source = None
            if early:
                return True
        return False

