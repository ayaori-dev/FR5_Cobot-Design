"""FR5 multi-view capture. P previews, A executes only after a successful preview."""
import argparse
from collections import deque
import json
from pathlib import Path
import sys
import tempfile
import time
from threading import Event, Thread
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import open3d as o3d
import rclpy
from rviz_preview import RvizPreview
from geometry_msgs.msg import PoseStamped
from moveit_msgs.msg import DisplayTrajectory
from moveit_msgs.srv import GetPositionIK, GetPositionFK
from scipy.spatial.transform import Rotation

from camera import Camera, WorktableScanCamera, ROOT, DEPTH_FRAMES, median_depth
import workspace

sys.path.insert(0, str(ROOT / "calibration/eye_in_hand"))
from handeye_motion import JOINTS, JointStatePending, Replay, plan_request
from wrist_handeye import FlangeFeedback

HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "config/scan_poses.json"
WRIST_CAL = ROOT / "calibration/eye_in_hand/result/result.json"


def feedback_gap(error):
    return str(error) in (
        "No FR5 feedback near image: FR5 feedback queries exceeded the sampling window",
        "Incomplete FR5 feedback around image",
        "No FR5 feedback near image: No matching timestamp",
    )


class FeedbackTimeout(ValueError):
    """No continuous, recent stationary interval within the read deadline."""


class ImageFeedbackTimeout(ValueError):
    """No usable stationary feedback at the timestamps of fresh camera frames."""


class CameraTimeout(ValueError):
    """No synchronized frame or usable depth during the stationary capture."""


FEEDBACK_TIMEOUT = 8.


def stationary_pose(motion, *, guard=None, timeout=FEEDBACK_TIMEOUT, settling=False):
    # Each attempt needs a new time window, never retimestamp a camera frame.
    return retry_read(motion, lambda: motion.feedback.at_rest(
        motion.node.get_clock().now().nanoseconds), timeout, guard=guard, settling=settling)


def retry_read(motion, read, timeout, *, guard=None, settling=False):
    deadline = time.monotonic() + timeout
    last = None

    def remaining():
        if motion.stop.is_set():
            raise ValueError("중단 요청")
        left = deadline - time.monotonic()
        if left <= 0:
            reason = f" | {last}" if last else ""
            raise FeedbackTimeout(f"FR5 정지 피드백 복구 시간 초과 | {timeout:g}초 초과{reason}")
        return left

    while True:
        remaining()
        if guard is not None:
            guard()
            remaining()
        try:
            value = read()
        except ValueError as exc:
            waiting = isinstance(exc, JointStatePending)
            moving = settling and str(exc) == "Flange moving: wait until stationary"
            if not moving and not waiting and not feedback_gap(exc):
                raise
            if last is None:
                print(f"FR5 정지 자세 재확인 중 | 최대 {timeout:g}초 | {exc}", flush=True)
            last = str(exc)
            motion.stop.wait(min(.1, remaining()))
            continue
        remaining()
        if last is not None:
            if guard is not None:
                guard()
                remaining()
            print("FR5 정지 피드백 재수신 완료", flush=True)
        return value


class ReturnUnverified(ValueError):
    def __init__(self, folder, error):
        self.folder = folder
        super().__init__(f"촬영 완료 · 정면 복귀 미확인 | {error}")


class ScanReplay(Replay):
    feedback_guard = None

    def measured(self, *, timeout=FEEDBACK_TIMEOUT):
        return retry_read(self, super().measured, timeout, guard=self.feedback_guard)


def execute_once(motion, trajectory, guard=None):
    # Replay checks measured() before sending the goal. Never retry the goal itself.
    previous = motion.feedback_guard
    motion.feedback_guard = guard
    try:
        motion.execute_checked(trajectory)
    finally:
        motion.feedback_guard = previous


def wrist_transform():
    data = json.loads(WRIST_CAL.read_text())
    if (data["parent"], data["child"], data["units"]) != ("fairino_flange", "wrist_color_optical_frame", "m"):
        raise ValueError("손목 보정 파일을 확인하세요.")
    return np.array(data["parent_T_child"])


def record_front(feedback):
    flange, joints = feedback.at_rest(feedback.clock.now().nanoseconds)
    camera = flange @ wrist_transform()
    angle = np.rad2deg(np.arcsin(-camera[2, 2]))
    data = dict(joints_rad=joints.tolist(), base_T_flange=flange.tolist(),
                downward_deg=float(angle))
    REFERENCE.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=REFERENCE.parent, delete=False) as stream:
        json.dump(data, stream, indent=2)
    Path(stream.name).replace(REFERENCE)
    print(f"정면 자세 저장 {angle:.1f}도 | {REFERENCE}")


def viewpoints(front, vertices):
    center = vertices.mean(axis=0)
    center[2] += .05
    # Looking forward from the base, +Y is left. The view axis points back toward the center.
    direction = center[:2] - front[:2, 3]
    if np.linalg.norm(direction) < .08:
        raise ValueError("정면 자세에서 작업대 방향을 결정할 수 없습니다.")
    forward = np.r_[direction / np.linalg.norm(direction), 0.]
    up = np.array([0., 0., 1.])
    poses = {"front": front}
    for name, angle, distance in (("right", 30, .61), ("left", -38, .61), ("top", 0, .48)):
        rotation = Rotation.from_euler("z", angle, degrees=True)
        z = -up if name == "top" else (rotation.apply(forward)-up)/np.sqrt(2)
        # Keep the camera roll close to the front pose to limit wrist rotation.
        x = front[:3, 0] - z * (front[:3, 0] @ z)
        x /= np.linalg.norm(x)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((x, np.cross(z, x), z))
        pose[:3, 3] = center - distance*z
        poses[name] = pose
    return poses


def inverse_kinematics(motion, client, seed, pose):
    req = GetPositionIK.Request()
    ik = req.ik_request
    ik.group_name = "fairino5_v6_group"
    ik.ik_link_name = "wrist3_link"
    ik.robot_state.is_diff = True
    ik.robot_state.joint_state.name = JOINTS
    ik.robot_state.joint_state.position = seed.tolist()
    ik.avoid_collisions = True
    ik.timeout.sec = 1
    ik.pose_stamped = PoseStamped()
    ik.pose_stamped.header.frame_id = "base_link"
    target = ik.pose_stamped.pose
    # The URDF flange is 100 mm along wrist3_link Z.
    target.position.x, target.position.y, target.position.z = pose[:3, 3] - .100*pose[:3, 2]
    q = target.orientation
    q.x, q.y, q.z, q.w = Rotation.from_matrix(pose[:3, :3]).as_quat()
    reply = motion.wait(client.call_async(req), 4.)
    if reply.error_code.val != 1:
        raise ValueError(f"IK 실패 {reply.error_code.val}")
    state = reply.solution.joint_state
    result = np.array([state.position[state.name.index(j)] for j in JOINTS])
    if not np.isfinite(result).all() or np.max(np.abs(result-seed)) > np.deg2rad(95):
        raise ValueError("관절 이동 범위를 벗어났습니다.")
    return result


def check_height(motion, fk, path, minimum_z):
    # Check the flange along the path because the tabletop mesh is visual-only.
    req = GetPositionFK.Request()
    req.header.frame_id = "base_link"
    req.fk_link_names = ["fairino_flange"]
    req.robot_state.is_diff = True
    req.robot_state.joint_state.name = JOINTS
    last = None
    for index, joints in enumerate(path):
        if last is not None and index < len(path)-1 and np.max(abs(last-joints)) < .04:
            continue
        req.robot_state.joint_state.position = joints.tolist()
        result = motion.wait(fk.call_async(req), 2.)
        if result.error_code.val != 1 or not result.pose_stamped:
            raise ValueError("경로 높이 확인 실패")
        height = result.pose_stamped[0].pose.position.z
        if not np.isfinite(height) or height < minimum_z:
            raise ValueError(f"플랜지 높이 부족 {height*1000:.0f} mm")
        last = joints


TRAVEL_SCALING = .12
TRAVEL_ACCELERATION = .20


def scan_request(start, goal, *, slow=False):
    request = plan_request(start, goal, scaling=.05 if slow else TRAVEL_SCALING)
    if not slow:
        request.motion_plan_request.max_acceleration_scaling_factor = TRAVEL_ACCELERATION
    return request


def preview(motion, client, publisher, poses, start, minimum_z, label_scene, *, slow=False):
    if not client.wait_for_service(timeout_sec=3) or not motion.plan.wait_for_service(timeout_sec=3):
        raise ValueError("MoveIt IK 및 계획 서비스가 필요합니다.")
    fk = motion.node.create_client(GetPositionFK, "/compute_fk")
    if not fk.wait_for_service(timeout_sec=2):
        raise ValueError("MoveIt FK 서비스가 필요합니다.")
    display = DisplayTrajectory()
    display.trajectory_start.joint_state.name = JOINTS
    display.trajectory_start.joint_state.position = start.tolist()
    targets = {"front": (start, None)}
    from label_retry import preview_route
    previous = start
    routes = {}
    via = {'top': 'label_right', 'return_front': 'label_left'}
    for name in ('right', 'top', 'left', 'return_front'):
        print(f"{name} 계획 중", flush=True)
        goal = start if name == 'return_front' else inverse_kinematics(
            motion, client, previous, poses[name] @ np.linalg.inv(wrist_transform()))
        if name in via:
            label = via[name]
            target, incoming, outgoing = preview_route(motion, client, label, previous, goal, label_scene, slow=slow)
            for key, q, legs in ((label, target, incoming), (name, goal, outgoing)):
                routes[key] = legs
                targets[key] = (q, None)
                display.trajectory.extend(tr for _, _, tr in legs)
            previous = goal
            continue
        request = scan_request(previous, goal, slow=slow)
        for joint in request.motion_plan_request.goal_constraints[0].joint_constraints:
            joint.tolerance_above = joint.tolerance_below = .0002
        reply = motion.wait(motion.plan.call_async(request), 10.).motion_plan_response
        if reply.error_code.val != 1:
            raise ValueError(f"{name} 경로 계획 실패 {reply.error_code.val}")
        jt = reply.trajectory.joint_trajectory
        order = [jt.joint_names.index(j) for j in JOINTS]
        path = np.array([p.positions for p in jt.points])[:, order]
        if (not np.isfinite(path).all() or (path < np.minimum(previous, goal)-np.deg2rad(1)).any()
                or (path > np.maximum(previous, goal)+np.deg2rad(1)).any()):
            raise ValueError("예상 관절 범위를 벗어난 우회 경로입니다.")
        if not np.allclose(path[-1], goal, atol=.005, rtol=0):
            raise ValueError("촬영 자세와 계획 종점이 다릅니다.")
        check_height(motion, fk, path, minimum_z)
        display.trajectory.append(reply.trajectory)
        targets[name] = (goal, reply.trajectory)
        previous = goal
    motion.node.destroy_client(fk)
    durations = [tr.joint_trajectory.points[-1].time_from_start for tr in display.trajectory]
    travel_seconds = sum(d.sec + d.nanosec*1e-9 for d in durations)
    publisher.publish(display)
    print(f"스캔 관절 속도 {request.motion_plan_request.max_velocity_scaling_factor:.0%} "
          f"가속도 {request.motion_plan_request.max_acceleration_scaling_factor:.0%}"
          f" (라벨 구간 포함) | 전체 이동 시간 {travel_seconds:.1f}초 (촬영·대기 제외)", flush=True)
    return targets, routes


def capture(camera, feedback, after, expected, stop, *, label_view=False):
    deadline = time.monotonic()+6
    misses = 0
    slow_start = feedback.slow_samples if label_view else 0
    reason = "RGB 또는 정렬 깊이 수신 실패"
    while time.monotonic() < deadline:
        if stop.is_set():
            raise ValueError("중단 요청")
        # Keep frames that arrive while at_rest waits for post-image feedback.
        # Inspect them in timestamp order instead of jumping to the newest image.
        pair = camera.read(after_ns=after) if label_view else camera.read(latest=True)
        if pair is None or camera.stamp_ns < after:
            time.sleep(.02)
            continue
        try:
            flange, joints = feedback.at_rest(camera.stamp_ns)
        except ValueError as exc:
            if label_view and not feedback_gap(exc):
                raise
            misses += 1
            reason = str(exc)
            continue
        if not np.allclose(joints, expected, atol=.01, rtol=0):
            raise ValueError("촬영 자세가 계획과 다릅니다.")
        image, depth = pair
        if np.count_nonzero(depth) < depth.size*.1:
            reason = "유효 깊이 부족"
            continue
        return image, depth, flange, joints
    if label_view and feedback_gap(reason):
        slow = feedback.slow_samples - slow_start
        detail = f'동기화 실패 {misses}장, FR5 40ms 초과 {slow}회'
        if slow:
            detail += f', 마지막 지연 {feedback.last_slow_ms:.1f}ms'
        raise ImageFeedbackTimeout(f'{detail} | {reason}')
    if reason in ("RGB 또는 정렬 깊이 수신 실패", "유효 깊이 부족"):
        raise CameraTimeout(reason)
    raise ValueError(reason)


def save_view(folder, name, camera, sample, transform, *, colors=None):
    image, depth, flange, joints = sample
    valid = depth > 0
    xyz = camera.optical_rays[valid]*depth[valid, None]
    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz @ transform[:3, :3].T + transform[:3, 3])
    cloud.colors = o3d.utility.Vector3dVector(image[valid][:, ::-1]/255.)
    if not o3d.io.write_point_cloud(str(folder / f"{name}.ply"), cloud):
        raise OSError(f"{name} PLY 저장 실패")
    # bgr remains the final color frame for geometry and older readers.
    extra = {'label_bgr': np.stack(colors[:-1])} if colors else {}
    np.savez_compressed(folder / f"{name}.npz", bgr=image, depth_m=depth, **extra,
                        stamp_ns=camera.stamp_ns, depth_frames=DEPTH_FRAMES if name == "worktable" else 1,
                        base_T_optical=transform, base_T_flange=flange,
                        joints_rad=joints, k=camera.info.k, d=camera.info.d)
    print(f"{name} 저장 완료", flush=True)


def clearance(fixed, depth, config):
    from segmentation import segment
    points, objects = segment(fixed, depth, config)
    if not objects:
        raise ValueError("작업 영역에서 물체를 찾지 못했습니다.")
    highest = max(np.percentile(points[obj.pixels][:, 2], 99) for obj in objects)
    # Reserve 220 mm for the AG95 and 40 mm of additional vertical clearance.
    return max(.32, highest + .26)


class WorktableTimeout(ValueError):
    """Only a missing frame window may trigger a fresh camera attempt."""


class HeightExceeded(ValueError):
    def __init__(self, limit, required, depth):
        self.required = required
        self.depth = depth
        super().__init__(f'작업대 높이 초과 | 계획 최소 플랜지 Z {limit*1000:.1f} mm, '
                         f'측정 필요 Z {required*1000:.1f} mm')


def capture_worktable(camera, motion, after, target, config, minimum_z, *, colors=None):
    # Height and timing failures have independent budgets. Never reuse stale frames.
    for attempt in range(2):
        try:
            return timed_burst(camera, motion, after, target, config, minimum_z, colors=colors)
        except HeightExceeded as exc:
            if attempt or motion.stop.is_set():
                raise
            print(f'{exc} | 정지 상태에서 높이 재측정 1/1', flush=True)
            after = max(camera.stamp_ns+1, motion.node.get_clock().now().nanoseconds)


def timed_burst(camera, motion, after, target, config, minimum_z, *, colors=None):
    # A lost feedback interval cannot be recovered for old frame timestamps.
    for attempt in range(2):
        try:
            return worktable_burst(camera, motion, after, target, config, minimum_z, colors=colors)
        except ValueError as exc:
            if attempt or motion.stop.is_set() or not (isinstance(exc, WorktableTimeout) or feedback_gap(exc)):
                raise
            print(f"{exc} | 정지 상태에서 작업대 새 영상 재수집 1/1", flush=True)
            after = motion.node.get_clock().now().nanoseconds


def worktable_burst(camera, motion, after, target, config, minimum_z, *, colors=None):
    clock = motion.node.get_clock()
    deadline = time.monotonic()+10
    samples, images = deque(maxlen=DEPTH_FRAMES), deque(maxlen=DEPTH_FRAMES)
    first = None
    last_depth = last_color = after-1
    print(f"작업대 독립 수집 | 깊이 2초 이내 {DEPTH_FRAMES}장 · RGB {DEPTH_FRAMES}장", flush=True)
    while True:
        if motion.stop.is_set():
            raise ValueError("중단 요청")
        if time.monotonic() >= deadline:
            now = clock.now().nanoseconds
            recent = sum(t >= now-2_000_000_000 for t, _ in samples)
            raise WorktableTimeout(f"작업대 수집 시간 초과 | 최근 2초 깊이 {recent}/{DEPTH_FRAMES}장, "
                                   f"RGB {len(images)}/{DEPTH_FRAMES}장 (최신 영상 필요)")
        pair = camera.read()
        color = camera.read_color()
        now = clock.now().nanoseconds
        if color is not None and color[0] > last_color:
            last_color = color[0]
            if last_color > now+500_000_000:
                raise ValueError("작업대 RGB 시간 불일치")
            if now-last_color < 500_000_000:
                images.append(color)
        if pair is not None and camera.stamp_ns > last_depth:
            last_depth = camera.stamp_ns
            if last_depth > now+500_000_000:
                raise ValueError("작업대 깊이 시간 불일치")
            depth = pair[1]
            if now-last_depth < 500_000_000 and np.count_nonzero(depth) >= depth.size*.1:
                if first is None:
                    first = last_depth
                    _, initial = motion.feedback.at_rest(first)
                    if not np.allclose(initial, target, atol=.01, rtol=0):
                        raise ValueError("작업대 촬영 자세가 계획과 다릅니다.")
                samples.append((last_depth, depth))
        if (len(samples) == len(images) == DEPTH_FRAMES
                and max(now, samples[-1][0])-samples[0][0] <= 2_000_000_000
                and now-min(samples[-1][0], images[-1][0]) < 500_000_000):
            break
        if pair is None and color is None:
            time.sleep(.005)
    stamp = samples[-1][0]
    image = images[-1][1]
    print(f"작업대 수집 완료 | 깊이 {len(samples)}장 · RGB {len(images)}장", flush=True)
    if samples[0][0] != first:
        _, initial = motion.feedback.at_rest(samples[0][0])
        if not np.allclose(initial, target, atol=.01, rtol=0):
            raise ValueError("작업대 촬영 중 자세 변경")
    frames = [sample for _, sample in samples]
    flange, joints = motion.feedback.at_rest(max(stamp, images[-1][0]))
    if not np.allclose(joints, target, atol=.01, rtol=0):
        raise ValueError("작업대 촬영 중 자세 변경")
    filtered = median_depth(frames)
    if minimum_z is not None:
        # A fresh burst must also clear the first and last raw-frame guards.
        heights = [clearance(camera, sample, config) for sample in (frames[0], frames[-1], filtered)]
        if max(heights) > minimum_z:
            print('필요 플랜지 Z (mm) | 첫 장 %.1f · 마지막 %.1f · 중앙값 %.1f' %
                  tuple(h*1000 for h in heights), flush=True)
            raise HeightExceeded(minimum_z, max(heights), filtered)
    if colors is not None:
        colors[:] = [color for _, color in images]
    return image, filtered, flange, joints


def verify_return(motion, front, realign):
    from pick_one import pose_check, pose_error, require

    for attempt in range(2):
        joints = motion.measured(timeout=8.)
        require(front is not None, "정면 촬영값 누락")
        target_pose, target = front
        pose, current = stationary_pose(motion)
        require(not motion.stop.is_set(), '중단 요청')
        require(np.max(abs(current-joints)) < .001, '정면 확인 중 자세 변경')
        distance, angle = pose_error(pose, target_pose)
        delta = np.max(abs(current-target))
        print(f'촬영 정면 대비 오차 | {distance*1000:.2f} mm, {np.degrees(angle):.3f}°, '
              f'최대 관절 차이 {delta:.5f} rad', flush=True)
        require(delta < .01 and distance <= .006 and angle <= .02,
                '정면 미세 조정 범위 초과')
        if not attempt and realign and (distance > .0025 or angle > .012 or delta > .005):
            print('촬영 정면으로 저속 미세 조정 계획 중 (1회)', flush=True)
            realign(current, target)
            time.sleep(.8)
            continue
        pose_check(pose, target_pose)
        require(delta <= .005, '정면 복귀 후 관절값을 확인하세요.')
        return


def recheck_count(folder, config, motion, fixed, target, minimum_z):
    """One stationary recapture only. Do not repeat a motion or mix moved objects."""
    from reconstruction import CountMismatch, read_view, match, VIEWS
    try:
        read_view(folder, 'worktable', config)
        return
    except CountMismatch as exc:
        print(f'{exc} | 정면 정지 상태에서 작업대 1회 재촬영', flush=True)
    after = motion.node.get_clock().now().nanoseconds
    colors = []
    sample = capture_worktable(fixed, motion, after, target, config, minimum_z, colors=colors)
    for ext in ('npz','ply'):
        (folder/f'worktable.{ext}').rename(folder/f'worktable_initial.{ext}')
    save_view(folder,'worktable',fixed,sample,fixed.transform,colors=colors)
    try:
        _, objects, *_ = read_view(folder,'worktable',config)
    except CountMismatch as exc:
        raise ValueError(f'{exc} | 재촬영 후에도 불일치. 다시 스캔하세요.') from exc
    reference = np.array([o.center for o in objects])
    hits = np.zeros(len(objects),int)
    for name in VIEWS:
        if name != 'worktable':
            matched,_,_ = match(reference,read_view(folder,name,config)[1])
            for i in matched:
                hits[i] += 1
    if np.any(hits < 2):
        raise ValueError('작업대 재촬영과 손목 2시점 위치 일치 확인 실패. 다시 스캔하세요.')
    print(f'작업대 재검사 완료 | {len(objects)}개',flush=True)


def check_scan_start(motion, fixed, config, plan, prepare, ready, confirm):
    """Only stationary preflight can replace a plan, never a partially executed scan."""
    for attempt in range(2):
        initial, path, minimum, routes = plan
        confirm()
        ready(initial)
        colors = []
        after = motion.node.get_clock().now().nanoseconds
        try:
            sample = capture_worktable(fixed, motion, after, initial, config, minimum, colors=colors)
        except HeightExceeded as exc:
            if attempt or motion.stop.is_set():
                raise ValueError(f'{exc} | 재계획 후에도 높이 초과, 스캔 중단') from exc
            print(f'{exc} | 새 측정값으로 스캔 경로 재계획 1/1', flush=True)
            plan = prepare(exc.depth, exc.required)
            continue
        return plan, (sample, colors)


def scan(motion, fixed, wrist, plans, config, minimum_z, *, realign=None, routes=None, ready=None,
         worktable=None):
    from label_retry import POSES, follow, visit, recheck_routes
    routes = routes or {}
    started = time.monotonic()
    results = HERE / "result"
    results.mkdir(exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="scan_", dir=results))
    print(folder, flush=True)
    (folder / "workspace.json").write_text(json.dumps(config, indent=2))
    captured_front = None
    for name, (target, trajectory) in plans.items():
        if motion.stop.is_set():
            raise ValueError("중단 요청")
        try:
            if name in routes:
                print(f'{name} 이동 준비', flush=True)
                follow(motion, routes[name], ready)
                if name in POSES:
                    visit(folder, name, motion, wrist, target, ready)
                    continue
            elif trajectory is not None:
                print(f"{name} 이동 준비", flush=True)
                motion.execute_checked(trajectory)
            time.sleep(.4)
            if name == "return_front":
                print("촬영 완료 | 정면 도착 확인 중", flush=True)
                verify_return(motion, captured_front, realign)
        except (ValueError, TimeoutError, RuntimeError, OSError) as exc:
            if name in routes:
                message = f'{name} 라벨 연결 구간 중단 | {exc}'
                print(message, flush=True)
                try:
                    (folder/'label_error.txt').write_text(message)
                except OSError:
                    pass
            if name != "return_front" or motion.stop.is_set():
                raise
            # The timeout may be before dispatch or after arrival. Never resend.
            raise ReturnUnverified(folder, exc) from exc
        if name == "return_front":
            if 'expected_count' in config:
                recheck_count(folder, config, motion, fixed, target, minimum_z)
            print(f"스캔 및 정면 복귀 완료. 전체 촬영 {time.monotonic()-started:.1f}초", flush=True)
            return folder
        after = motion.node.get_clock().now().nanoseconds
        if name == "front":
            if worktable is None:
                colors = []
                fixed_frame = capture_worktable(fixed, motion, after, target, config, minimum_z, colors=colors)
            else:
                fixed_frame, colors = worktable
            save_view(folder, "worktable", fixed, fixed_frame, fixed.transform, colors=colors)
            del colors
            if routes:
                recheck_routes(folder, config, routes, motion.stop)
        after = motion.node.get_clock().now().nanoseconds
        sample = capture(wrist, motion.feedback, after, target, motion.stop)
        if name == "front":
            captured_front = sample[2], sample[3]
        save_view(folder, name, wrist, sample, sample[2] @ wrist_transform())


def run(node, feedback, *, slow=False, control=None):
    """One scan pipeline. Qt supplies the confirmation instead of OpenCV keys."""
    from pick_one import RemoteCmdInterface, command, opening, gripper_state, pose_check, require
    from tilt_rviz import flange
    motion = ScanReplay(node, feedback)
    if control is not None:
        motion.stop = control.stop
    gripper = node.create_client(RemoteCmdInterface, '/fairino_remote_command_service')
    client = node.create_client(GetPositionIK, "/compute_ik")
    pub = RvizPreview(node, motion.stop)
    fixed = WorktableScanCamera(node)
    wrist = Camera(node, "wrist", queue_size=16)
    worker = Thread(target=rclpy.spin, args=(node,), daemon=True)
    worker.start()
    title = "FR5 Scan | P preview | A move and capture | Q stop"
    plans = None
    executor = ThreadPoolExecutor(max_workers=1)
    job = None
    try:
        reference = json.loads(REFERENCE.read_text())
        start = np.array(reference["joints_rad"])
        front = np.array(reference["base_T_flange"]) @ wrist_transform()
        fixed_frame = wrist_frame = None
        deadline = time.monotonic()+8
        while fixed_frame is None or wrist_frame is None or fixed.latest_color is None:
            if time.monotonic() > deadline:
                raise ValueError("worktable 및 wrist 정렬 깊이 입력을 확인하세요.")
            fixed_frame = fixed.read() or fixed_frame
            wrist_frame = wrist.read() or wrist_frame
            time.sleep(.02)
        config = workspace.load(fixed)
        if not config:
            raise ValueError("먼저 main.py에서 작업 영역을 등록하세요.")
        if getattr(control, 'expected_count', None) is not None:
            config = dict(config, expected_count=control.expected_count)
        poses = viewpoints(front, np.array(config["vertices_m"]))

        def ready(initial):
            pub.wait_connected()
            def send(txt):
                return command(motion, gripper, txt)
            require(gripper.wait_for_service(timeout_sec=4.), '그리퍼 서비스 없음')
            require(opening(send) >= 98 and gripper_state(send) == 1, 'AG95 완전 열림 필요')
            require(np.max(abs(motion.measured()-initial)) < .001, '시작 자세 변경')
            pose_check(stationary_pose(motion)[0], flange(initial))

        def prepare(depth=None, required=0.):
            initial = motion.measured()
            require(np.allclose(initial, start, atol=.005, rtol=0), '저장한 정면 자세에서 시작하세요.')
            ready(initial)
            if depth is None:
                after = node.get_clock().now().nanoseconds
                depth = capture_worktable(fixed, motion, after, initial, config, None)[1]
            minimum = max(clearance(fixed, depth, config), required) + .005
            print(f'작업대 {DEPTH_FRAMES}장 중앙값 | 계획 최소 플랜지 Z {minimum*1000:.1f} mm', flush=True)
            from label_clearance import LabelScene
            from segmentation import segment
            scene = LabelScene(*segment(fixed, depth, config), config['plane'])
            path, routes = preview(motion, client, pub, poses, initial, minimum, scene, slow=slow)
            return initial, path, minimum, routes

        def capture_plan(plan):
            def confirm():
                if control is not None:
                    require(control.confirm('scan') == 'A', '스캔 취소')
                elif plan_changed.is_set():
                    print('새 RViz 경로 확인 후 A를 누르세요. Q 중단', flush=True)
                    while not approved.wait(.1):
                        require(not motion.stop.is_set(), '스캔 취소')

            def replan(depth, required):
                updated = prepare(depth, required)
                plan_changed.set()
                return updated

            checked, worktable = check_scan_start(motion, fixed, config, plan, replan, ready, confirm)
            initial, path, minimum, routes = checked

            def realign(current, target):
                from front_return import plan_home
                ready(current)
                trajectory, verify = plan_home(motion, fixed, pub, config, current, target, fine=True)
                verify()
                ready(current)
                motion.execute_checked(trajectory)

            return scan(motion, fixed, wrist, path, config, minimum, realign=realign,
                        routes=routes, ready=ready, worktable=worktable)

        plan_changed, approved = Event(), Event()
        if control is not None:
            return capture_plan(prepare())

        while rclpy.ok():
            if job and job.done():
                return job.result()
            display = np.hstack([cv2.resize(camera.preview(), (640, 480)) for camera in (fixed, wrist)])
            status = "Scanning / returning | Q stop" if job else ("A: move and capture" if plans else "P: preview")
            if plan_changed.is_set() and not approved.is_set():
                status = "Replanned | A: approve new RViz path | Q: stop"
            cv2.putText(display, status, (10, 30), 0, .7, (0, 255, 255), 2)
            cv2.imshow(title, display)
            key = cv2.waitKey(30) & 255
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if job:
                if plan_changed.is_set() and key in (ord("a"), ord("A")):
                    approved.set()
                continue
            if key in (ord("p"), ord("P")):
                plans = None
                try:
                    plans = prepare()
                    print("정면 → 우측 → 오른쪽 라벨 → 상단 → 좌측 → 왼쪽 라벨 → 정면 복귀. RViz 확인 후 A로 이동합니다. 복귀 오차가 크면 저속 미세 조정 1회 포함.", flush=True)
                except (ValueError, TimeoutError) as error:
                    print(error, flush=True)
            elif key in (ord("a"), ord("A")) and plans:
                job = executor.submit(capture_plan, plans)
    finally:
        motion.stop.set()
        executor.shutdown(wait=True)
        if control is None:
            cv2.destroyAllWindows()
        rclpy.try_shutdown()
        worker.join(timeout=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record-front", action="store_true", help="현재 정지 자세를 새 정면 기준으로 저장")
    parser.add_argument("--slow", action="store_true", help="기존 스캔 관절 속도·가속도 배율 5%% 사용 (기본 속도 12%%, 가속도 20%%)")
    args = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node("worktable_scan")
    feedback = FlangeFeedback(node.get_clock(), use_rpc=True, retry_slow_sample=True)
    try:
        if args.record_front:
            time.sleep(.8)
            record_front(feedback)
        else:
            run(node, feedback, slow=args.slow)
    except (OSError, ValueError, RuntimeError, TimeoutError) as exc:
        raise SystemExit(str(exc))
    finally:
        feedback.stop.set()
        node.destroy_node()
        rclpy.try_shutdown()
