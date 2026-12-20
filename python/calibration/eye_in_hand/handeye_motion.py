"""Plan and replay an ordered list of previously taught FR5 joint poses."""
import json
import time
from pathlib import Path
from threading import Event

import numpy as np
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import Constraints, JointConstraint, MoveItErrorCodes
from moveit_msgs.srv import GetMotionPlan
from rclpy.action import ActionClient

JOINTS = [f'j{i}' for i in range(1, 7)]


def automatic_targets(center):
    """Sample two nonparallel wrist axes around the measured, board-facing pose."""
    offsets_deg = [
        (0, 0), (6, 0), (12, 0), (12, 4), (9, 8), (6, 7),
        (6, 14), (0, 14), (0, 7), (-6, 7), (-6, 14), (-9, 8),
        (-12, 4), (-12, 0), (-6, 0), (-12, -4), (-9, -8), (-6, -14),
        (0, -14), (0, -7), (6, -7), (6, -14), (9, -8), (12, -4),
    ]
    # Reserve viewpoints inside the same wrist limits for missed detections.
    offsets_deg.extend([(12, -10), (12, -14), (6, -4), (2, -4),
                        (-3, -10), (-12, -10), (-12, -14), (-6, -4),
                        (-3, 4), (-12, 10), (-12, 14), (-3, 10),
                        (3, 10), (12, 14), (12, 10), (6, 4)])
    targets = np.tile(center, (len(offsets_deg), 1))
    targets[:, 4:6] += np.deg2rad(offsets_deg)
    return targets


def load_targets(path):
    targets = []
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        joints = np.asarray(row.get('joints_rad'), dtype=float)
        if row.get('parent') != 'fairino_flange' or joints.shape != (6,) or not np.isfinite(joints).all():
            raise ValueError("Use a newly taught samples.jsonl containing six measured joints_rad per pose")
        targets.append(joints)
    if len(targets) < 12:
        raise ValueError("Teach at least 12 distinct poses first")
    return targets


def plan_request(start, target, scaling=.05):
    req = GetMotionPlan.Request()
    motion = req.motion_plan_request
    motion.group_name = 'fairino5_v6_group'
    motion.start_state.is_diff = True
    motion.start_state.joint_state.name = JOINTS
    motion.start_state.joint_state.position = start.tolist()
    motion.allowed_planning_time = 5.
    motion.num_planning_attempts = 3
    motion.max_velocity_scaling_factor = scaling
    motion.max_acceleration_scaling_factor = scaling
    goal = Constraints()
    for name, value in zip(JOINTS, target):
        goal.joint_constraints.append(JointConstraint(joint_name=name, position=float(value),
                                                     tolerance_above=.003, tolerance_below=.003, weight=1.))
    motion.goal_constraints = [goal]
    return req


class JointStatePending(ValueError):
    """The first complete ROS joint state has not arrived yet."""


class Replay:
    def __init__(self, node, feedback):
        self.stop = Event()
        self.node = node
        self.feedback = feedback
        self.plan = node.create_client(GetMotionPlan, '/plan_kinematic_path')
        self.execute = ActionClient(node, ExecuteTrajectory, '/execute_trajectory')
        self.last_state = None
        self.sweep_center = None
        from sensor_msgs.msg import JointState
        from rclpy.qos import qos_profile_sensor_data
        self.subscription = node.create_subscription(JointState, '/joint_states', self.on_state, qos_profile_sensor_data)

    def on_state(self, msg):
        values = dict(zip(msg.name, msg.position))
        if all(name in values for name in JOINTS):
            self.last_state = (msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
                               np.array([values[name] for name in JOINTS]))

    def measured(self):
        _, joints = self.feedback.at_rest(self.node.get_clock().now().nanoseconds)
        latest = self.last_state
        if latest is None:
            if self.node.count_publishers('/joint_states') == 0:
                raise JointStatePending("No /joint_states publisher: check FR5 MoveIt driver and ROS_DOMAIN_ID")
            raise JointStatePending("Waiting for /joint_states containing j1 through j6")
        age = self.node.get_clock().now().nanoseconds * 1e-9 - latest[0]
        if abs(age) > .5:
            raise ValueError(f"Stale /joint_states: timestamp difference {age:.3f} s (limit 0.5 s)")
        if not np.isfinite(latest[1]).all():
            raise ValueError("Non-finite ROS joint positions")
        delta = np.abs(latest[1] - joints)
        axis = int(np.argmax(delta))
        if delta[axis] > .01:
            raise ValueError(f"{JOINTS[axis]} mismatch: ROS {np.rad2deg(latest[1][axis]):.2f} deg, "
                             f"FR5 {np.rad2deg(joints[axis]):.2f} deg (limit 0.01 rad)")
        return joints

    def wait(self, future, timeout, cancelable=True):
        until = time.monotonic() + timeout
        while not future.done():
            if cancelable and self.stop.is_set():
                raise ValueError("Stopped by operator")
            if time.monotonic() > until:
                raise TimeoutError("MoveIt response timeout")
            time.sleep(.02)
        return future.result()

    def visit(self, target, first=False, local_path=False):
        if not self.plan.wait_for_service(timeout_sec=2.) or not self.execute.wait_for_server(timeout_sec=2.):
            raise ValueError("MoveIt planning or execution server unavailable")
        start = self.measured()
        if np.allclose(start, target, atol=.005, rtol=0):
            return
        if first:
            raise ValueError("Start at the first taught joint pose (within 0.005 rad)")
        scaling = .02 if self.sweep_center is not None else .05
        response = self.wait(self.plan.call_async(plan_request(start, target, scaling)), 10.).motion_plan_response
        if response.error_code.val != MoveItErrorCodes.SUCCESS:
            raise ValueError(f"MoveIt planning failed: {response.error_code.val}")
        trajectory = response.trajectory
        jt = trajectory.joint_trajectory
        if set(jt.joint_names) != set(JOINTS) or len(jt.joint_names) != 6 or not jt.points:
            raise ValueError("Invalid planned joint trajectory")
        indices = [jt.joint_names.index(name) for name in JOINTS]
        if (not np.allclose(np.asarray(jt.points[0].positions)[indices], self.measured(), atol=.01, rtol=0)
                or not np.allclose(np.asarray(jt.points[-1].positions)[indices], target, atol=.005, rtol=0)):
            raise ValueError("Trajectory endpoints differ from measured start or taught target")
        if local_path:
            # Do not execute a planner detour outside this small joint-space sweep.
            path = np.array([point.positions for point in jt.points])[:, indices]
            if self.sweep_center is not None:
                # Bound every planned waypoint relative to the original measured pose.
                limits = np.deg2rad([.3, .3, .3, .3, 6.3, 7.3])
                if np.any(np.abs(path - self.sweep_center) > limits):
                    raise ValueError("Trajectory leaves loading-box calibration joint limits")
            margin = np.deg2rad(1)
            if (not np.isfinite(path).all() or (path < np.minimum(start, target) - margin).any()
                    or (path > np.maximum(start, target) + margin).any()):
                raise ValueError("Automatic trajectory leaves local wrist sweep")
        self.execute_checked(trajectory)

    def execute_checked(self, trajectory):
        """Execute a previously planned trajectory only from its measured start."""
        if not self.execute.wait_for_server(timeout_sec=2.):
            raise ValueError("MoveIt execution server unavailable")
        jt = trajectory.joint_trajectory
        indices = [jt.joint_names.index(name) for name in JOINTS]
        if not np.allclose(np.array(jt.points[0].positions)[indices], self.measured(), atol=.01, rtol=0):
            raise ValueError("Robot moved since planning")
        goal = ExecuteTrajectory.Goal(trajectory=trajectory)
        if self.stop.is_set():
            raise ValueError("Stopped by operator")
        sent = self.execute.send_goal_async(goal)
        handle = None
        try:
            handle = self.wait(sent, 5., cancelable=False)
            if not handle.accepted:
                raise ValueError("MoveIt rejected execution")
            duration = jt.points[-1].time_from_start
            result = self.wait(handle.get_result_async(), duration.sec + duration.nanosec * 1e-9 + 10.)
            if result.result.error_code.val != MoveItErrorCodes.SUCCESS:
                raise ValueError(f"Execution failed: {result.result.error_code.val}")
        except BaseException:
            if handle is not None and handle.accepted:
                self.wait(handle.cancel_goal_async(), 2., cancelable=False)
            elif handle is None:
                def cancel_late(future):
                    accepted = future.result()
                    if accepted and accepted.accepted:
                        accepted.cancel_goal_async()
                sent.add_done_callback(cancel_late)
            raise
