"""Offline scan and silhouette tests."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import reconstruction
import scanning
from silhouette import filter_pixels, outline


class ScanHeightTest(unittest.TestCase):
    def setUp(self):
        self.motion, self.camera = Mock(), Mock()
        self.motion.stop.is_set.return_value = False
        self.target = np.zeros(6)
        self.motion.feedback.at_rest.return_value = np.eye(4), self.target
        self.clock = self.motion.node.get_clock.return_value
        self.clock.now.return_value.nanoseconds = 1
        self.plan = (self.target, 'first', .4, {})
        self.updated = (self.target, 'second', .425, {'new': True})
        self.prepare = Mock(return_value=self.updated)
        self.confirm = Mock()

    def frames(self, values):
        stamps = iter(enumerate(values, 1))

        def read():
            t, value = next(stamps)
            self.clock.now.return_value.nanoseconds = self.camera.stamp_ns = t
            return None, np.full((2, 2), value, dtype=float)

        self.camera.read.side_effect = read
        self.camera.read_color.side_effect = lambda: (self.camera.stamp_ns, self.camera.stamp_ns)

    def check(self):
        with patch('scanning.clearance', side_effect=lambda cam, depth, cfg: depth[0, 0]):
            return scanning.check_scan_start(self.motion, self.camera, {}, self.plan,
                                             self.prepare, Mock(), self.confirm)

    def test_planning_burst_uses_median(self):
        self.frames([.8] + [.38]*13 + [.9])
        sample = scanning.capture_worktable(self.camera, self.motion, 1, self.target, {}, None)
        np.testing.assert_allclose(sample[1], .38)
        self.assertEqual(self.camera.read.call_count, 15)

    def test_one_raw_spike_uses_fresh_burst_without_replan(self):
        self.frames([.42] + [.38]*14 + [.39]*15)
        plan, (sample, colors) = self.check()
        self.assertIs(plan, self.plan)
        self.prepare.assert_not_called()
        np.testing.assert_allclose(sample[1], .39)
        self.assertEqual(colors, list(range(16, 31)))

    def test_replan_and_verify_before_moving(self):
        self.frames([.41]*15 + [.42]*15 + [.419]*15)
        plan, (sample, colors) = self.check()
        self.prepare.assert_called_once()
        depth, required = self.prepare.call_args.args
        np.testing.assert_allclose(depth, .42)
        self.assertAlmostEqual(required, .42)
        self.assertIs(plan, self.updated)
        self.assertEqual(self.confirm.call_count, 2)
        self.assertEqual(colors, list(range(31, 46)))
        self.motion.execute_checked.assert_not_called()

    def test_replan_limit(self):
        self.frames([.42]*30 + [.45]*30)
        with self.assertRaisesRegex(ValueError, '재계획 후에도'):
            self.check()
        self.prepare.assert_called_once()
        self.motion.execute_checked.assert_not_called()

    def test_cancel_on_new_plan(self):
        self.frames([.42]*30)
        self.confirm.side_effect = [None, ValueError('취소')]
        with self.assertRaisesRegex(ValueError, '취소'):
            self.check()
        self.assertEqual(self.camera.read.call_count, 30)
        self.motion.execute_checked.assert_not_called()


class FrontReturnTest(unittest.TestCase):
    def setUp(self):
        self.motion = Mock()
        self.motion.stop.is_set.return_value = False
        self.front = np.eye(4), np.zeros(6)
        pose = np.eye(4)
        pose[:3, 3] = [.0001375, -.0008107, .003132]
        self.offset = pose, np.full(6, .00526)
        self.adjust = Mock()

    def verify(self, *states):
        self.motion.measured.side_effect = [state[1] for state in states]
        self.motion.feedback.at_rest.side_effect = states
        scanning.verify_return(self.motion, self.front, self.adjust)

    def test_aligned(self):
        self.verify(self.front)
        self.adjust.assert_not_called()

    @patch('scanning.time.sleep')
    def test_single_correction(self, _):
        self.verify(self.offset, self.front)
        self.adjust.assert_called_once_with(self.offset[1], self.front[1])

    @patch('scanning.time.sleep')
    def test_failed_correction(self, _):
        with self.assertRaisesRegex(ValueError, '3.24 mm'):
            self.verify(self.offset, self.offset)
        self.adjust.assert_called_once()

    def test_outside_range(self):
        self.offset[0][2, 3] = .007
        with self.assertRaisesRegex(ValueError, '범위 초과'):
            self.verify(self.offset)
        self.adjust.assert_not_called()

    def test_stop(self):
        self.motion.stop.is_set.return_value = True
        with self.assertRaisesRegex(ValueError, '중단 요청'):
            self.verify(self.offset)
        self.adjust.assert_not_called()


class ScanFeedbackTest(unittest.TestCase):
    gap = "No FR5 feedback near image: FR5 feedback queries exceeded the sampling window"

    def setUp(self):
        self.motion = scanning.ScanReplay.__new__(scanning.ScanReplay)
        self.motion.stop = Mock()
        self.motion.stop.is_set.return_value = False
        self.motion.execute = Mock()
        self.motion.execute.wait_for_server.return_value = True
        self.motion.execute.send_goal_async.return_value.result.return_value.accepted = True
        self.motion.wait = Mock()
        handle = Mock(accepted=True)
        result = Mock()
        result.result.error_code.val = 1
        self.motion.wait.side_effect = [handle, result]
        self.tr = Mock()
        self.tr.joint_trajectory.joint_names = scanning.JOINTS
        point = Mock(positions=[0.]*6)
        point.time_from_start.sec = 1
        point.time_from_start.nanosec = 0
        self.tr.joint_trajectory.points = [point]

    def setup_joint_discovery(self):
        self.motion.last_state = None
        self.motion.node = Mock()
        self.motion.node.get_clock.return_value.now.return_value.nanoseconds = 1000000000
        self.motion.node.count_publishers.return_value = 0
        self.motion.feedback = Mock()
        self.motion.feedback.at_rest.return_value = np.eye(4), np.zeros(6)

    def test_late_publisher_then_complete_sample_sends_once(self):
        self.setup_joint_discovery()
        def discover(delay):
            if self.motion.node.count_publishers.return_value == 0:
                self.motion.node.count_publishers.return_value = 1
            else:
                msg = Mock(position=[0.]*6, header=Mock(stamp=Mock(sec=1,nanosec=0)))
                msg.name = scanning.JOINTS
                self.motion.on_state(msg)
        self.motion.stop.wait.side_effect = discover
        with patch('handeye_motion.ExecuteTrajectory.Goal'):
            scanning.execute_once(self.motion, self.tr)
        self.assertEqual(self.motion.stop.wait.call_count, 2)
        self.motion.execute.send_goal_async.assert_called_once()

    def test_missing_publisher_times_out_without_dispatch(self):
        self.setup_joint_discovery()
        with patch('scanning.time.monotonic', side_effect=[0.,0.,0.,8.1]), self.assertRaisesRegex(
                scanning.FeedbackTimeout, 'No /joint_states publisher'):
            scanning.execute_once(self.motion, self.tr)
        self.motion.execute.send_goal_async.assert_not_called()

    def test_late_joint_mismatch_or_stale_data_blocks_dispatch(self):
        for stamp, joints, reason in [(1., np.ones(6), 'mismatch'), (0., np.zeros(6), 'Stale')]:
            self.setup_joint_discovery()
            self.motion.stop.wait.side_effect = lambda delay: setattr(
                self.motion, 'last_state', (stamp, joints))
            with self.assertRaisesRegex(ValueError, reason):
                scanning.execute_once(self.motion, self.tr)
            self.motion.execute.send_goal_async.assert_not_called()

    def test_slow_rpc_discards_interval_without_reconnecting(self):
        from wrist_handeye import FlangeFeedback
        clock = Mock()
        clock.now.side_effect = [Mock(nanoseconds=t) for t in (0, 41_000_000, 70_000_000, 80_000_000)]
        with patch('wrist_handeye.Thread'), patch('wrist_handeye.xmlrpc.client.ServerProxy') as rpc:
            feedback = FlangeFeedback(clock, use_rpc=True, retry_slow_sample=True)
            feedback.frames.append(('stale',))
            controller = rpc.return_value.__enter__.return_value
            for name in ('GetActualToolFlangePose', 'GetActualJointSpeedsDegree', 'GetActualJointPosDegree'):
                getattr(controller, name).return_value = [0]*7
            feedback.stop = Mock()
            feedback.stop.is_set.side_effect = [False, False, False, True, True]
            feedback.receive_rpc()
            rpc.assert_called_once()
            self.assertEqual([f[0] for f in feedback.frames], [75_000_000])
            self.assertEqual(feedback.slow_samples, 1)
            self.assertEqual(feedback.last_slow_ms, 41.)
            self.assertEqual(feedback.error, 'No matching timestamp')
            self.assertEqual([c.args[0] for c in feedback.stop.wait.call_args_list], [.02, .02])

    def test_fresh_feedback_after_three_seconds(self):
        with patch.object(scanning.Replay, 'measured', side_effect=[ValueError(self.gap), np.zeros(6)]), \
                patch('scanning.time.monotonic', side_effect=[0., 0., 4., 4., 4.]):
            np.testing.assert_equal(self.motion.measured(), np.zeros(6))

    def test_recover_before_sending_only_once(self):
        with patch.object(scanning.Replay, 'measured', side_effect=[
                ValueError(self.gap), ValueError('Incomplete FR5 feedback around image'), np.zeros(6)]), \
                patch('handeye_motion.ExecuteTrajectory.Goal'):
            self.motion.execute_checked(self.tr)
        self.motion.execute.send_goal_async.assert_called_once()

    def test_held_retry_lost_grip_prevents_send(self):
        guard = Mock(side_effect=[None, ValueError('놓침')])
        with patch.object(scanning.Replay, 'measured', side_effect=ValueError(self.gap)) as read:
            with self.assertRaisesRegex(ValueError, '놓침'):
                scanning.execute_once(self.motion, self.tr, guard)
        read.assert_called_once()
        self.motion.execute.send_goal_async.assert_not_called()
        self.assertIsNone(self.motion.feedback_guard)

    def test_goal_failure_is_never_replayed(self):
        self.motion.execute.send_goal_async.side_effect = ValueError(self.gap)
        with patch.object(scanning.Replay, 'measured', return_value=np.zeros(6)), \
                patch('handeye_motion.ExecuteTrajectory.Goal'), self.assertRaises(ValueError):
            scanning.execute_once(self.motion, self.tr, Mock())
        self.motion.execute.send_goal_async.assert_called_once()
        self.assertIsNone(self.motion.feedback_guard)

    def test_timeout_and_wrong_start_never_send(self):
        with patch.object(scanning.Replay, 'measured', side_effect=ValueError(self.gap)), \
                patch('scanning.time.monotonic', side_effect=[0., 9.]), self.assertRaisesRegex(ValueError, '시간 초과'):
            self.motion.execute_checked(self.tr)
        with patch.object(scanning.Replay, 'measured', side_effect=[ValueError(self.gap), np.ones(6)]), \
                self.assertRaisesRegex(ValueError, 'Robot moved'):
            self.motion.execute_checked(self.tr)
        self.motion.execute.send_goal_async.assert_not_called()

    def test_motion_and_stop_are_not_retried(self):
        with patch.object(scanning.Replay, 'measured', side_effect=ValueError('Flange moving: wait until stationary')) as read, \
                self.assertRaisesRegex(ValueError, 'moving'):
            self.motion.execute_checked(self.tr)
        read.assert_called_once()
        self.motion.stop.wait.side_effect = lambda _: setattr(self.motion.stop.is_set, 'return_value', True)
        with patch.object(scanning.Replay, 'measured', side_effect=ValueError(self.gap)), \
                self.assertRaisesRegex(ValueError, '중단'):
            self.motion.execute_checked(self.tr)
        self.motion.execute.send_goal_async.assert_not_called()

    def test_recollect_after_feedback_gap(self):
        self.motion.node = Mock()
        self.motion.node.get_clock.return_value.now.return_value.nanoseconds = 123
        with patch('scanning.worktable_burst', side_effect=[ValueError(self.gap), 'fresh']) as burst:
            self.assertEqual(scanning.capture_worktable(None, self.motion, 10, None, {}, .4), 'fresh')
            self.assertEqual([call.args[2] for call in burst.call_args_list], [10, 123])


class ScanTest(unittest.TestCase):
    def test_label_buffer_uses_intermediate_frame_and_rejects_old_rgb(self):
        from collections import deque
        from types import SimpleNamespace
        def msg(t):
            return SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=t)))
        cam = scanning.Camera.__new__(scanning.Camera)
        cam.queue = deque(maxlen=16)
        cam.info = object()
        def decode(rgb, depth, info):
            cam.stamp_ns = depth.header.stamp.nanosec
            return np.zeros((2,2,3)), np.ones((2,2))
        cam._decode = decode
        cam.receive(msg(98), msg(101))
        cam.receive(msg(110), msg(110))
        feedback = Mock(slow_samples=0)
        def stationary(t):
            if t == 110:
                for stamp in (140, 170, 200):
                    cam.receive(msg(stamp), msg(stamp))
            if t != 170:
                raise ValueError('Incomplete FR5 feedback around image')
            return np.eye(4), np.zeros(6)
        feedback.at_rest.side_effect = stationary
        stop = Mock()
        stop.is_set.return_value = False
        scanning.capture(cam, feedback, 100, np.zeros(6), stop, label_view=True)
        self.assertEqual([c.args[0] for c in feedback.at_rest.call_args_list], [110, 140, 170])
        self.assertEqual(cam.stamp_ns, 170)

    def test_scan_travel_and_slow_profiles(self):
        start, goal = np.zeros(6), np.full(6, .1)
        fast = scanning.scan_request(start, goal).motion_plan_request
        slow = scanning.scan_request(start, goal, slow=True).motion_plan_request
        original = scanning.plan_request(start, goal).motion_plan_request
        self.assertEqual(slow, original)
        self.assertEqual(slow.max_velocity_scaling_factor, .05)
        self.assertEqual(slow.max_acceleration_scaling_factor, .05)
        self.assertEqual(fast.max_velocity_scaling_factor, .12)
        self.assertEqual(fast.max_acceleration_scaling_factor, .20)
        self.assertEqual(fast.goal_constraints, slow.goal_constraints)
        self.assertEqual(fast.start_state, slow.start_state)

    def test_single_wrist_and_worktable_median(self):
        motion = Mock()
        motion.stop.is_set.return_value = False
        target = np.zeros(6)
        motion.feedback.at_rest.return_value = np.eye(4), target
        motion.node.get_clock.return_value.now.return_value.nanoseconds = 1
        motion.measured.return_value = target
        plans = {name: (target, None) for name in
                 ('front', 'right', 'top', 'left', 'return_front')}

        def camera():
            cam = Mock()
            stamps = iter(range(1, 16))

            def read(**kwargs):
                cam.stamp_ns = next(stamps)
                return np.zeros((2, 2, 3), np.uint8), np.full((2, 2), cam.stamp_ns, np.float32)

            cam.read.side_effect = read
            cam.read_color.side_effect = lambda: (cam.stamp_ns, np.zeros((2, 2, 3), np.uint8))
            cam.transform = np.eye(4)
            cam.optical_rays = np.ones((2, 2, 3))
            cam.info.k = np.eye(3)
            cam.info.d = np.zeros(5)
            return cam

        with TemporaryDirectory() as tmp, patch.object(scanning, 'HERE', Path(tmp)), \
                patch.object(scanning, 'wrist_transform', return_value=np.eye(4)), \
                patch.object(scanning, 'clearance', return_value=.3), patch('scanning.time.sleep'):
            fixed, wrist = camera(), camera()
            scanning.scan(motion, fixed, wrist, plans, {}, .4)
            self.assertEqual(wrist.read.call_count, 4)
            folder = next((Path(tmp)/'result').iterdir())
            for i, name in enumerate(reconstruction.VIEWS):
                with np.load(folder/f'{name}.npz') as data:
                    self.assertEqual(data['depth_frames'], 1 if i else 15)
                    if i == 0:
                        self.assertEqual(len(data['label_bgr']), 14)
                    else:
                        self.assertNotIn('label_bgr', data.files)
                    np.testing.assert_array_equal(data['depth_m'], [8,1,2,4,3][i])
            motion.execute_checked.assert_not_called()

    def test_delayed_burst_uses_only_fresh_frames(self):
        motion, camera = Mock(), Mock()
        target = np.zeros(6)
        motion.stop.is_set.return_value = False
        motion.feedback.at_rest.return_value = np.eye(4), target
        clock = motion.node.get_clock.return_value
        stamps = iter([1, 2, 3] + [3_000_000_000 + i*50_000_000 for i in range(15)])

        def read():
            camera.stamp_ns = next(stamps)
            clock.now.return_value.nanoseconds = camera.stamp_ns
            value = 99 if camera.stamp_ns < 4 else 1 + (camera.stamp_ns-3_000_000_000)//50_000_000
            return value, np.full((2, 2), value, np.float32)

        camera.read.side_effect = read
        camera.read_color.side_effect = lambda: (camera.stamp_ns, 99 if camera.stamp_ns < 4 else
                                                1 + (camera.stamp_ns-3_000_000_000)//50_000_000)
        with patch.object(scanning, 'clearance', return_value=.3):
            colors = []
            image, depth, _, _ = scanning.capture_worktable(camera, motion, 1, target, {}, .4, colors=colors)
            self.assertEqual(colors, list(range(1, 16)))
        self.assertEqual(image, 15)
        np.testing.assert_array_equal(depth, 8)
        self.assertEqual([c.args[0] for c in motion.feedback.at_rest.call_args_list],
                         [1, 3_000_000_000, 3_700_000_000])
        motion.execute_checked.assert_not_called()

    def test_depth_outage_stops_without_motion(self):
        motion, camera = Mock(), Mock()
        motion.stop.is_set.return_value = False
        motion.node.get_clock.return_value.now.return_value.nanoseconds = 11_000_000_000
        camera.stamp_ns = 1
        camera.read.return_value = None
        camera.read_color.return_value = None
        with patch('scanning.time.monotonic', side_effect=[0, 1, 11, 12, 13, 23]), \
                patch('scanning.time.sleep'), self.assertRaisesRegex(scanning.WorktableTimeout, '0/15'):
            scanning.capture_worktable(camera, motion, 1, np.zeros(6), {}, .4)
        self.assertEqual(camera.read.call_count, 2)
        motion.execute_checked.assert_not_called()

    def test_timeout_then_fresh_independent_streams(self):
        motion, camera = Mock(), Mock()
        target = np.zeros(6)
        motion.stop.is_set.return_value = False
        motion.feedback.at_rest.return_value = np.eye(4), target
        motion.node.get_clock.return_value.now.return_value.nanoseconds = 100
        stamps = iter([1, 2] + list(range(100, 130)))

        def depth():
            camera.stamp_ns = next(stamps)
            t = camera.stamp_ns
            if t >= 100 and t % 2:
                return None
            return None, np.full((2, 2), t, np.float32)

        def rgb():
            t = camera.stamp_ns
            return (t, t) if t < 100 or t % 2 else None

        camera.read.side_effect = depth
        camera.read_color.side_effect = rgb
        colors = []
        with patch('scanning.time.monotonic', side_effect=[0, 1, 11, 12]+[13]*31), \
                patch('scanning.clearance', return_value=.3):
            image, result, *_ = scanning.capture_worktable(camera, motion, 1, target, {}, .4, colors=colors)
        self.assertEqual(colors, list(range(101, 130, 2)))
        self.assertEqual(image, 129)
        np.testing.assert_array_equal(result, 114)
        motion.execute_checked.assert_not_called()

    def test_no_retry_after_stop_or_scene_change(self):
        motion = Mock()
        for stopped, error in [(True, scanning.WorktableTimeout('timeout')),
                               (False, ValueError('물체 높이가 변경됐습니다.'))]:
            motion.stop.is_set.return_value = stopped
            with patch('scanning.worktable_burst', side_effect=error) as burst, self.assertRaises(ValueError):
                scanning.capture_worktable(None, motion, 1, None, {}, .4)
            burst.assert_called_once()

    def test_no_stale_fallback(self):
        with TemporaryDirectory() as tmp, patch.object(reconstruction, 'RESULTS', Path(tmp)):
            for i in (1, 2):
                folder = Path(tmp)/f'scan_{i}'
                folder.mkdir()
                config = folder/'workspace.json'
                config.touch()
                os.utime(config, (i, i))
                for name in reconstruction.VIEWS:
                    if i == 1 or name != 'top':
                        (folder/f'{name}.npz').touch()
            self.assertEqual(reconstruction.newest_scan(), folder)
            with self.assertRaisesRegex(ValueError, 'top'):
                reconstruction.latest()


class OutlineTest(unittest.TestCase):
    def test_dark_and_white_preserve_sticker(self):
        for color in (20, 245):
            rgb = np.full((80, 80, 3), [181, 151, 124], np.uint8)
            rgb[20:60, 20:60] = color
            rgb[33:43, 33:43] = 255-color
            mask = np.zeros((80, 80), bool)
            mask[17:63, 17:63] = True
            result = outline(rgb, np.where(mask))
            self.assertEqual(result[38, 38], 255)
            self.assertEqual(result[18, 38], 0)

    def test_low_contrast(self):
        rgb = np.full((80, 80, 3), 240, np.uint8)
        rgb[20:60, 20:60] = 245
        self.assertIsNone(outline(rgb, np.where(rgb[:,:,0] == 245)))

    def test_two_contradicting_views_required(self):
        pts = np.array([[[10., 10., 1.], [1., 1., 1.], [50., 50., 1.]]])
        mask = np.zeros((20,20), np.uint8)
        mask[7:14,7:14] = 255
        views = {'right': (mask, np.eye(3), np.eye(4))}
        pixels = np.where(np.ones((1,3)))
        self.assertEqual(len(filter_pixels(pts, pixels, 'front', views)[0]), 3)
        views['left'] = views['right']
        np.testing.assert_array_equal(filter_pixels(pts, pixels, 'front', views)[1], [0, 2])


class ReturnFeedbackTest(unittest.TestCase):
    def test_timeout_after_return_never_resends(self):
        motion = Mock()
        motion.stop.is_set.return_value = False
        motion.measured.side_effect = scanning.FeedbackTimeout('timeout')
        with TemporaryDirectory() as tmp, patch.object(scanning, 'HERE', Path(tmp)), \
                patch('scanning.time.sleep'), self.assertRaises(scanning.ReturnUnverified):
            scanning.scan(motion, None, None, {'return_front': (np.zeros(6), 'path')}, {}, .4)
        motion.execute_checked.assert_called_once_with('path')
        motion.measured.assert_called_once_with(timeout=8.)


class BatchCountTest(unittest.TestCase):
    def check_views(self, expected, views, supported=False, residual=0):
        from types import SimpleNamespace
        def obj(index, size):
            return SimpleNamespace(center=np.array([index*.1,0.,.5]),
                                   pixels=(np.arange(size),np.zeros(size,int)))
        real = [obj(i,200) for i in range(expected)]
        extra = obj(4,135)
        points = np.zeros((200,1,3))
        points[:,:,2] = .5
        work = (points,[extra,*real])
        wrist = (None,real+([extra] if supported else []),None,np.ones((20,20)),
                 SimpleNamespace(intrinsic_matrix=np.eye(3)),np.eye(4))
        obstacles = []
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ('front','right','left','top')[:views]:
                (folder/f'{name}.npz').touch()
            with patch.object(reconstruction,'_read_view',side_effect=[work]+[wrist]*views), \
                 patch.object(reconstruction,'empty_mask',return_value=np.arange(135)>=residual):
                _,objects = reconstruction.read_view(folder,'worktable',dict(expected_count=expected),
                                                     obstacles=obstacles)
        self.assertEqual(objects,real)
        self.assertEqual(len(obstacles),residual)

    def test_three_and_final_one(self):
        for expected in (3,1):
            self.check_views(expected,3,residual=2)

    def test_unverified_excess_stops(self):
        for views,supported,residual in [(2,False,0),(3,True,0),(3,False,15)]:
            with self.assertRaises(reconstruction.CountMismatch):
                self.check_views(3,views,supported,residual)

    def test_recheck_only_once_without_moving(self):
        from types import SimpleNamespace
        obj = SimpleNamespace(center=np.array([.6,0.,.05]))
        frame = (None,[obj])
        for success in (True,False):
            mismatch = reconstruction.CountMismatch('수량 불일치')
            motion = Mock()
            with TemporaryDirectory() as tmp, patch.object(scanning,'capture_worktable') as capture, \
                 patch.object(scanning,'save_view'), patch.object(reconstruction,'read_view',
                         side_effect=[mismatch]+([frame]*5 if success else [mismatch])):
                folder = Path(tmp)
                for ext in ('npz','ply'):
                    (folder/f'worktable.{ext}').touch()
                args = (folder,dict(expected_count=1),motion,Mock(),np.zeros(6),.4)
                if success:
                    scanning.recheck_count(*args)
                else:
                    with self.assertRaisesRegex(ValueError,'재촬영 후에도'):
                        scanning.recheck_count(*args)
                capture.assert_called_once()
                motion.execute_checked.assert_not_called()


class RightViewRegistrationTest(unittest.TestCase):
    def setUp(self):
        from types import SimpleNamespace
        self.reference = np.array([[.67,y,.06] for y in (-.16,0.,.16)])
        self.delta = np.array([.015,-.026,0.])
        self.objects = [SimpleNamespace(center=c-self.delta,pixels=slice(i*200,(i+1)*200))
                        for i,c in enumerate(self.reference)]
        surface = np.repeat(self.reference,200,axis=0)
        self.points = surface-self.delta
        self.frames = {key:(surface,dict(enumerate(self.objects))) for key in ('front','top')}

    def recover(self):
        return reconstruction.recover_right(self.reference,self.objects,self.points,self.frames)

    def test_common_offset_and_reordered_objects(self):
        self.objects.reverse()
        self.assertFalse(reconstruction.match(self.reference,self.objects)[0])
        matched,shift,errors = self.recover()
        np.testing.assert_allclose(shift,self.delta)
        self.assertIs(matched[0],self.objects[-1])
        self.assertTrue(all(after==0 for _,after in errors))

    def test_shared_refinement_requires_surface_improvement(self):
        self.objects[0].center[0] -= .013
        # A single displaced centre cannot override accurate surface data.
        self.assertIsNone(self.recover())
        self.points[:,0] -= .002
        matched,shift,errors = self.recover()
        self.assertEqual(len(matched),3)
        np.testing.assert_allclose(shift,self.delta+[.002,0,0])
        self.assertTrue(all(after<=12 for _,after in errors))
        self.points[-200:,2] += .015
        self.assertIsNone(self.recover())

    def test_bad_surface_or_insufficient_views(self):
        self.points[:200,2] += .02
        self.assertIsNone(self.recover())
        self.points[:200,2] -= .02
        self.frames.pop('top')
        self.assertIsNone(self.recover())

    def test_individual_motion_and_large_shared_error(self):
        self.objects[0].center[0] += .014
        self.assertIsNone(self.recover())
        self.objects[0].center[0] -= .014
        self.reference[:,0] += .03
        self.assertIsNone(self.recover())
        self.objects.pop()
        self.assertIsNone(self.recover())

    def test_joint_startup_wait_does_not_retry_mismatch(self):
        motion = Mock()
        motion.stop.is_set.return_value = False
        read = Mock(side_effect=[scanning.JointStatePending('Waiting for /joint_states containing j1 through j6'),42])
        self.assertEqual(scanning.retry_read(motion,read,1),42)
        with self.assertRaisesRegex(ValueError,'mismatch'):
            scanning.retry_read(motion,Mock(side_effect=ValueError('j1 mismatch')),1)
