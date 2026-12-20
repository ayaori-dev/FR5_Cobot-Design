"""Offline inline label scans, with no ROS dispatch."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import label_retry as retry
from tilt_rviz import flange
from scanning import JOINTS


class LabelRetryTest(unittest.TestCase):
    def setUp(self):
        self.centers = np.array([[.67, .15, .06], [.66, -.2, .07], [.62, -.12, .05]])
        self.rows = [dict(id=i, code='unknown', hits=[]) for i in (1, 2, 3)]

    def test_both_views_contribute_even_if_already_classified(self):
        self.rows[0].update(code='H4', hits=[dict(view='front', code='H4', similarity=.90)])
        with TemporaryDirectory() as tmp, patch('reconstruction.read_view', return_value=(None, [], None)), \
                patch('scan_labels.inspect_labels') as inspect:
            folder = Path(tmp)
            (folder/'workspace.json').write_text('{}')
            for name in retry.POSES:
                (folder/f'{name}.npz').touch()
            inspect.side_effect = [[dict(hits=[dict(view=name, code='H4', similarity=.95)]),
                                    dict(hits=[]), dict(hits=[])] for name in retry.POSES]
            retry.merge_views(folder, self.rows, self.centers, Mock())
        self.assertEqual({h['view'] for h in self.rows[0]['hits']}, {'front','label_right','label_left'})
        self.assertEqual(self.rows[0]['code'], 'H4')

    def test_inline_scan_and_timeout(self):
        import scanning
        import reconstruction
        self.assertEqual(set(reconstruction.VIEWS), {'worktable','front','right','left','top'})
        order = ['front','right','label_right','top','left','label_left','return_front']
        for gap in (False, True):
            motion = Mock()
            motion.stop.is_set.return_value = False
            q = np.zeros(6)
            motion.feedback.at_rest.return_value = flange(q), q
            sample = (None, None, flange(q), q)
            calls = []
            motion.execute_checked.side_effect = calls.append
            routes = {name: [(q,q,name)] for name in ('label_right','top','label_left','return_front')}
            plans = {name: (q, name if name in ('right','left') else None) for name in order}
            right = [scanning.ImageFeedbackTimeout()]*2 if gap else [sample]*3
            with TemporaryDirectory() as tmp, patch.object(scanning, 'HERE', Path(tmp)), \
                    patch('scanning.verify_return'), patch('scanning.capture_worktable',return_value=sample), \
                    patch('scanning.capture',side_effect=[sample,sample,*right,sample,sample,*[sample]*3]), \
                    patch('scanning.save_view',side_effect=lambda folder,name,*a,**kw:calls.append('save '+name)), \
                    patch('scanning.wrist_transform',return_value=np.eye(4)),patch('time.sleep'), \
                    patch.object(retry,'recheck_routes') as recheck:
                scanning.scan(motion,Mock(),Mock(),plans,{},.4,routes=routes,ready=Mock())
            recheck.assert_called_once()
            saved_right = [] if gap else ['save '+n for n in retry.view_names('label_right')]
            self.assertEqual(calls, ['save worktable','save front','right','save right','label_right',
                                     *saved_right,'top','save top','left','save left','label_left',
                                     *['save '+n for n in retry.view_names('label_left')],'return_front'])

    def test_wrong_departure_pose_stops(self):
        motion = Mock()
        motion.stop.is_set.return_value = False
        q = np.zeros(6)
        motion.feedback.at_rest.return_value = flange(q), q+.02
        with patch.object(retry, 'capture_labels'), self.assertRaisesRegex(ValueError, '관절 자세 불일치'):
            retry.visit(None, 'label_right', motion, None, q, Mock())
        motion.execute_checked.assert_not_called()

    def test_capture_retries_only_transient_failures(self):
        from scanning import CameraTimeout
        motion = Mock()
        motion.stop.is_set.return_value = False
        q = np.deg2rad(retry.POSES['label_right'])
        sample = (None, None, flange(q), q)
        with patch('scanning.capture', side_effect=[CameraTimeout(), sample, CameraTimeout()]), \
                patch('scanning.save_view') as save, patch('scanning.wrist_transform', return_value=np.eye(4)):
            retry.capture_labels(None, 'label_right', motion, Mock(), q)
            save.assert_called_once()
        with patch('scanning.capture', side_effect=ValueError('자세 오류')), self.assertRaisesRegex(ValueError, '자세 오류'):
            retry.capture_labels(None, 'label_right', motion, Mock(), q)
        motion.execute_checked.assert_not_called()

    def test_image_gap_retries_with_new_timestamp(self):
        import scanning
        motion = Mock()
        motion.stop.is_set.return_value = False
        q = np.deg2rad(retry.POSES['label_right'])
        motion.node.get_clock.return_value.now.side_effect = [
            SimpleNamespace(nanoseconds=n) for n in (100, 200, 300)]
        camera = Mock()
        motion.feedback.slow_samples = 0
        def read(**kwargs):
            camera.stamp_ns = next(stamps)
            return np.zeros((2, 2, 3)), np.ones((2, 2))
        stamps = iter([101, 150, 201, 301])
        camera.read.side_effect = read
        gap = ValueError('No FR5 feedback near image: FR5 feedback queries exceeded the sampling window')
        motion.feedback.at_rest.side_effect = [gap, (flange(q), q), ValueError('Incomplete FR5 feedback around image')]
        with patch('scanning.time.monotonic', side_effect=[0, 0, 7, 7, 7, 8, 9, 9, 16]), \
                patch('scanning.time.sleep'), patch('scanning.save_view') as save, \
                patch('scanning.wrist_transform', return_value=np.eye(4)):
            retry.capture_labels(None, 'label_right', motion, camera, q)
        save.assert_called_once()
        self.assertEqual([c.args[0] for c in motion.feedback.at_rest.call_args_list], [101, 201, 301])
        motion.execute_checked.assert_not_called()
        camera.read.side_effect = None
        camera.read.return_value = (None, None)
        motion.feedback.at_rest.side_effect = ValueError('Flange moving: wait until stationary')
        with self.assertRaisesRegex(ValueError, 'moving'):
            scanning.capture(camera, motion.feedback, 100, q, motion.stop, label_view=True)

    def test_second_frame_fills_unknown_and_plurality_wins(self):
        def frame(*codes):
            return [dict(hits=[dict(code=c, similarity=.9)] if c else []) for c in codes]
        frames = [frame(None, None, 'F2'), frame(None, 'F5', 'F2'), frame(None, None, 'H4')]
        self.rows[0].update(code='N1', hits=[dict(code='N1', similarity=.91)])
        with TemporaryDirectory() as tmp, patch('reconstruction.read_view', return_value=(None, [], None)), \
                patch('scan_labels.inspect_labels', side_effect=frames):
            folder = Path(tmp)
            (folder/'workspace.json').write_text('{}')
            for name in retry.view_names('label_right'):
                (folder/f'{name}.npz').touch()
            retry.merge_views(folder, self.rows, self.centers, Mock())
        self.assertEqual([r['code'] for r in self.rows], ['N1', 'F5', 'F2'])

    def test_both_poses_and_height_guard(self):
        for name, angles in retry.POSES.items():
            q = np.deg2rad(angles)
            self.assertEqual(flange(q)[1, 3] < 0, name == 'label_right')
            point = SimpleNamespace(positions=q)
            tr = SimpleNamespace(joint_trajectory=SimpleNamespace(joint_names=JOINTS, points=[point, point]),
                                 multi_dof_joint_trajectory=SimpleNamespace(points=[]))
            from label_clearance import LabelScene
            obj = SimpleNamespace(pixels=[0])
            scene = LabelScene(np.array([[.6, 0., .2]]), [obj], [0., 0., 0.])
            self.assertGreater(retry.checked_path(tr, q, q, scene)[2], 45.)
            pose = flange(q)
            hit = pose[:3, 3] + pose[:3, :3] @ scene.vertices[0]/1000
            obstacle = LabelScene(hit[None], [obj], [0., 0., 0.])
            with self.assertRaisesRegex(ValueError, '여유 부족'):
                retry.checked_path(tr, q, q, obstacle)

    def test_failed_return_replans_both_legs_before_display(self):
        motion = Mock()
        motion.stop.is_set.return_value = False
        finish = np.ones(6)
        front = np.zeros(6)
        target = np.deg2rad(retry.POSES['label_left'])
        via = target + .01
        def leg(a, b, name):
            return (a, b, name)
        minima = np.array([151., 162., 50.])
        plans = [([leg(front, target, 'discard')], minima), ValueError('blocked'),
                 ([leg(front, via, 'a'), leg(via, target, 'b')], minima),
                 ([leg(target, via, 'c'), leg(via, finish, 'd')], minima)]
        with patch.object(retry, 'POSES', {'label_left': retry.POSES['label_left']}), \
                patch('scanning.inverse_kinematics', return_value=via), \
                patch('pick_one.pose_check'), patch.object(retry, 'plan_route', side_effect=plans) as plan:
            goal, incoming, outgoing = retry.preview_route(motion,Mock(),'label_left',front,finish,Mock(),slow=True)
        self.assertTrue(all(c.kwargs['slow'] for c in plan.call_args_list))
        np.testing.assert_allclose(goal, target)
        self.assertEqual([tr for _,_,tr in incoming+outgoing], list('abcd'))
        np.testing.assert_equal(outgoing[-1][1], finish)
        motion.execute_checked.assert_not_called()

    def test_blocked_saved_return_prevents_departure(self):
        routes = {'label_left': [(None, None, 'out')], 'return_front': [(None, None,'back')]}
        with patch.object(retry, 'saved_scene'), patch.object(retry, 'checked_path',
                side_effect=[None, ValueError('blocked')]), self.assertRaisesRegex(ValueError, 'blocked'):
            retry.recheck_routes(None, {}, routes, Mock())

    def test_stop_prevents_fallback(self):
        motion = Mock()
        motion.stop.is_set.return_value = True
        with self.assertRaisesRegex(ValueError, '중단 요청'):
            retry.preview_route(motion, Mock(), 'label_right', np.zeros(6), np.ones(6), Mock())
        motion.plan.call_async.assert_not_called()
