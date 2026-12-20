"""Synthetic worktable RGB-D frames and offline bottom-view planning."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

import bottom_label as bottom


class BottomTest(TestCase):
    def setUp(self):
        self.motion = Mock()
        self.motion.stop.is_set.return_value = False
        self.motion.node.get_clock.return_value.now.return_value.nanoseconds = 10
        self.config = dict(camera=dict(shape=[120, 120], k=[500., 0., 60., 0., 500., 60., 0., 0., 1.],
                                       d=[0.]*5, transform=np.eye(4).tolist()))
        self.face = np.array([[-40., -40., 500.], [-40., 40., 500.],
                              [40., 40., 500.], [40., -40., 500.]])
        y, x = np.indices((120, 120))
        rays = np.stack(((x-60)/500, (y-60)/500, np.ones_like(x)), -1)
        self.camera = SimpleNamespace(origin=np.zeros(3), rays=rays, read=self.read)
        self.depth = .5
        self.hit = SimpleNamespace(label_id='F2', similarity=.96,
                                   quad=np.float32([[40,40],[80,40],[80,80],[40,80]]))

    def read(self, after_ns):
        self.camera.stamp_ns = after_ns
        return np.zeros((120,120,3), np.uint8), np.full((120,120), self.depth)

    def inspect(self, frames, **options):
        model = Mock()
        model.detect.side_effect = frames
        return bottom.inspect(self.motion, self.camera, model, self.config, self.face, Mock(), **options)

    def test_only_unidentified_and_persist_evidence(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder/'labels.json'
            rows = [dict(id=i, code=c, hits=[]) for i,c in enumerate(('F5','unknown','conflict'), 1)]
            path.write_text(json.dumps(dict(objects=rows)))
            self.assertEqual(bottom.pending(folder, [1,2,3]), {2})
            result = self.inspect([[self.hit]]*8)
            bottom.record(folder, 2, result)
            saved = json.loads(path.read_text())['objects']
            self.assertEqual([r['code'] for r in saved], ['F5','F2','conflict'])
            self.assertEqual(saved[1]['hits'][0]['detected_frames'], 8)
            self.assertTrue(saved[1]['hits'][0]['bottom'])
            self.assertFalse(bottom.pending(folder, [1,2,3]))

    def test_bare_face_only_becomes_normal_after_inspection(self):
        import sort_transfer as sort
        from packing import priority
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            path = folder/'labels.json'
            path.write_text(json.dumps(dict(objects=[dict(id=1, code='unknown', hits=[])])))
            self.assertEqual(bottom.pending(folder, [1]), {1})
            result = self.inspect([[]]*8)
            self.assertEqual(result['code'], 'N0')
            self.assertEqual(result['bare_frames'], 8)
            bottom.record(folder, 1, result)
            self.assertEqual(sort.labels(folder, [1]), ([1], {1:'N0'}))
            self.assertEqual(sort.destination('N0'), sort.BOX)
            self.assertEqual(priority(result), priority(dict(code='N1')))
            self.assertFalse(bottom.pending(folder, [1]))

    def test_no_valid_detection_is_normal_even_without_depth(self):
        self.assertEqual(self.inspect([[]]*8, allow_unlabeled=False)['code'], 'unknown')
        self.depth = 0.
        result = self.inspect([[]]*8)
        self.assertEqual(result['code'], 'N0')
        self.assertEqual(result['bare_frames'], 0)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'labels.json'
            path.write_text(json.dumps(dict(objects=[dict(id=2, code='unknown')])))
            bottom.record(path.parent, 2, result)
            row = json.loads(path.read_text())['objects'][0]
            import sort_transfer as sort
            self.assertEqual(row['code'], 'N0')
            self.assertEqual(sort.labels(path.parent, [2]), ([2], {2:'N0'}))

    def test_no_image_is_not_an_inspection(self):
        with patch.object(bottom.time, 'monotonic', side_effect=[0., 4.]):
            self.assertEqual(self.inspect([])['code'], 'unknown')

    def test_background_and_neighbor_rejected(self):
        self.depth = .65
        self.assertEqual(self.inspect([[self.hit]]*8)['code'], 'N0')
        self.depth = .5
        self.hit.quad += 35
        self.assertEqual(self.inspect([[self.hit]]*8)['code'], 'N0')

    def test_one_frame_and_conflict(self):
        self.assertEqual(self.inspect([[self.hit, self.hit]] + [[]]*7)['code'], 'unknown')
        other = SimpleNamespace(label_id='N3', similarity=.9, quad=self.hit.quad)
        self.assertEqual(self.inspect([[self.hit], [other]]*4)['code'], 'conflict')
        vote = self.inspect([[self.hit]]*5 + [[other,other]]*3)
        self.assertEqual(vote['code'], 'F2')
        self.assertEqual([h['detected_frames'] for h in vote['hits']], [5,3])

    def test_sorting_unknown_defaults_to_normal_after_bottom_inspection(self):
        import sort_transfer as sort
        from packing import priority
        for frames in (0, 8):
            raw = dict(code='unknown', hits=[], frames=frames)
            result = bottom.sorting_result('unknown', raw)
            self.assertEqual(raw['code'], 'unknown')
            self.assertEqual(result['code'], 'N0')
            self.assertIs(bottom.sorting_result('conflict', raw), raw)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/'labels.json'
                path.write_text(json.dumps(dict(objects=[dict(id=1,code='unknown',hits=[])])))
                bottom.record(path.parent, 1, result)
                self.assertEqual(sort.labels(path.parent,[1]), ([1],{1:'N0'}))
                self.assertFalse(bottom.pending(path.parent,[1]))
                self.assertTrue(json.loads(path.read_text())['objects'][0]['assumed_normal'])
        for code in ('N1','N2','N3','N4','N5','H3','F2','conflict'):
            raw = dict(code=code)
            self.assertIs(bottom.sorting_result('unknown',raw),raw)
            if code.startswith('N'):
                self.assertEqual(priority(raw),priority(result))
                self.assertEqual(sort.destination(code),sort.BOX)

    def test_stop(self):
        self.motion.stop.is_set.return_value = True
        with self.assertRaisesRegex(ValueError, '중단'):
            self.inspect([])

    def test_out_of_frame(self):
        with self.assertRaisesRegex(ValueError, '시야 밖'):
            bottom.projected(self.face + [100., 0., 0.], self.config['camera'])


class TurnClearanceTest(TestCase):
    def test_stack_columns_and_corner_distance(self):
        box = np.array([[0., 0., 160.], [50., 60., 200.]])
        gap = bottom.turn_gap_mm
        self.assertEqual(gap(box, np.empty((0, 3))), np.inf)
        self.assertEqual(gap(box, np.array([[20, 40, 147]])), 13)
        self.assertEqual(gap(box, np.array([[55, 72, 171]])), 13)
        self.assertEqual(gap(box, np.array([[20, 40, 300]])), 0)
        self.assertEqual(gap(box, np.array([[53, 64, 148]])), 13)

    def test_turn_checks_intermediate_pose_and_return(self):
        from types import SimpleNamespace as Obj
        def leg(name, *xs):
            jt = Obj(joint_names=bottom.JOINTS,
                     points=[Obj(positions=[x, 0, 0, 0, 0, 0]) for x in xs])
            return name, None, .3, Obj(joint_trajectory=jt, multi_dof_joint_trajectory=Obj(points=[]))

        def pose(q):
            p = np.eye(4)
            p[:3, 3] = [q[0]*5, 0, .16]
            return p

        load = np.array([[0.,0.,40.], [0.,20.,40.], [20.,20.,40.], [20.,0.,40.]])
        route = [leg('상승', 0), leg('제시', 0, .032), leg('복원', .032, 0), leg('하강', 0)]
        def check(x, z):
            obstacles = np.array([[500., 500., 300.], [x, 10., z]])
            bottom.verify(route, np.eye(4), np.zeros(3), load, obstacles)

        with patch.object(bottom, 'flange', side_effect=pose), patch.object(
                bottom, 'clearance', return_value=(100., 100.)):
            check(90., 147.)
            with self.assertRaisesRegex(ValueError, '제시.*12.00 mm'):
                check(90., 148.)
            route[2] = leg('복원', .032, .048, 0)
            with self.assertRaisesRegex(ValueError, '복원'):
                check(250., 180.)
