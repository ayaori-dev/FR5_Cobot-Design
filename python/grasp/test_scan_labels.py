"""Offline tests for stationary label assignment and live annotations."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from scan_labels import annotate, inspect_labels, owner, verdict


def detection(code):
    return SimpleNamespace(label_id=code, group='NHF'.index(code[0]), similarity=.94,
                           quad=np.float32([[10, 30], [30, 30], [30, 50], [10, 50]]))


class LabelTest(unittest.TestCase):
    def test_wrist_skewed_sticker_and_touching_background(self):
        import cv2
        from camera_live.label_camera import candidate_quads
        frame = np.zeros((180, 220, 3), np.uint8)
        corners = np.int32([[32, 49], [115, 39], [160, 81], [75, 95]])
        frame[90:, 65:122] = 155
        cv2.fillConvexPoly(frame, corners, (225, 225, 225))
        candidates = candidate_quads(frame, 17, wrist=True)
        self.assertTrue(any(all(np.min(np.linalg.norm(q-p, axis=1)) < 2 for p in corners)
                            for q in candidates))

    def test_conflict_and_missing(self):
        self.assertEqual(verdict([]), 'unknown')
        self.assertEqual(verdict([dict(code='F3')]*2), 'F3')
        self.assertEqual(verdict([dict(code='N1'), dict(code='H1')]), 'conflict')

    def test_vote_by_frame_not_thumbnail_or_duplicate_detection(self):
        model = Mock()
        model.detect.side_effect = [[detection('H1')]*3, [detection('F2')], [detection('F2')]]
        rgb = np.zeros((64,64,3),np.uint8)
        obj = SimpleNamespace(pixels=np.s_[30:51,10:31])
        frames = {name:(None,{0:obj},rgb) for name in ('front','left','right')}
        row, = inspect_labels(frames,[np.zeros(3)],model)
        self.assertEqual(row['code'],'F2')
        self.assertEqual(len(row['hits']),3)
        row['hits'].append(dict(code='N2',detected_frames=3))
        self.assertEqual(verdict(row['hits']),'N2')
        row['hits'].append(dict(code='F2'))
        self.assertEqual(verdict(row['hits']),'conflict')

    def test_ambiguous_segment_or_background(self):
        hit = detection('N1')
        ids = np.zeros((64, 64), np.int32)
        self.assertIsNone(owner(hit, ids))
        ids[:, :26] = 1
        ids[:, 26:] = 2
        self.assertIsNone(owner(hit, ids))
        ids.fill(3)
        self.assertEqual(owner(hit, ids), 3)

    def test_different_camera_order(self):
        model = Mock()
        model.detect.side_effect = [[detection('N1')], [], [detection('F4')]]
        rgb = np.zeros((64, 64, 3), np.uint8)
        obj = SimpleNamespace(pixels=np.s_[30:51, 10:31])
        frames = {'worktable': (None, {0: obj}, rgb),
                  'right': (None, {}, rgb), 'front': (None, {1: obj}, rgb)}
        cloud = SimpleNamespace(get_center=lambda: np.ones(3))
        rows = inspect_labels(frames, [cloud]*3, model)
        self.assertEqual([r['code'] for r in rows], ['N1', 'F4', 'unknown'])
        self.assertEqual(rows[1]['hits'][0]['view'], 'front')
        self.assertEqual(model.detect.call_args.kwargs, {'wrist': True})
        self.assertTrue(rows[1]['hits'][0]['jpeg'])
        self.assertFalse(rgb.any())

    def test_white_top_weak_h5_does_not_decide_destination(self):
        model = Mock()
        hit = detection('H5')
        hit.similarity = .7002
        model.detect.return_value = [hit]
        rgb = np.full((64, 64, 3), 220, np.uint8)
        obj = SimpleNamespace(pixels=np.s_[30:51, 10:31])
        for view in ('top', 'label_left', 'worktable'):
            row, = inspect_labels({view: (None, {0: obj}, rgb)}, [np.zeros(3)], model)
            self.assertEqual((row['code'], row['hits']), ('unknown', []))
        hit.similarity = .94
        row, = inspect_labels({'top': (None, {0: obj}, rgb)}, [np.zeros(3)], model)
        self.assertEqual(row['code'], 'H5')

    def test_live_boxes_do_not_carry_over(self):
        blank = np.zeros((100, 180, 3), np.uint8)
        for label in ('N1', 'H4', 'F5'):
            result = annotate(blank.copy(), [detection(label)])
            self.assertTrue(result[30, 10].any())
        self.assertFalse(annotate(blank.copy(), []).any())

    def test_intermittent_hit_from_earlier_frames_survives(self):
        model = Mock()
        model.detect.side_effect = [hits for i in range(15) for hits in
                                    ([detection('N5')] if i in (2, 6) else [], [])]
        rgb = np.zeros((64, 64, 3), np.uint8)
        obj = SimpleNamespace(pixels=np.s_[30:51, 10:31])
        cloud = SimpleNamespace(get_center=lambda: np.ones(3))
        rows = inspect_labels({'worktable': (None, {0: obj}, rgb)}, [cloud], model, [rgb]*14)
        self.assertEqual(rows[0]['code'], 'N5')
        hit, = rows[0]['hits']
        self.assertEqual((hit['detected_frames'], hit['total_frames']), (2, 15))

    def test_secondary_pass_coordinates_and_duplicates(self):
        from scan_labels import worktable_hits
        from camera_live.label_camera import Detection
        original = detection('N5')
        quad = original.quad.copy()
        quad[:, 1] = quad[:, 1]*2+.5
        enlarged = Detection('N5', 0, quad, .88)
        bgr = np.zeros((64, 64, 3), np.uint8)
        model = Mock()
        model.detect.side_effect = [[], [enlarged], [original], [enlarged]]
        hit, = worktable_hits(model, bgr)
        np.testing.assert_allclose(hit.quad, original.quad)
        self.assertEqual(len(worktable_hits(model, bgr)), 1)
