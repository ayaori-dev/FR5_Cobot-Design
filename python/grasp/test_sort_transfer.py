"""Offline tests for EXECUTE routing. No hardware or ROS node."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import sort_transfer as s


class SortTest(unittest.TestCase):
    def test_box_direct_release_and_preview_with_and_without_inspection(self):
        empty = np.empty((0,3))
        scene = s.Area(dict(plane=[0.,0.,0.], vertices_m=[[0.,0.,0.]]), empty)
        payload = np.array([[x,y,z] for x in (480.,520.) for y in (-20.,20.) for z in (5.,65.)])
        grasp = np.eye(4)
        grasp[:3,3] = [.5,0.,.25]
        move = np.eye(4)
        move[:3,3] = [-.2,.4,.01]

        def trajectory():
            return SimpleNamespace(joint_trajectory=SimpleNamespace(joint_names=list(s.JOINTS),points=[]))

        def plan(*args, **kwargs):
            return trajectory(), np.zeros(6)

        for inspection in (False, True):
            for blocked in (False, True, "link", "fallback", "partial"):
                with self.subTest(inspection=inspection, blocked=blocked):
                    legs = [('source',s.shifted(grasp,z),jaw,trajectory())
                            for z,jaw in ((.1,0.),(0.,0.),(.05,.4))]
                    extra = [('inspect',s.shifted(grasp,.2),.4,trajectory())]*4 if inspection else []
                    prefix = 6 if inspection else 3
                    display = SimpleNamespace(trajectory=list(range(10)))
                    def retry_plan(*args, **kwargs):
                        if blocked == "partial" and not kwargs.get("fine"):
                            raise s.PartialPathError("직선 경로 실패 0.961")
                        return plan(*args, **kwargs)
                    def verify(leg, *args):
                        if blocked == 'fallback' and leg[0] == '다음 물체 상공 직행':
                            raise ValueError('간섭')
                        if blocked is True and leg[0] == '적재함 상공 직행':
                            raise ValueError('이송 중 물체 높이 부족')
                    with patch.object(s,'endpoint',return_value=np.zeros(6)), patch.object(
                            s,'plan_leg',side_effect=retry_plan), patch.object(s,'pose_check'), patch.object(
                            s,'flange'), patch.object(s,'verify_transfer',side_effect=verify) as checked, patch.object(
                            s,'check_closure') as closure, patch.object(s,'animate_jaw') as animate:
                        route = s.build_route(Mock(),s.BOX,scene,np.zeros(3),payload,empty,
                                              np.zeros(6),grasp,display,legs,extra,move,
                                              next_pick=(np.zeros(6),grasp) if blocked in ('link','fallback') else None)
                    closure.assert_called_once()
                    animate.assert_called_once()
                    self.assertEqual(sum(call.args[1] == 3 for call in checked.call_args_list), 1)
                    labels = [leg[0] for leg in route.legs]
                    self.assertEqual('이송 경유' in labels, blocked is True)
                    self.assertEqual('적재함 상공 직행' in labels, blocked is not True)
                    self.assertEqual(labels[route.release:route.release+2], ['배치 하강','개방 후 후퇴'])
                    self.assertEqual(len(route.display.trajectory),prefix+len(labels))
                    self.assertEqual(labels[-1],'다음 물체 상공 직행' if blocked=='link' else '정면 복귀')
                    self.assertEqual(route.arrival is not None, blocked=='link')
                    self.assertEqual(len(display.trajectory),10)

    def test_buffer_round_trip_from_next_overhead(self):
        obj = s.Sorter.__new__(s.Sorter)
        obj.entry = np.ones(6), np.eye(4)
        q = np.full(6, 2.)
        motion = Mock()
        motion.stop.is_set.return_value = False
        motion.measured.side_effect = [obj.entry[0], q]
        fixed = Mock(signature={})
        with patch('buffer_area.viewpoint',return_value=(np.eye(4),q)), patch.object(
                Path,'read_text',return_value='{}'), patch('front_return.plan_home',
                return_value=(Mock(),Mock())) as plan, patch.object(s,'approve'), patch.object(
                s,'opening',return_value=100), patch.object(s,'gripper_state',return_value=1), patch.object(
                s,'wait_arrival'), patch.object(s,'observe_buffer'), patch('time.sleep'):
            s.survey(motion,Mock(),None,None,fixed,{'camera':{}},None,np.zeros(6),np.eye(4),
                     connection=(obj,None,None))
        self.assertEqual(motion.execute_checked.call_count,2)
        np.testing.assert_equal(plan.call_args_list[0].args[4],obj.entry[0])
        np.testing.assert_equal(plan.call_args_list[1].args[5],obj.entry[0])

    def test_floor_inspection_checks_both_legs_before_moving(self):
        start, q = np.ones(6), np.full(6, 2.)
        motion = Mock()
        motion.stop.is_set.return_value = False
        motion.measured.side_effect = [start, q]
        sorter = Mock(entry=(start,np.eye(4)),motion=motion,config={'camera':{}})
        sorter.fixed.signature = {}
        area = s.Area(dict(plane=[0,0,0]), np.array([[0.,0,0]]))
        with patch.object(s,'roof_view',return_value=np.eye(4)), patch.object(
                s,'plan_leg',return_value=(None,q)), patch.object(s,'flange',return_value=np.eye(4)), patch(
                'front_return.plan_home',side_effect=[(Mock(),Mock()),ValueError('blocked')]) as plan, patch.object(
                s,'sampled_poses',return_value=[np.eye(4)]), patch.object(s.collision,'check_pose'), patch.object(
                s,'clearance',return_value=(100,100)), patch.object(s,'approve'), patch.object(
                s,'opening',return_value=100), patch.object(s,'gripper_state',return_value=1), patch.object(
                s,'wait_arrival'), patch.object(s,'wrist_roof') as capture, patch('time.sleep'):
            self.assertIsNone(s.survey_floor(sorter,Mock(),None,area,[0,0],()))
            motion.execute_checked.assert_not_called()
            capture.assert_not_called()
            plan.side_effect = None
            plan.return_value = (Mock(),Mock())
            self.assertIs(s.survey_floor(sorter,Mock(),None,area,[0,0],()),capture.return_value)
            capture.assert_called_once()
            self.assertEqual(motion.execute_checked.call_count,2)

    def test_direct_path_must_clear_unobserved_buffer(self):
        direct, fallback = Mock(legs=[]), Mock(legs=[])
        with patch.object(s, '_plan_route', side_effect=[direct, fallback]), patch.object(
                s.bottom_label, 'support', return_value=np.zeros((4,3))), patch.object(
                s, 'check_buffer_bypass', side_effect=[s.BufferSurveyNeeded('근접'),None]) as check:
            result = s.build_route(None,s.BOX,None,None,np.zeros((4,3)),None,None,None,None,
                                   [(None,np.eye(4))]*3,[],None,bypass=True,buffer_region=np.eye(2))
        self.assertIs(result, fallback)
        self.assertEqual(check.call_count,2)

    def test_cruise_height_uses_segment_not_entire_scene(self):
        path = np.array([[0.,0.], [0.,0.], [500.,0.]])
        points = np.array([[250.,400.,380.], [250.,49.,120.], [0.,0.,50.]])
        self.assertEqual(s.corridor_height(points,path,40.),120.)
        self.assertEqual(s.corridor_height(points[:1],path,40.),0.)
        self.assertEqual(s.corridor_height(points[:0],path,40.),0.)

    def verify_segment(self, stage, points):
        def pose(joints):
            m = np.eye(4)
            m[:3,3] = [joints[0],0.,.2]
            return m
        samples = [SimpleNamespace(positions=[x]+[0.]*(len(s.JOINTS)-1)) for x in (0.,.2)]
        tr = SimpleNamespace(joint_trajectory=SimpleNamespace(joint_names=s.JOINTS,points=samples))
        piece = np.array([[-10.,-10.,-100.],[10.,10.,0.]])
        load = np.array([[-25.,-25.,50.],[25.,25.,90.]])
        with patch.object(s,'parts',return_value=[piece]), patch.object(s,'flange',side_effect=pose):
            s.verify_transfer(('경로',pose([.2]),0.,tr),stage,pose([0.]),load,
                              np.zeros(3),np.zeros(3),np.array(points),0.,load)

    def test_high_stack_outside_path_and_obstacle_at_midpoint(self):
        for stage in (1,2,5,6,7):
            with self.subTest(stage=stage):
                self.verify_segment(stage,[[100.,400.,380.]])
                with self.assertRaisesRegex(ValueError,'높이 부족|후퇴 여유 부족'):
                    self.verify_segment(stage,[[100.,0.,380.]])

    def test_post_release_margin_and_collision(self):
        self.verify_segment(5,[[0.,0.,90.]])
        with self.assertRaisesRegex(ValueError,'그리퍼 간섭'):
            self.verify_segment(5,[[0.,0.,91.]])
        with self.assertRaisesRegex(ValueError,'높이 부족'):
            self.verify_segment(1,[[100.,30.,45.]])

    def test_order(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'labels.json'
            rows = [dict(id=i, code=c, hits=[dict(code=c, similarity=.95, view='top')]) for i, c in enumerate(('H3', 'unknown', 'F1', 'conflict'), 1)]
            path.write_text(json.dumps(dict(objects=rows)))
            order, _ = s.labels(path.parent, [3, 4, 2, 1])
            self.assertEqual(order, [4, 2, 3, 1])
            with self.assertRaises(ValueError):
                s.labels(path.parent, [1, 2])
            with self.assertRaises(ValueError):
                s.destination('X1')
            rows[0]['hits'][0]['similarity'] = .7002
            path.write_text(json.dumps(dict(objects=rows)))
            with self.assertRaisesRegex(ValueError, '라벨 근거 부족'):
                s.labels(path.parent, order)

    def test_execution_checks_winning_code_against_saved_votes(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'labels.json'
            hits = [dict(view='worktable',code='H1',detected_frames=3,similarity=.86),
                    dict(view='left',code='F4',similarity=.99)]
            for code in ('H1','F4'):
                path.write_text(json.dumps(dict(objects=[dict(id=1,code=code,hits=hits)])))
                if code == 'H1':
                    self.assertEqual(s.labels(path.parent,[1]),([1],{1:'H1'}))
                else:
                    with self.assertRaisesRegex(ValueError,'라벨 근거 부족'):
                        s.labels(path.parent,[1])

    def test_inspection_and_continue(self):
        obj = s.Sorter.__new__(s.Sorter)
        obj.codes = {1:'unknown', 2:'conflict', 3:'unknown', 4:'H1', 5:'F4', 6:'N3'}
        obj.pub, obj.confirm = Mock(), Mock(return_value='A')
        obj.start = obj.front = obj.box_config = obj.box = obj.motion = None
        obj.fixed = obj.config = obj.wrist = obj.buffer = None
        obj.reserved = {s.BUFFER:[], s.BOX:[]}
        empty = np.empty((0, 3))
        def plan(planner, name, *args):
            return SimpleNamespace(name=name, placed=np.ones((1, 3)), display=name)
        with patch.object(s, 'observe', return_value=empty), \
                patch.object(s, 'survey', return_value=s.Area({}, empty)), \
                patch.object(s, 'plan_transfer', side_effect=plan), patch.object(s, 'deliver') as deliver:
            for i, result in enumerate(('conflict', None, 'F2', None, None, None), 1):
                dispatch = obj.prepare(i, None, None, None, None, empty, 'original', [], [1] if result else [])
                self.assertEqual(dispatch(dict(code=result) if result else None, 63), i > 1)
            self.assertEqual([c.args[0].name for c in deliver.call_args_list], [s.BUFFER, s.BUFFER, s.BOX, s.BUFFER, s.BOX])
            self.assertEqual([len(v) for v in obj.reserved.values()], [3, 2])
            self.assertEqual(obj.confirm.call_count, 10)
            obj.confirm.return_value = ''
            with self.assertRaisesRegex(ValueError, '취소'):
                obj.prepare(4, None, None, None, None, empty, None, [], [])
            self.assertEqual(deliver.call_count, 5)

    def test_occupied_area_and_height(self):
        area = s.Area(dict(plane=[0, 0, .05], vertices_m=[
            [.4, .3, .05], [.6, .3, .05], [.6, .55, .05], [.4, .55, .05]]), np.empty((0, 3)))
        payload = np.array([[650+x, y, 0] for x in (-22, 22) for y in (-22, 22)])
        move = next(s.placements(payload, np.zeros(3), area))
        placed = payload @ move[:3,:3].T + move[:3,3]*1000
        np.testing.assert_allclose(placed[:, 2], 51.5)
        area.obstacles = placed
        second = next(s.placements(payload, np.zeros(3), area))
        self.assertFalse(np.allclose(second, move))
        area.obstacles = np.mgrid[400:601:15,300:551:15,0:1].reshape(3, -1).T
        self.assertEqual(list(s.placements(payload, np.zeros(3), area)), [])

    def test_floor_detection(self):
        y, x = np.indices((32, 32))
        camera = SimpleNamespace(origin=np.array([0, 0, 1]), signature={},
                                 rays=np.dstack((x*.01, y*.01, -np.ones_like(x))))
        config = dict(camera={}, plane=[0, 0, 0],
                      vertices_m=[[0,0,0],[.31,0,0],[.31,.31,0],[0,.31,0]], corners=[[0,0],[31,0],[31,31],[0,31]])
        z = np.ones_like(x, dtype=float)
        z[10:15, 10:15] = .9
        z[20:25, 20:25] = 0
        points = s.recover_floor(camera, z, config)
        pickup = s.recover_floor(camera,z,config,repick=True)
        self.assertEqual(len(points)-len(pickup),25)
        self.assertEqual(np.count_nonzero(pickup[:,2]>90),25)
        self.assertEqual(np.count_nonzero(pickup[:,0]>=200),25)
        self.assertAlmostEqual(max(points[:, 2]), 100)
        self.assertTrue(np.any(points[:, 0] >= 200))
        with self.assertRaisesRegex(s.FloorMeasurementError, '바닥 관측 부족'):
            s.recover_floor(camera, z*0, config)
        with self.assertRaisesRegex(s.FloorMeasurementError, '바닥 높이 불일치'):
            s.recover_floor(camera, z*0 + .994, config)

    def test_buffer_only_corrects_repeatable_low_floor(self):
        y, x = np.indices((32, 32))
        camera = SimpleNamespace(origin=np.array([0., 0., 1.]), signature={}, stamp_ns=100,
                                 rays=np.dstack((x*.01, y*.01, -np.ones_like(x))))
        config = dict(camera={}, plane=[0, 0, 0],
                      vertices_m=[[0,0,0],[.31,0,0],[.31,.31,0],[0,.31,0]], corners=[[0,0],[31,0],[31,31],[0,31]])
        motion = Mock()
        motion.stop.is_set.return_value = False
        z = np.full(x.shape, 1.0054)
        z[10:15, 10:15] -= .054
        z[20:25, 20:25] = 0
        with patch('buffer_area.check_pose') as pose, patch.object(s, 'read_depth', side_effect=[z,z]):
            points = s.observe_buffer(camera, config, motion, None)
            self.assertEqual(pose.call_count, 2)
            self.assertEqual(len(points), 75)
            self.assertAlmostEqual(points[:,2].max(), 54)
            self.assertEqual(config['plane'], [0,0,0])
        for other in (z+.002, z-.011, z+.003, z + (x<16)*.006):
            with patch('buffer_area.check_pose'), patch.object(s, 'read_depth', side_effect=[z,other]):
                with self.assertRaises(s.FloorMeasurementError):
                    s.observe_buffer(camera, config, motion, None)
        motion.execute_checked.assert_not_called()

    def test_buffer_floor_single_retry(self):
        motion = Mock()
        motion.stop.is_set.return_value = False
        bad = s.FloorMeasurementError('바닥 관측 부족')
        with patch.object(s, 'observe', side_effect=[bad, 'points', bad, bad]) as read:
            self.assertEqual(s.observe_buffer(None, {}, motion, None), 'points')
            with self.assertRaisesRegex(s.FloorMeasurementError, '버퍼 바닥 관측 부족'):
                s.observe_buffer(None, {}, motion, None)
            self.assertEqual(read.call_count, 4)
        motion.execute_checked.assert_not_called()

    def test_buffer_retry_discards_frames_from_failed_pose(self):
        motion = Mock()
        motion.stop.is_set.return_value = False
        frames = []
        samples = iter(['old', 'new'])

        def capture(*args, frames, **kwargs):
            frames.append(next(samples))
            if frames == ['old']:
                raise ValueError('No FR5 feedback near image: No matching timestamp')
            return 'points'

        with patch.object(s, 'observe', side_effect=capture):
            self.assertEqual(s.observe_buffer(None, {}, motion, frames), 'points')
        self.assertEqual(frames, ['new'])
        motion.execute_checked.assert_not_called()

    def test_arrival_and_release_feedback_retry_without_repeating_commands(self):
        motion = Mock()
        motion.stop.is_set.return_value = False
        gap = ValueError('Incomplete FR5 feedback around image')
        pose = np.eye(4)
        motion.feedback.at_rest.side_effect = [gap, (pose, None), gap, (pose, None)]
        route = s.Route('test', [('step', pose, 0., 7)], None, None, None, None, release=0)
        with patch.object(s, 'check_held') as held, patch('time.sleep'), \
                patch.object(s, 'grip') as release, patch.object(s, 'check_closure'):
            s.deliver(route, motion, None, 75)
        self.assertGreaterEqual(held.call_count, 4)
        motion.execute_checked.assert_called_once_with(7)
        release.assert_called_once_with(None)
        self.assertEqual(motion.feedback.at_rest.call_count, 4)

    def test_large_cylinder_slows_through_release_only(self):
        from moveit_msgs.msg import RobotTrajectory
        from trajectory_msgs.msg import JointTrajectoryPoint
        motion = Mock()
        motion.stop.is_set.return_value = False
        motion.feedback.at_rest.return_value = np.eye(4), None
        tr = RobotTrajectory()
        point = JointTrajectoryPoint()
        point.time_from_start.nanosec = 650000000
        tr.joint_trajectory.points = [point]
        route = s.Route('test', [('step', np.eye(4), 0., tr)]*5, None, None, None, None)
        with patch.object(s, 'wait_arrival'), patch.object(s, 'check_held'), patch('time.sleep'), \
                patch.object(s, 'grip'), patch.object(s, 'check_closure'), \
                patch.object(s, 'opening', return_value=100), patch.object(s, 'gripper_state', return_value=1):
            s.deliver(route, motion, None, 75, spec=dict(shape='CYL', size_mm=[72, 110]))
        times = [c.args[0].joint_trajectory.points[-1].time_from_start
                 for c in motion.execute_checked.call_args_list]
        self.assertEqual([t.sec*10**9+t.nanosec for t in times], [10**9]*4+[650000000])

    def test_release_only_after_verified_arrival(self):
        motion = Mock()
        motion.stop.is_set.return_value = False
        motion.feedback.at_rest.return_value = np.eye(4), None
        route = s.Route('test', [('step', np.eye(4), 0., i) for i in range(5)], None, None, None, None)
        with patch.object(s, 'wait_arrival'), patch.object(s, 'check_held'), patch('time.sleep'), \
                patch.object(s, 'grip') as release, patch.object(s, 'check_closure') as closure, \
                patch.object(s, 'opening', return_value=100), patch.object(s, 'gripper_state', return_value=1):
            closure.side_effect = ValueError('blocked')
            with self.assertRaisesRegex(ValueError, 'blocked'):
                s.deliver(route, motion, None, 75)
            release.assert_not_called()
            closure.side_effect = None
            s.deliver(route, motion, None, 75)
            release.assert_called_once_with(None)
            self.assertEqual(motion.execute_checked.call_args.args[0], 4)



class BufferVisitTest(unittest.TestCase):
    def prepare(self, code, *, blocked=False, cached=False, initial=False, zones=None):
        from project_run import Project
        job = Project.__new__(Project)
        job.solids = Mock(return_value=())
        if zones is None:
            zones = [] if initial else [s.BUFFER]
        job.rows = [dict(zone=zone) for zone in zones]
        job.data = dict(count=len(zones), scans=['previous'] if len(zones) >= 3 else [])
        job.configs = {s.BUFFER:{}}
        job.items = {1:dict(code=code)}
        job.preview,job.begin,job.verify_scene = Mock(),Mock(),Mock()
        empty = np.empty((0,3))
        scene = s.Area({},empty)
        job.box_scene = Mock(return_value=scene)
        sorter = Mock(buffer=scene if cached else None,box_config={})
        sorter.motion.stop.is_set.return_value = False
        def plan(item,planner,zone,*args,**kw):
            if blocked and kw.get('bypass'):
                raise s.BufferSurveyNeeded('경로 근접')
            return Mock(),dict(zone=zone)
        job.plan = Mock(side_effect=plan)
        with patch.object(s,'survey',return_value=scene) as survey, \
             patch.object(s,'observe',return_value=empty), patch.object(s,'approve'), \
             patch('tilt_execute.recheck'), patch('bottom_label.verify'):
            job.prepare(sorter,1,None,None,None,empty,empty,None,[None,('leg',None)],
                        [1] if code=='unknown' else [],60)
            return survey.call_count,job.plan.call_args_list

    def test_visible_conflicting_labels_do_not_trigger_bottom_inspection(self):
        _, plans = self.prepare('conflict', initial=True)
        self.assertEqual([p.args[2] for p in plans], [s.BUFFER])
        self.assertEqual(plans[0].args[0]['code'], 'conflict')

    def test_initial_empty_buffer(self):
        for code in ('F1','unknown','N1','H3'):
            visits, plans = self.prepare(code, initial=True, blocked=True)
            self.assertEqual(visits, 0)
            self.assertTrue(plans)
            self.assertFalse(plans[0].kwargs.get('bypass'))

    def test_only_box_deliveries_leave_buffer_empty_across_batches(self):
        for n in (1, 2, 3, 6):
            for code in ('unknown', 'F1', 'N1', 'H3'):
                visits, plans = self.prepare(code, zones=[s.BOX]*n)
                self.assertEqual(visits, 0)
                self.assertTrue(plans)
        self.assertEqual(self.prepare('unknown', zones=[s.BOX, s.BUFFER])[0], 1)

    def test_only_survey_when_needed(self):
        for code in ('N1','H3'):
            visits,plans = self.prepare(code)
            self.assertEqual(visits,0)
            self.assertTrue(plans[0].kwargs['bypass'])
            visits,plans = self.prepare(code,blocked=True)
            self.assertEqual(visits,1)
            self.assertEqual([p.args[2] for p in plans],[s.BOX,s.BOX])
        self.assertEqual(self.prepare('F1')[0],1)
        self.assertEqual(self.prepare('F1',cached=True)[0],0)
        visits,plans = self.prepare('unknown')
        self.assertEqual(visits,1)
        self.assertEqual([p.args[2] for p in plans],[s.BOX,s.BOX,s.BUFFER])

    def test_unobserved_column_checks_entire_sweep_even_at_height(self):
        zone = np.array([[90,-10],[110,-10],[110,10],[90,10]])
        def pose(q):
            p = np.eye(4)
            p[:3,3] = [q[0],q[1],.5]
            return p
        tool = np.array([[-5,-5,-150],[5,5,0]])
        def check(y):
            points = [SimpleNamespace(positions=[x,y]+[0.]*(len(s.JOINTS)-2)) for x in (0.,.2)]
            tr = SimpleNamespace(joint_trajectory=SimpleNamespace(joint_names=s.JOINTS,points=points))
            s.check_buffer_bypass(zone,[('leg',None,0.,tr)],np.eye(4),tool)
        with patch.object(s,'parts',return_value=[tool]),patch.object(s,'flange',side_effect=pose):
            check(.2)
            with self.assertRaises(s.BufferSurveyNeeded):
                check(0.)
