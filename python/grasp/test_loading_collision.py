"""Offline regression tests for loading paths. No robot commands."""
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np
from scipy.spatial.transform import Rotation

from loading_collision import Solid, check_camera_path, check_pose, wrist_camera, camera_tree
from packing import BOX, outline
from project_run import Project
from sort_transfer import Area


class LoadingTest(unittest.TestCase):
    def test_seventh_drop_crosses_fifth_between_endpoints(self):
        fifth = Solid(dict(id=5, shape='BOX', size_mm=[66.91,118.10,65.07],
                           pose=0, yaw=274.185, center=[209.07,666.79], z=211.65, top=271.48),
                      [.003203,.016853,.01311])
        drop = np.eye(4)
        drop[:3,:3] = Rotation.from_euler('xyz',[180,0,-65.756],degrees=True).as_matrix()
        drop[:3,3] = [.076179,.645007,.237301]
        above = drop.copy()
        above[2,3] += .13054
        for pose in (above,drop):
            self.assertFalse(fifth.intersects(wrist_camera()@pose[:3,:3].T+pose[:3,3]*1000))
        with self.assertRaisesRegex(ValueError,'카메라.*#5'):
            check_camera_path(above,drop,[fifth])
        for angle in [45,90,180]:
            other = drop.copy()
            other[:3,:3] = Rotation.from_euler('z',angle,degrees=True).as_matrix() @ drop[:3,:3]
            check_camera_path(above,other,[fifth])

    def test_solid_interiors_no_inflation_and_hex_shoulders(self):
        row = dict(id=1,shape='BOX',size_mm=[60,60,60],pose=0,yaw=0,center=[0,0],z=0,top=60)
        cube = np.array(list(product((-1,1),repeat=3)))
        solid = Solid(row,[0,0,0])
        self.assertTrue(solid.intersects(cube+[0,0,30]))
        self.assertFalse(solid.intersects(cube+[31,0,30]))
        self.assertTrue(solid.intersects(cube+[30.99,0,30]))
        lying = Solid(dict(row,shape='HEX',size_mm=[60,70],pose=1),[0,0,0])
        self.assertFalse(lying.intersects(cube+[0,30,3]))
        self.assertTrue(lying.intersects(cube+[0,30,30]))
        with self.assertRaisesRegex(ValueError,'관측 점군'):
            check_pose('이송',np.eye(4),(),None,tree=camera_tree(wrist_camera().mean(0,keepdims=True)))

    def setUp(self):
        self.job = Project.__new__(Project)
        self.job.rows = []
        self.job.preferred = {}
        self.item = dict(id=9,shape='CYL',size_mm=[60,60],pose=0,yaw=0,center=[200,0],code='H1')
        self.payload = np.column_stack((outline(self.item),np.full(48,60.)))
        self.area = Area(dict(plane=[0,0,0],vertices_m=[[x,y,0] for x,y in
                         [(-.1,-.1),(.1,-.1),(.1,.1),(-.1,.1)]]),np.empty((0,3)))

    def test_only_floor_shadows_outside_footprint_are_ignored(self):
        def first(points):
            self.area.obstacles = np.array(points,dtype=float).reshape(-1,3)
            return next(self.job.candidates(self.item,BOX,self.area,self.area.plane,
                                            self.payload,Mock()))[1]
        xy = np.array(first([])['center'])
        np.testing.assert_allclose(abs(xy),[70,70],atol=.001)
        outside = xy - np.sign(xy)*[32,0]
        np.testing.assert_allclose(first([[*outside,0]])['center'],xy)
        for point in [[*xy,0],[*outside,20]]:
            self.assertFalse(np.allclose(first([point])['center'],xy))

    def test_cylinder_uses_eight_angles_then_changes_site(self):
        sorter = Mock()
        sorter.motion.stop.is_set.return_value = False
        legs = [('test', np.eye(4), 0)]*3
        route = Mock(legs=legs,release=0)
        with tempfile.TemporaryDirectory() as folder, patch('project_run.carried',
                return_value=(self.item,self.payload,np.eye(4),dict(turn=0))), patch(
                'sort_transfer.build_route',side_effect=[ValueError('간섭')]*8+[route]) as build:
            self.job.folder = Path(folder)
            self.job.plan(self.item,None,BOX,self.area,self.area.plane,self.payload,
                          self.area.obstacles,sorter,None,legs,[])
            sites = [c.args[2].released.xyz.mean(0) for c in build.call_args_list]
            self.assertTrue(np.allclose(sites[:8],sites[0]))
            self.assertFalse(np.allclose(sites[8],sites[0]))
            self.assertEqual(len({tuple(c.args[11][0,:2].round(4)) for c in build.call_args_list[:8]}),8)


    def test_partial_roof_paths_allow_a_different_floor_site_after_32_attempts(self):
        from route_planning import PartialPathError
        sorter = Mock()
        sorter.motion.stop.is_set.return_value = False
        legs = [('test', np.eye(4), 0)]*3
        route = Mock(legs=legs,release=0)
        roof = dict(self.item,code='N',z=267.,top=327.,center=[20.,0.],zone=BOX)
        floor = dict(roof,z=0.,top=60.)
        candidates = [(np.eye(4),dict(roof,yaw=i)) for i in range(33)] + [(np.eye(4),floor)]
        with tempfile.TemporaryDirectory() as folder, patch('project_run.carried',
                return_value=(self.item,self.payload,np.eye(4),dict(turn=0))), patch.object(
                self.job,'candidates',return_value=candidates), patch(
                'sort_transfer.build_route',side_effect=[PartialPathError('직선 경로 실패 0.961')]*32+[route]) as build:
            self.job.folder = Path(folder)
            _, row = self.job.plan(self.item,None,BOX,self.area,self.area.plane,self.payload,
                                   self.area.obstacles,sorter,None,legs,[])
            self.assertEqual(row['z'],0.)
            self.assertEqual(build.call_count,33)
