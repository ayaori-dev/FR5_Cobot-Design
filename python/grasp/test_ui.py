"""Exercise UI gates with no ROS subscriptions or motion worker."""
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import ui
from PyQt5.QtCore import QProcess


class StartupTest(unittest.TestCase):
    def test_ui_import_leaves_qt_plugin_selection_to_pyqt(self):
        # A fresh interpreter catches cv2 imports hidden by the test runner.
        subprocess.run([sys.executable, '-c',
                        'import os, sys, ui; assert "cv2" not in sys.modules; '
                        'assert not os.getenv("QT_QPA_PLATFORM_PLUGIN_PATH")'],
                       cwd=ui.HERE, check=True,
                       env={k:v for k,v in os.environ.items() if k!='QT_QPA_PLATFORM_PLUGIN_PATH'})


class ConsoleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = ui.QApplication.instance() or ui.QApplication([])

    def setUp(self):
        start = patch.object(ui.Feeds, 'start')
        start.start()
        self.addCleanup(start.stop)
        process = patch.object(ui, 'QProcess', wraps=ui.QProcess)
        self.proc = process.start()
        self.proc.NormalExit = QProcess.NormalExit
        self.proc.return_value.canReadLine.return_value = False
        self.addCleanup(process.stop)

    def window(self, review=None):
        self.win = ui.Console(review)
        self.addCleanup(self.win.deleteLater)
        return self.win

    def test_jaw_buttons_idle_only(self):
        w = self.window()
        for key in ui.JAW_ACTIONS:
            self.assertTrue(w.actions[key].isEnabled())
            w.actions[key].click()
            self.assertEqual(w.task, key)
            self.assertIn(key, self.proc.return_value.start.call_args.args[1])
            self.assertFalse(w.launch.isEnabled())
            self.assertFalse(any(b.isEnabled() for b in w.actions.values()))
            w.finished(0)
        w.project = True
        w.controls()
        for key in ui.JAW_ACTIONS:
            self.assertFalse(w.actions[key].isEnabled())
            w.start(key)
            self.assertIsNone(w.task)

    def test_manual_jaw_commands_once(self):
        from ui_worker import manual_jaw
        from unittest.mock import Mock
        stop = Mock()
        stop.is_set.return_value = stop.wait.return_value = False
        for target, before, state, final in [(100, 65, 1, 100), (0, 100, 1, 0), (0, 100, 2, 60)]:
            send = Mock(side_effect=['0,0,1', f'0,0,{before}', '0'] +
                        [f'0,0,{state}', f'0,0,{final}']*3)
            self.assertEqual(manual_jaw(send, stop, target), final)
            self.assertEqual([c.args[0] for c in send.call_args_list if c.args[0].startswith('Move')],
                             [f'MoveGripper(1,{target},20,20)'])
        send = Mock(side_effect=['0,0,1', '0,0,100', TimeoutError()])
        with self.assertRaises(TimeoutError):
            manual_jaw(send, stop, 0)
        self.assertEqual(send.call_count, 3)

    def test_show_support(self):
        from unittest.mock import Mock
        w = self.window()
        w.box_scene = Mock()
        w.loading_config = dict(vertices_m=[[-.1,-.1],[.1,-.1],[.1,.1],[-.1,.1]])
        w.show_inventory(dict(rows=[dict(zone='적재함',id=1,shape='B4',code='N2',
                                        center=[0,0],pose=0,yaw=0,z=0,top=70)]))
        marked = len(w.box_scene.data['lines'])
        w.support_toggle.setChecked(False)
        self.assertLess(len(w.box_scene.data['lines']),marked)
        self.assertTrue(w.support_key.isHidden())

    def test_loading_view_expansion_and_independent_status(self):
        w=self.window()
        self.assertEqual(len(w.panes),3)
        pane=w.panes[2]
        pane.mouseDoubleClickEvent(None)
        self.assertTrue(w.panes[0].isHidden())
        pane.mouseDoubleClickEvent(None)
        self.assertFalse(w.panes[0].isHidden())
        img=ui.QImage(640,480,ui.QImage.Format_RGB888)
        img.fill(ui.Qt.black)
        with patch('ui.time.monotonic',return_value=10):
            w.feeds.frames[2]=(10,img)
            w.refresh()
            self.assertIn('1/3',w.connection.text())
            self.assertNotEqual(pane.picture.toImage().pixelColor(168,243),img.pixelColor(168,243))
            w.box_info.setChecked(False)
            w.refresh()
            self.assertEqual(pane.picture.toImage().pixelColor(168,243),img.pixelColor(168,243))

    def test_start_checks_initial_supply_then_scans_without_prompt(self):
        w = self.window()
        with patch.object(w, 'state_path') as path, patch.object(ui, 'QMessageBox') as modal:
            path.exists.return_value = False
            w.launch.click()
            self.assertEqual(w.task, 'initial_supply')
            w.finished(0)
            self.assertIn('중량 0/5',w.totals.text())

            self.assertEqual(w.task, 'scan')
            self.assertFalse(modal.mock_calls)

    def test_initial_supply_expired_or_failed_never_scans(self):
        for code in (0, 1):
            w = self.window()
            with patch.object(w, 'state_path') as path:
                path.exists.return_value = False
                w.begin()
                if not code:
                    w.initial_deadline = ui.time.monotonic() - 1
                w.finished(code)
                self.assertIsNone(w.task)
                self.assertFalse(w.project)

    def test_resupply_failure_or_cancel_prevents_scan(self):
        for cancel in (True, False):
            w = self.window()
            w.project = True
            w.required = 3
            w.resume_at = ui.time.monotonic()
            w.countdown()
            self.assertEqual(w.task, 'resupply')
            if cancel:
                w.cancel()
            w.finished(0 if cancel else 1)
            self.assertIsNone(w.task)
            self.assertFalse(w.project)

    def test_resupply_waits_for_two_consecutive_matches(self):
        from unittest.mock import MagicMock
        import ui_worker
        sc, segmentation = MagicMock(), MagicMock()
        sc.DEPTH_FRAMES = 15
        camera = sc.Camera.return_value
        camera.read.return_value = (None, 1)
        counts = [0, 1, 2, 3, 4, 3, 2, 3, 3]
        segmentation.segment.side_effect = [(None, range(n)) for n in counts]
        with patch.dict(sys.modules, scanning=sc, segmentation=segmentation):
            ui_worker.check_supply(3, ui_worker.Control(), resupply=True)
        self.assertEqual(camera.read.call_count, 15 * len(counts))
        sc.rclpy.try_shutdown.assert_called_once()

    def test_resupply_countdown_checks_remaining_before_scan(self):
        w = self.window()
        w.project = True
        w.required = 1
        w.resume_at = ui.time.monotonic()
        w.supply_timer.start(200)
        w.countdown()
        self.assertFalse(w.supply_timer.isActive())
        self.assertEqual(w.task, 'resupply')
        self.assertEqual(self.proc.return_value.start.call_args.args[1][-1], '1')
        w.finished(0)
        self.assertEqual(w.task, 'scan')
        self.assertIn('1', self.proc.return_value.start.call_args.args[1])
        self.assertFalse(w.launch.isEnabled())

    def test_stop_during_resupply_prevents_scan(self):
        w = self.window()
        w.project = True
        w.required = 3
        w.resume_at = ui.time.monotonic() + 15
        w.supply_timer.start(200)
        w.countdown()
        self.assertIsNone(w.task)
        self.assertIn('공급 대기', w.status.text())
        w.cancel()
        w.resume_at = ui.time.monotonic()
        w.countdown()
        self.assertIsNone(w.task)
        self.assertFalse(w.project)
        self.assertFalse(w.supply_timer.isActive())

    def test_project_scan_executes_only_current_scan(self):
        w=self.window()
        w.project=True
        w.start('scan')
        w.folder='/tmp/synthetic-scan'
        w.images[3]=ui.QPixmap(10,10)
        w.finished(0)
        self.assertEqual(w.task,'execute')
        self.assertTrue((ui.Path(w.output.name)/'project.json').is_file())
        w.cancel()
        w.finished(1)
        self.assertFalse(w.project)
        self.assertFalse(w.ready)
        w.output.cleanup()

    def test_delay_indication_then_disconnect_and_recover(self):
        w = self.window()
        img = ui.QImage(60, 40, ui.QImage.Format_RGB888)
        img.fill(ui.Qt.white)
        pane = w.panes[0]
        with patch('ui.time.monotonic', return_value=10):
            w.feeds.frames[0] = 8.7, img
            w.refresh()
            self.assertIsNotNone(pane.picture)
            self.assertIn('마지막 화면', pane.tag.text())
            w.feeds.frames[0] = 6., img
            w.refresh()
            self.assertIsNone(pane.picture)
            self.assertIn('중단', pane.text())
            w.feeds.frames[0] = 10., img
            w.refresh()
            self.assertIsNotNone(pane.picture)
            self.assertEqual(pane.tag.text(), 'Worktable')

    def test_raw_bridges_jpeg_gap_without_replaying_old_images(self):
        from types import SimpleNamespace
        feeds = ui.Feeds()
        stamp = SimpleNamespace(sec=100, nanosec=0)
        msg = SimpleNamespace(header=SimpleNamespace(stamp=stamp), encoding='rgb8',
                              width=1, height=1, step=3, data=b'abc')
        img = ui.QImage(1, 1, ui.QImage.Format_RGB888)
        with patch('ui.time.monotonic', return_value=1.) as clock:
            feeds.publish_image(0, msg, img, True)
            stamp.nanosec = 100000000
            clock.return_value = 1.1
            feeds.receive(0, msg)
            self.assertEqual(feeds.frames[0][0], 1.)
            clock.return_value = 1.16
            feeds.receive(0, msg)
            self.assertEqual(feeds.frames[0][0], 1.16)
            stamp.nanosec = 50000000
            clock.return_value = 1.2
            feeds.publish_image(0, msg, img, True)
            self.assertEqual(feeds.frames[0][0], 1.16)
            stamp.nanosec = 200000000
            feeds.publish_image(0, msg, img, True)
            self.assertEqual(feeds.frames[0][0], 1.2)

    def test_live_gap_logged_once_during_scan(self):
        w = self.window()
        w.task = 'scan'
        img = ui.QImage(60, 40, ui.QImage.Format_RGB888)
        with patch('ui.time.monotonic', return_value=10):
            for t in (9.6, 9.9, 9.9):
                w.feeds.frames[1] = t, img
                w.refresh()
        self.assertEqual(w.log.toPlainText().count('Wrist 라이브 갱신 간격 300 ms'), 1)

    def test_sticker_follows_latest_frame_and_expires(self):
        import numpy as np
        import scan_labels  # Load the detector module from the project camera directory.
        from camera_live.label_camera import Detection
        frame = np.zeros((90, 120, 3), np.uint8)
        frame[40:60, 50:70] = np.random.default_rng(3).integers(0, 255, (20, 20, 3))
        hit = Detection('N1', 0, np.float32([[50,40],[69,40],[69,59],[50,59]]), .97)
        labels = ui.LiveLabels
        tracks = labels.update_tracks([], 1., frame, [hit])
        tracks = labels.update_tracks(tracks, 1.4, frame, [])
        moved = np.roll(frame, 5, axis=1)
        img = ui.QImage(moved.data, 120, 90, 360, ui.QImage.Format_RGB888).rgbSwapped()
        img.setPixelColor(1, 1, ui.Qt.red)
        annotated = labels.overlay(img, 1.5, tracks)
        self.assertNotEqual(annotated, img)
        self.assertEqual(annotated.pixelColor(1, 1), img.pixelColor(1, 1))
        self.assertEqual(labels.overlay(img, 1.9, tracks), img)
        img.fill(ui.Qt.black)
        self.assertEqual(labels.overlay(img, 1.5, tracks), img)

    def test_review_never_arms(self):
        w = self.window('')
        w.folder = 'saved'
        w.images[3] = ui.QPixmap(10, 10)
        w.finished(0)
        w.output.cleanup()
        self.assertFalse(w.ready)
        self.assertTrue(all(not button.isEnabled() for button in w.actions.values()))
        w.start('execute')
        self.assertIsNone(w.task)

    def test_scan_to_execution(self):
        w = self.window()
        w.start('execute')
        self.proc.assert_not_called()
        w.tabs.setCurrentIndex(1)
        w.start('scan')
        self.assertEqual(w.tabs.currentIndex(), 0)
        w.start('home')
        self.assertEqual(w.task, 'scan')
        w.folder = '/tmp/scan_test'
        w.images[3] = ui.QPixmap(10, 10)
        w.finished(0)
        self.assertEqual((w.tabs.currentIndex(), w.sub.currentIndex()), (1, 3))
        self.assertTrue(w.actions['execute'].isEnabled())
        w.start('execute')
        self.assertEqual(w.proc.start.call_args.args[1][-1], w.folder)
        w.finished(0)
        self.assertFalse(w.actions['execute'].isEnabled())
        w.output.cleanup()

    def test_cancel_does_not_reuse_scan(self):
        w = self.window()
        w.ready, w.folder = True, 'old'
        w.start('scan')
        w.cancel()
        w.proc.write.assert_called_once_with(b'stop\n')
        w.finished(1)
        self.assertFalse(w.ready)
        self.assertFalse(w.folder)
        w.output.cleanup()

    def test_unverified_return_shows_images_without_execution(self):
        w = self.window()
        w.start('scan')
        w.proc.canReadLine.side_effect = [True, True, False]
        w.proc.readLine.side_effect = [b'@FR5 ["review_only", "timeout"]',
                                      b'@FR5 ["review_folder", "scan_test"]']
        w.images[3] = ui.QPixmap(10, 10)
        w.finished(0)
        w.output.cleanup()
        self.assertEqual(w.tabs.currentIndex(), 1)
        self.assertIn('정면 복귀 미확인', w.status.text())
        self.assertFalse(w.actions['execute'].isEnabled())

    def test_reconstruction_progress_and_failure_stay_in_results(self):
        w = self.window()
        w.start('scan')
        w.proc.canReadLine.side_effect = [True, True, False, True, False]
        w.proc.readLine.side_effect = [b'@FR5 ["folder", "scan_test"]', b'@FR5 ["stage", "2"]',
                                      b'@FR5 ["error", "empty mesh"]']
        w.read()
        self.assertEqual(w.tabs.currentIndex(), 1)
        w.finished(1)
        w.output.cleanup()
        self.assertIn('empty mesh', w.picture.text())
        self.assertFalse(w.actions['execute'].isEnabled())


class EntryPointTest(unittest.TestCase):
    def test_worker_uses_batch_cli_and_checks_folder(self):
        from pathlib import Path
        import ui_worker
        with patch('ui_worker.Thread'), patch('pick_one.latest', return_value=Path('/scan')), \
                patch('tilt_execute.run_tilt') as run:
            with self.assertRaises(ValueError):
                ui_worker.main('execute', None, '/other')
            run.assert_not_called()
            ui_worker.main('execute', None, '/scan')
            run.assert_called_once()
            self.assertEqual(run.call_args.args, (Path('/scan'), None))
            self.assertTrue(run.call_args.kwargs['execute'])
            self.assertTrue(run.call_args.kwargs['sorting'])
            self.assertFalse(run.call_args.kwargs['live_check'])
            self.assertTrue(callable(run.call_args.kwargs['confirm']))

    def test_worker_renders_exact_scan_returned_by_scanning_run(self):
        from pathlib import Path
        import ui_worker
        with patch('ui_worker.Thread'), patch('scanning.rclpy'), patch('scanning.FlangeFeedback'), \
                patch('scanning.run', return_value=Path('/scan')) as run, patch('ui_worker.render') as render:
            ui_worker.main('scan', '/out', '')
            run.assert_called_once()
            render.assert_called_once_with(Path('/scan'), '/out')


class SceneGeometryTest(unittest.TestCase):
    def test_geometry_indices_and_layer_view(self):
        import tempfile
        from pathlib import Path
        import numpy as np
        import open3d as o3d
        from ui_worker import save_scene
        from scene_view import SceneView
        from types import SimpleNamespace
        cube = o3d.geometry.TriangleMesh.create_box().paint_uniform_color([1., 0., 0.])
        lines = o3d.geometry.LineSet.create_from_axis_aligned_bounding_box(cube.get_axis_aligned_bounding_box())
        cloud = o3d.geometry.PointCloud(cube.vertices).paint_uniform_color([0., 1., 0.])
        with tempfile.TemporaryDirectory() as tmp:
            view = SimpleNamespace(path=None, redraw=lambda: None)
            view.reset = lambda: SceneView.reset(view)
            for i in (0, 3, 4):
                path = Path(tmp)/f'{i}.npz'
                save_scene([cube, cube, lines, cloud], path)
                SceneView.load(view, path)
                self.assertEqual(view.zoom, 2 if i == 3 else 1)
                view.zoom = 2
            self.assertEqual(len(view.data['mesh']), 16)
            self.assertEqual(view.data['indices'].max(), 15)
            self.assertEqual(len(view.data['lines_rgb']), 24)
            self.assertEqual(len(view.data['points']), 8)
