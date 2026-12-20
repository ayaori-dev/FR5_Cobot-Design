"""Isolated Qt worker. Only a matching response to a pending request permits motion."""
import json
import os
from pathlib import Path
import secrets
import shutil
import sys
import tempfile
from threading import Event, Thread
import time


def event(kind, value):
    print('@FR5 ' + json.dumps([kind, str(value)], ensure_ascii=False), flush=True)


class Control:
    def __init__(self):
        self.stop = Event()
        self.approved = Event()
        self.token = None

    def listen(self):
        with os.fdopen(os.dup(0), 'r') as pipe:
            for line in pipe:
                if self.token and line.strip() == self.token:
                    self.approved.set()
                else:
                    break
        self.stop.set()

    def confirm(self, prompt):
        self.approved.clear()
        self.token = secrets.token_hex(16)
        event('motion_detail', prompt)
        event('confirm', self.token)
        while not self.stop.is_set():
            if self.approved.wait(.1):
                self.token = None
                return 'A'
        raise ValueError('작업 취소')


def save_scene(items, path, bounds=None):
    """Pack real vertex data for Qt without loading Open3D or ROS in its event loop."""
    import numpy as np
    import open3d as o3d
    from collections import defaultdict

    arrays = defaultdict(list)
    offset = 0
    for item in items:
        if isinstance(item, o3d.geometry.TriangleMesh):
            if not item.has_vertex_normals():
                item.compute_vertex_normals()
            xyz = np.asarray(item.vertices)
            arrays['mesh'].append(xyz)
            arrays['mesh_rgb'].append(np.asarray(item.vertex_colors))
            arrays['normals'].append(np.asarray(item.vertex_normals))
            arrays['indices'].append(np.asarray(item.triangles).reshape(-1)+offset)
            offset += len(xyz)
        elif isinstance(item, o3d.geometry.LineSet):
            ends = np.asarray(item.lines).reshape(-1)
            arrays['lines'].append(np.asarray(item.points)[ends])
            colors = (np.repeat(np.asarray(item.colors), 2, axis=0) if item.has_colors()
                      else np.tile([.35, .92, 1.], (len(ends), 1)))
            arrays['lines_rgb'].append(colors)
        elif isinstance(item, o3d.geometry.PointCloud):
            arrays['points'].append(np.asarray(item.points))
            arrays['points_rgb'].append(np.asarray(item.colors))
    packed = {key: np.concatenate(values).astype(np.uint32 if key == 'indices' else np.float32)
              for key, values in arrays.items()}
    if bounds is None:
        points = np.vstack([packed[k] for k in ('points', 'mesh', 'lines') if k in packed])
        bounds = points.min(axis=0), points.max(axis=0)
    center = (bounds[0]+bounds[1])/2
    radius = max(.001, np.linalg.norm(bounds[1]-center))
    np.savez(path, center=center, radius=radius, **packed)


def render(folder, output):
    import numpy as np
    import open3d as o3d
    import reconstruction as rec
    from grasp_inspection import Inspector

    event('stage', 2)
    groups = rec.reconstruct(folder, on_planning=lambda: event('stage', 3))
    if len(groups) != 4:
        raise ValueError('촬영 미완료. 5개 시점이 필요합니다.')
    shutil.copyfile(folder/'labels.json', output/'labels.json')
    event('labels', 'labels.json')
    groups[2][0].paint_uniform_color([.64, .77, .85])
    layers = [item for group in groups for item in group]
    bounds = (np.min([item.get_min_bound() for item in layers], axis=0),
              np.max([item.get_max_bound() for item in layers], axis=0))

    def pages():
        yield from groups
        shapes = rec.load_shapes(folder)
        try:
            inspector = Inspector(folder, shapes)
        except ValueError as exc:
            print(exc)
            return
        for number in inspector.options:
            inspector.select(number, 0)
            event('object', f'{number} · {inspector.title}')
            yield inspector.render()

    viewer = o3d.visualization.Visualizer()
    if not viewer.create_window('FR5', 1440, 900, visible=False):
        raise RuntimeError('Open3D 렌더링 실패. 그래픽 세션을 확인하세요.')
    try:
        opt = viewer.get_render_option()
        opt.background_color = np.array([.10, .12, .15])
        opt.mesh_show_back_face = True
        opt.point_size = 4
        for index, group in enumerate(pages()):
            group = list(group)
            save_scene(group, output / f'{index}.npz', bounds if index < 4 else None)
            viewer.clear_geometries()
            for item in group:
                if not viewer.add_geometry(item):
                    raise ValueError('3D 형상을 표시할 수 없습니다.')
            control = viewer.get_view_control()
            control.set_front([1., -.25, .65])
            control.set_up([0., 0., 1.])
            control.set_zoom(.48 if index < 4 else .68)
            viewer.poll_events()
            viewer.update_renderer()
            path = output / f'{index}.png'
            viewer.capture_screen_image(str(path), do_render=True)
            if not path.is_file():
                raise RuntimeError('결과 이미지 저장 실패')
            event('image', index)
    finally:
        viewer.destroy_window()


def manual_jaw(send, stop, target):
    from pick_one import opening, gripper_state, require
    require(target in (0, 100), '잘못된 개도')
    state = gripper_state(send)
    require(state != 0, 'AG95 동작 중')
    before = opening(send)
    if state == 1 and abs(before-target) <= 2:
        return before
    require(target == 100 or state != 2, '이미 물체를 파지하고 있습니다.')
    require(not stop.is_set(), '중단 요청')
    require(send(f'MoveGripper(1,{target},20,20)') == '0', 'AG95 명령 실패')
    deadline = time.monotonic()+7
    stable = []
    while time.monotonic() < deadline and not stop.wait(.15):
        state = gripper_state(send)
        pos = opening(send)
        reached = state == 1 and abs(pos-target) <= 2
        contact = target == 0 and state == 2 and 0 < pos < before
        if reached or contact:
            stable = (stable+[pos])[-3:]
            if len(stable) == 3 and max(stable)-min(stable) <= 1:
                return pos
        else:
            stable.clear()
    raise ValueError('AG95 개폐 결과 미확인 · 현장 확인 필요')


def control_jaw(control, target):
    import rclpy
    from fairino_msgs.srv import RemoteCmdInterface
    control.confirm('AG95 수동 개폐')
    rclpy.init(args=[])
    node = rclpy.create_node('fr5_ui_gripper')
    try:
        client = node.create_client(RemoteCmdInterface, '/fairino_remote_command_service')
        if not client.wait_for_service(timeout_sec=4.):
            raise ValueError('그리퍼 서비스 없음 · FR5 드라이버 확인 필요')

        def send(text):
            if control.stop.is_set():
                raise ValueError('중단 요청')
            future = client.call_async(RemoteCmdInterface.Request(cmd_str=text))
            rclpy.spin_until_future_complete(node, future, timeout_sec=3.)
            if not future.done():
                raise ValueError('AG95 응답 지연 · 재전송 없이 중단, 현장 확인 필요')
            return future.result().cmd_res

        pos = manual_jaw(send, control.stop, target)
        print(f'AG95 최종 개도 {pos}%', flush=True)
    finally:
        node.destroy_node()
        rclpy.shutdown()


def return_home(control):
    from front_return import plan_home
    from rviz_preview import RvizPreview
    import numpy as np
    import scanning as sc
    from pick_one import (RemoteCmdInterface, command, opening, gripper_state,
                          pose_check, wait_arrival, require)
    from tilt_rviz import flange

    sc.rclpy.init(args=[])
    node = sc.rclpy.create_node('fr5_ui_motion')
    fb = sc.FlangeFeedback(node.get_clock(), use_rpc=True)
    motion = sc.ScanReplay(node, fb)
    motion.stop = control.stop
    fixed = sc.Camera(node, depth_only=True, queue_size=sc.DEPTH_FRAMES)
    pub = RvizPreview(node, motion.stop)
    client = node.create_client(RemoteCmdInterface, '/fairino_remote_command_service')
    worker = Thread(target=sc.rclpy.spin, args=(node,), daemon=True)
    worker.start()
    try:
        ref = json.loads(sc.REFERENCE.read_text())
        target = np.array(ref['joints_rad'])
        front = np.array(ref['base_T_flange'])
        limit = time.monotonic()+8
        while fixed.signature is None:
            require(time.monotonic() < limit and not motion.stop.is_set(), '카메라 정렬 깊이 입력을 확인하세요.')
            fixed.read(latest=True)
            time.sleep(.04)
        config = sc.workspace.load(fixed)
        require(config, 'main.py에서 작업 영역을 등록하세요.')
        require(client.wait_for_service(timeout_sec=4.), '그리퍼 서비스 없음')
        start = motion.measured()

        def ready():
            pub.wait_connected()
            def send(txt):
                return command(motion, client, txt)
            require(opening(send) >= 98 and gripper_state(send) == 1, 'AG95 완전 열림 필요')
            require(np.max(abs(motion.measured()-start)) < .001, '시작 자세 변경')
            pose_check(fb.at_rest(node.get_clock().now().nanoseconds)[0], flange(start))

        ready()
        if np.max(abs(start-target)) < .0005:
            print('이미 정면 자세입니다.')
            return
        trajectory, verify = plan_home(motion, fixed, pub, config, start, target)
        require(control.confirm('home') == 'A', '정면 복귀 취소')
        verify()
        ready()
        require(not motion.stop.is_set(), '중단 요청')
        motion.execute_checked(trajectory)
        time.sleep(.8)
        wait_arrival(motion, front)
        require(np.max(abs(motion.measured()-target)) < .005, '정면 도착 오차 확인 필요')
    finally:
        motion.stop.set()
        fb.stop.set()
        sc.rclpy.try_shutdown()
        worker.join(timeout=2)
        node.destroy_node()


def run_scan(control):
    import scanning as sc
    sc.rclpy.init(args=[])
    node = sc.rclpy.create_node('worktable_scan')
    feedback = sc.FlangeFeedback(node.get_clock(), use_rpc=True, retry_slow_sample=True)
    try:
        return sc.run(node, feedback, control=control)
    finally:
        feedback.stop.set()
        node.destroy_node()
        sc.rclpy.try_shutdown()


def review_copy(folder, output):
    import reconstruction as rec
    event('review_folder', folder)
    with tempfile.TemporaryDirectory() as temp:
        for filename in ['workspace.json', *(name+'.npz' for name in rec.VIEWS)]:
            shutil.copyfile(folder/filename, Path(temp)/filename)
        if (folder/'labels.json').is_file():
            shutil.copyfile(folder/'labels.json', Path(temp)/'labels.json')
        from label_retry import POSES, view_names
        for name in (view for side in POSES for view in view_names(side)):
            extra = folder/f'{name}.npz'
            if extra.is_file():
                shutil.copyfile(extra, Path(temp)/extra.name)
        render(Path(temp), output)


def check_supply(count, control, *, resupply):
    if resupply and count not in (1, 2, 3):
        raise ValueError('잘못된 공급 수량')
    import scanning as sc
    from segmentation import segment
    sc.rclpy.init(args=[])
    node = sc.rclpy.create_node('fr5_supply_check')
    try:
        camera = sc.Camera(node,depth_only=True,queue_size=sc.DEPTH_FRAMES)
        seen = 0
        previous = None
        after = node.get_clock().now().nanoseconds
        start = time.monotonic()
        frames = []
        while not control.stop.is_set():
            sc.rclpy.spin_once(node,timeout_sec=.1)
            pair = camera.read(after_ns=after)
            if pair is None:
                if time.monotonic()-start > 8:
                    raise ValueError('작업대 깊이 수신 시간 초과')
                continue
            start = time.monotonic()
            after = camera.stamp_ns+1
            frames.append(pair[1])
            if len(frames) == sc.DEPTH_FRAMES:
                config = sc.workspace.load(camera)
                if not config:
                    raise ValueError('작업대 영역 설정 확인 필요')
                _, objects = segment(camera,sc.median_depth(frames),config)
                frames.clear()
                detected = len(objects)
                if not resupply:
                    print(f'작업대 공급 확인 {detected}/{count}',flush=True)
                elif detected != previous:
                    state = '공급 대기' if detected != count else '수량 확인 중'
                    print(f'작업대 {state} · {detected}/{count}개', flush=True)
                    previous = detected
                if detected != count:
                    if resupply:
                        seen = 0
                        continue
                    raise ValueError(f'최초 공급 {len(objects)}/{count}개 · 수량과 작업자 이탈 확인 후 START를 다시 누르세요.')
                seen += 1
                if seen == 2:
                    return
        raise ValueError('공급 대기 취소')
    finally:
        node.destroy_node()
        sc.rclpy.try_shutdown()


def main(action, output, source):
    if action == 'review':
        import reconstruction as rec
        review_copy(Path(source) if source else rec.latest(), output)
        return
    control = Control()
    Thread(target=control.listen, daemon=True).start()
    if action in ('jaw_open', 'jaw_close'):
        return control_jaw(control, 100 if action == 'jaw_open' else 0)
    if action in ('initial_supply', 'resupply'):
        return check_supply(int(source), control, resupply=action == 'resupply')
    if action == 'simulate':
        from packing_sim import Simulation
        sim = Simulation(int(source))
        while sim.count < sim.target:
            if control.stop.is_set():
                raise ValueError('모의 적재 중단')
            event('inventory',json.dumps(sim.step(),ensure_ascii=False))
            if sim.count < sim.target:
                for sec in range(15,0,-1):
                    print(f'모의 공급 대기 · {sec}초',flush=True)
                    if control.stop.wait(1):
                        raise ValueError('모의 적재 중단')
        return
    if action == 'execute':
        import pick_one
        if output and (output/'project.json').is_file():
            from project_run import Project
            control.project = Project(Path(source),json.loads((output/'project.json').read_text())['target'],
                                      lambda data:event('inventory',json.dumps(data,ensure_ascii=False)))
        try:
            pick_one.main(['--all', '--execute', '--sort'], expected_folder=Path(source),
                          confirm=control.confirm, stop=control.stop, project=getattr(control,'project',None))
        finally:
            path = Path(source)/'labels.json'
            if output and path.is_file():
                shutil.copyfile(path, output/'labels.json')
                event('labels', 'labels.json')
    elif action == 'home':
        return_home(control)
    elif action == 'scan':
        import reconstruction as rec
        from scanning import ReturnUnverified
        try:
            if source:
                control.expected_count = int(source)
                if control.expected_count not in (1,2,3):
                    raise ValueError('잘못된 공급 수량')
            folder = run_scan(control)
        except ReturnUnverified as exc:
            if rec.missing_views(exc.folder):
                raise
            event('review_only', str(exc))
            review_copy(exc.folder, output)
            return
        event('folder', folder)
        render(folder, output)
    else:
        raise ValueError('지원하지 않는 작업')


if __name__ == '__main__':
    try:
        main(sys.argv[1], Path(sys.argv[2]), sys.argv[3])
    except Exception as exc:
        event('error', str(exc))
        sys.exit(1)
