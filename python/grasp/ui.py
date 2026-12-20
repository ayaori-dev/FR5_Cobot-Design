"""FR5 / AG95 desktop console. No motion on launch."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

from label_panel import LiveLabels, LabelPanel, Badges
from PyQt5.QtCore import Qt, QProcess, QThread, QTimer, QSize
from PyQt5.QtGui import QImage, QPixmap, QIcon, QPainter
from PyQt5.QtSvg import QSvgRenderer
from PyQt5.QtWidgets import (QApplication, QLabel, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QPushButton, QTabWidget, QTabBar, QComboBox,
                             QMessageBox, QCheckBox, QSpinBox, QProgressBar, QPlainTextEdit, QSizePolicy)

HERE = Path(__file__).resolve().parent
ACTIONS = {'home': '정면 복귀', 'scan': 'SCAN', 'execute': 'EXECUTE'}
JAW_ACTIONS = {'jaw_open': '그리퍼 열기', 'jaw_close': '그리퍼 닫기'}
ACTION_NAMES = {**ACTIONS, **JAW_ACTIONS}
PATHS = ['M3 13L16 2 29 13 M6 12V29H13V20H19V29H26V12',
         'M3 11V3H11 M21 3H29V11 M29 21V29H21 M11 29H3V21',
         'M6 3L28 16 6 29Z']
STYLE = """
QWidget {color:#eef2f6; font: 15px "Noto Sans CJK KR";}
QMainWindow, #root {background:#101318;}
#brand {font:bold 29px "DejaVu Sans";}
#title {color:#d0d6da; font-size:18px;}
#header {border-bottom:1px solid #394149;}
#rail {border-right:1px solid #313941;}
QPushButton, QTabBar::tab, QComboBox {
 background:qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #2a2f35,stop:1 #1d2228);
 border:1px solid #414850; border-radius:6px; padding:8px 15px; font-weight:bold;}
QPushButton#action {font-size:20px; text-align:left; padding-left:17px; min-height:48px;}
QPushButton:hover, QTabBar::tab:hover {border-color:#67eed3;}
QPushButton:disabled {color:#78818b; background:#191d23; border-color:#2a3038;}
QPushButton#stop {color:#ffad95; border-color:#ad685e;}
QTabBar::tab {margin-right:4px; font-size:17px;}
QTabBar#primary::tab {font-size:21px; min-width:175px; padding:11px; border-bottom-left-radius:0; border-bottom-right-radius:0;}
QTabBar::tab:selected {background:#66f4d3; color:#061715;}
QTabWidget::pane {border:0; border-top:1px solid #515960; padding-top:12px;}
#pane {background:#191f26; color:#98a9ba; border-radius:6px;}
#tag {background:rgba(9,12,16,210); color:white; padding:5px 14px; border-radius:5px; font-weight:bold;}
QProgressBar {border:none; background:#343d46; max-height:7px; border-radius:3px;}
QProgressBar::chunk {background:#61eed1; border-radius:3px;}
QPlainTextEdit, QComboBox QAbstractItemView, QMessageBox {background:#1a2027; border:0;}
"""


def icon(path):
    pix = QPixmap(64, 64)
    pix.fill(Qt.transparent)
    painter = QPainter(pix)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><path stroke="white" stroke-width="2.3" fill="none" stroke-linejoin="round" d="{path}"/></svg>'
    QSvgRenderer(svg.encode()).render(painter)
    painter.end()
    return QIcon(pix)


class Feeds(QThread):
    def __init__(self):
        super().__init__()
        self.frames = {}
        self.labels = LiveLabels(self.frames)
        self.compressed = {}
        self.last_stamp = {}
        self.recovered = {}
        self.error = ''

    def publish_image(self, index, msg, image, compressed):
        # Compare sensor timestamps across both transports. Delayed JPEG
        # retransmissions must not replace a newer raw image.
        now = time.monotonic()
        stamp = msg.header.stamp
        ns = stamp.sec*10**9 + stamp.nanosec
        if ns and ns <= self.last_stamp.get(index, -1):
            return
        if ns:
            self.last_stamp[index] = ns
        if compressed:
            if now-self.compressed.get(index, -10) > .15:
                self.recovered[index] = now
            self.compressed[index] = now
        self.frames[index] = now, image

    def receive_compressed(self, index, msg):
        img = QImage.fromData(bytes(msg.data))
        if not img.isNull():
            self.publish_image(index, msg, img.convertToFormat(QImage.Format_RGB888), True)

    def receive(self, index, msg):
        if time.monotonic()-self.compressed.get(index, -10) < .15:
            return
        if msg.encoding not in ('rgb8', 'bgr8') or len(msg.data) < msg.step*msg.height:
            return
        img = QImage(bytes(msg.data), msg.width, msg.height, msg.step, QImage.Format_RGB888).copy()
        self.publish_image(index, msg, img if msg.encoding == 'rgb8' else img.rgbSwapped(), False)

    def run(self):
        try:
            import rclpy
            from rclpy.qos import QoSProfile, ReliabilityPolicy
            from sensor_msgs.msg import Image, CompressedImage
            rclpy.init(args=[])
            node = rclpy.create_node('fr5_ui_live')
            try:
                topics = ['/camera/'+name+'/color/image_raw' for name in ('worktable', 'wrist', 'loading_box')]
                raw, compressed = {}, {}
                latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
                started = time.monotonic()
                next_check = started
                self.labels.start()
                while rclpy.ok() and not self.isInterruptionRequested():
                    now = time.monotonic()
                    if now >= next_check:
                        next_check = now + 2.
                        for i, topic in enumerate(topics):
                            jpeg = topic+'/compressed'
                            pubs = node.get_publishers_info_by_topic(jpeg)
                            if not pubs and i in compressed:
                                continue
                            reliable = pubs and all(p.qos_profile.reliability == ReliabilityPolicy.RELIABLE
                                                    for p in pubs)
                            policy = ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT
                            if i in compressed:
                                old, sub = compressed[i]
                                if old == policy:
                                    continue
                                node.destroy_subscription(sub)
                            compressed[i] = policy, node.create_subscription(
                                CompressedImage, jpeg, lambda msg, i=i: self.receive_compressed(i, msg),
                                QoSProfile(depth=1, reliability=policy))
                    rclpy.spin_once(node, timeout_sec=.04)
                    now = time.monotonic()
                    for i, topic in enumerate(topics):
                        age = now-self.compressed.get(i, started)
                        if age >= .15 and i not in raw:
                            raw[i] = node.create_subscription(Image, topic,
                                lambda msg, i=i: self.receive(i, msg), latest)
                        elif i in raw and age < .1 and now-self.recovered.get(i, now) >= 1.:
                            node.destroy_subscription(raw.pop(i))
            finally:
                self.labels.requestInterruption()
                self.labels.wait()
                node.destroy_node()
                rclpy.try_shutdown()
        except Exception as exc:
            self.error = str(exc)


class Pane(QLabel):
    def __init__(self, title=''):
        super().__init__()
        self.setObjectName('pane')
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.picture = None
        if title:
            self.title = title
            self.tag = tag = QLabel(title, self)
            tag.setObjectName('tag')
            tag.adjustSize()
            tag.move(12, 12)

    def display(self, picture=None, message='영상 대기 중'):
        self.picture = picture
        if picture is None:
            self.setText(message)
        else:
            self.setPixmap(picture.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.picture is not None:
            self.display(self.picture)


class Console(QMainWindow):
    def __init__(self, review=None):
        super().__init__()
        self.setWindowTitle('FR5 / AG95   ·   로봇 암 제어')
        self.resize(1340, 820)
        self.setMinimumSize(1000, 680)
        self.review_only = review is not None
        self.task = None
        self.folder = ''
        self.images = {}
        self.output = None
        self.ready = False
        self.feeds = Feeds()
        self.last_live = {}
        root = QWidget()
        root.setObjectName('root')
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 10)
        header = QWidget()
        header.setObjectName('header')
        row = QHBoxLayout(header)
        row.setContentsMargins(25, 13, 25, 13)
        brand = QLabel('<span style="color:#58f4d0">///</span> FR5 / AG95')
        brand.setObjectName('brand')
        row.addWidget(brand)
        title = QLabel('   │   산업용 로봇 암 제어 소프트웨어')
        title.setObjectName('title')
        row.addWidget(title, 1)
        self.connection = QLabel('결과 열람 전용' if self.review_only else '카메라 대기')
        row.addWidget(self.connection)
        outer.addWidget(header)
        body = QHBoxLayout()
        outer.addLayout(body, 1)
        rail = QWidget()
        rail.setObjectName('rail')
        rail.setFixedWidth(220)
        side = QVBoxLayout(rail)
        side.setContentsMargins(14, 21, 14, 12)
        side.setSpacing(15)
        body.addWidget(rail)
        self.project = False
        self.state_path = HERE/'result'/'packing.json'
        self.supply_timer = QTimer(self)
        self.supply_timer.timeout.connect(self.countdown)
        self.launch = QPushButton('▶  START')
        self.launch.setStyleSheet('QPushButton:enabled {background:#61eed1; color:#101318; font-weight:bold; font-size:19px;}')
        self.launch.clicked.connect(self.begin)
        self.launch.setToolTip('정면 자세, 그리퍼 개방, 이동 경로와 비상정지를 확인하세요. START를 누르면 공급 수량 확인 후 자동으로 움직입니다.')
        side.addWidget(self.launch)
        side.addWidget(QLabel('작업자 이탈 확인 후 시작'))
        side.setSpacing(7)
        self.actions = {}
        for (key, title), path in zip(ACTIONS.items(), PATHS):
            button = QPushButton(icon(path), '  '+title)
            button.setIconSize(QSize(29, 29))
            button.setObjectName('action')
            button.clicked.connect(lambda checked, k=key: self.start(k))
            side.addWidget(button)
            self.actions[key] = button
        side.addWidget(QLabel('AG95 그리퍼'))
        jaws = QHBoxLayout()
        for key, title in JAW_ACTIONS.items():
            button = QPushButton(title.split()[-1])
            button.setAccessibleName(title)
            button.clicked.connect(lambda checked, k=key: self.start(k))
            jaws.addWidget(button)
            self.actions[key] = button
        side.addLayout(jaws)
        side.addSpacing(10)
        self.steps = []
        for _ in range(5):
            label = QLabel()
            label.setMinimumHeight(31)
            side.addWidget(label)
            self.steps.append(label)
        side.addStretch()
        self.stop = QPushButton('중단 요청')
        self.stop.setObjectName('stop')
        self.stop.clicked.connect(self.cancel)
        self.stop.setToolTip('소프트웨어 중단 요청입니다. 비상정지 기능이 아닙니다.')
        side.addWidget(self.stop)
        self.review = QPushButton('최근 스캔 열람')
        self.review.clicked.connect(lambda: self.start('review'))
        side.addWidget(self.review)

        main = QVBoxLayout()
        main.setContentsMargins(12, 12, 20, 0)
        body.addLayout(main, 1)
        self.tabs = QTabWidget()
        self.tabs.tabBar().setObjectName("primary")
        main.addWidget(self.tabs, 1)
        live = QWidget()
        cameras = QHBoxLayout(live)
        cameras.setContentsMargins(0, 0, 0, 0)
        cameras.setSpacing(12)
        self.panes = [Pane('Worktable'), Pane('Wrist'), Pane('Loading Box')]
        self.focused = None
        self.box_info = QCheckBox('적재 정보')
        self.box_info.setChecked(True)
        self.overlay_rows = []
        self.loading_config = None
        try:
            self.loading_config = json.loads((HERE/'config/loading_box_workspace.json').read_text())
        except (ValueError, OSError):
            self.box_info.setToolTip('적재함 영역 등록 필요')
        for pane in self.panes:
            pane.setToolTip('더블클릭으로 확대 또는 3분할 복귀')
            pane.tag.setAttribute(Qt.WA_TransparentForMouseEvents)
            pane.mouseDoubleClickEvent = lambda event, p=pane: self.focus_camera(p)
            cameras.addWidget(pane, 1)
            pane.display()
        self.live_status = QLabel('라벨 검사 준비 중')
        self.live_status.setStyleSheet('color:#a7bbc9; font-size:14px;')
        self.tabs.addTab(live, '라이브 화면')
        results = QWidget()
        layout = QVBoxLayout(results)
        layout.setContentsMargins(0, 0, 0, 0)
        self.sub = QTabBar()
        for name in ('시점별', 'RGB 점군', '메시', '파지점', '간섭 확인', '라벨 검사'):
            self.sub.addTab(name)
        layout.addWidget(self.sub)
        self.selector = QComboBox()
        layout.addWidget(self.selector)
        area = QHBoxLayout()
        layout.addLayout(area, 1)
        self.panel = LabelPanel()
        self.panel.hide()
        self.picture = Pane()
        area.addWidget(self.picture, 1)
        self.viewport = None
        if QApplication.platformName() not in ('minimal', 'offscreen'):
            try:
                from scene_view import SceneView
            except ImportError:
                self.picture.setToolTip('3D 조작에는 PyOpenGL이 필요합니다.')
            else:
                self.viewport = SceneView()
                area.addWidget(self.viewport, 1)
                self.viewport.badges = Badges(self.viewport, self.panel)
                self.viewport.hide()
                self.tools = QWidget()
                tools = QHBoxLayout(self.tools)
                tools.setContentsMargins(0, 0, 0, 0)
                tools.addWidget(QLabel('왼쪽 드래그  회전    ·    오른쪽 드래그  이동    ·    휠  확대 / 축소'), 1)
                self.badge_toggle = QCheckBox('라벨 표시')
                self.badge_toggle.setChecked(True)
                self.badge_toggle.toggled.connect(self.show_result)
                tools.addWidget(self.badge_toggle)
                reset = QPushButton('시점 초기화  R')
                reset.clicked.connect(self.viewport.reset)
                tools.addWidget(reset)
                layout.addWidget(self.tools)
                self.tools.hide()
        area.addWidget(self.panel)
        self.tabs.addTab(results, '3D 결과')
        page = QWidget()
        layout = QVBoxLayout(page)
        bar = QHBoxLayout()
        # Import packing only after QApplication chooses its platform plugin.
        # Importing cv2 earlier redirects Qt to OpenCV's bundled xcb.
        from packing import DEFAULT_TARGET
        self.target = QSpinBox()
        self.target.setRange(1, 99)
        self.target.setValue(DEFAULT_TARGET)
        self.target.setPrefix('목표  ')
        self.simulate = QPushButton('모의 적재')
        self.simulate.clicked.connect(lambda: self.begin(True))
        self.reset_job = QPushButton('실물 기록 초기화')
        self.reset_job.clicked.connect(self.reset_project)
        self.totals = QLabel()
        for widget in (self.totals,self.target,self.simulate,self.reset_job):
            bar.addWidget(widget)
        layout.addLayout(bar)
        content = QHBoxLayout()
        self.box_scene = None
        if self.viewport is not None:
            self.box_scene = SceneView()
            content.addWidget(self.box_scene, 1)
        self.inventory = QPlainTextEdit()
        self.inventory.setReadOnly(True)
        content.addWidget(self.inventory)
        layout.addLayout(content,1)
        layout.addWidget(QLabel('일반(무라벨 N0 포함) · 파랑      중량 · 노랑      취급주의 · 빨강      |      높이는 적재함 또는 버퍼 바닥 기준'))
        self.support_toggle = QCheckBox('추정 무게중심과 지지 영역 표시')
        self.support_toggle.setChecked(True)
        layout.addWidget(self.support_toggle)
        self.support_key = QLabel('초록 십자  물체 중심    ·    노랑 원  합성 중심 투영    ·    파랑  지지 영역    ·    빨강  여유 부족')
        layout.addWidget(self.support_key)
        self.support_toggle.toggled.connect(lambda _: self.show_inventory(self.inventory_data))
        self.tabs.addTab(page, '적재 현황')
        self.show_inventory(json.loads(self.state_path.read_text()) if self.state_path.exists() else {})

        self.selector.currentIndexChanged.connect(self.show_result)
        self.sub.currentChanged.connect(self.show_result)
        self.sub.setCurrentIndex(3)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        main.addWidget(self.progress)
        footer = QHBoxLayout()
        main.addLayout(footer)
        self.status = QLabel('정면 자세에서 SCAN을 눌러 시작하세요.')
        self.status.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        footer.addWidget(self.status, 1)
        footer.addWidget(self.live_status)
        footer.addWidget(self.box_info)
        self.box_info.setVisible(not self.review_only)
        self.tabs.currentChanged.connect(self.change_tab)
        self.live_status.setVisible(not self.review_only)
        toggle = QPushButton('작업 로그')
        toggle.setCheckable(True)
        footer.addWidget(toggle)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setFixedHeight(130)
        self.log.hide()
        toggle.toggled.connect(self.log.setVisible)
        main.addWidget(self.log)
        self.stage(0)
        self.controls()
        if self.review_only:
            self.start('review', review)
        else:
            self.feeds.start()
            self.timer = QTimer(self)
            self.timer.timeout.connect(self.refresh)
            self.timer.start(33)

    def focus_camera(self, pane):
        self.focused = None if self.focused is pane else pane
        for item in self.panes:
            item.setVisible(self.focused is None or self.focused is item)

    def change_tab(self, index):
        self.box_info.setVisible(index == 0 and not self.review_only)
        self.last_live.clear()
        self.feeds.labels.enabled = index == 0
        self.live_status.setVisible(index == 0 and not self.review_only)

    def refresh(self):
        connected = 0
        labels = self.feeds.labels
        active = 0
        now = time.monotonic()
        for i, pane in enumerate(self.panes):
            stamp, frame = self.feeds.frames.get(i, (0, None))
            if frame is None:
                continue
            age = now-stamp
            connected += age < 1
            if self.tabs.currentIndex() != 0:
                continue
            previous = self.last_live.get(i)
            self.last_live[i] = stamp
            if previous and stamp-previous >= .2 and self.task == 'scan':
                self.log.appendPlainText(f'{pane.title} 라이브 갱신 간격 {(stamp-previous)*1000:.0f} ms')
            note = '' if age < .5 else f'  ·  수신 지연 {age:.1f}초 (마지막 화면)'
            if pane.tag.text() != pane.title+note:
                pane.tag.setText(pane.title+note)
                pane.tag.adjustSize()
            if age >= 3:
                if pane.picture is not None or pane.text() != '영상 수신 중단':
                    pane.display(message='영상 수신 중단')
                continue
            if i == 2:
                if self.box_info.isChecked() and self.loading_config:
                    from loading_view import overlay
                    frame = overlay(frame, self.loading_config, self.overlay_rows)
                pane.display(QPixmap.fromImage(frame))
                continue
            detected, tracks = labels.results.get(i, (0, ()))
            if age < .5 and now-detected < 1:
                active += 1
            else:
                tracks = ()
            pane.display(QPixmap.fromImage(labels.overlay(frame, stamp, tracks)))
        status = f'라벨 검사 {active}/2  ·  코드 / 유사도' if labels.initialized else '라벨 검사 준비 중'
        self.live_status.setText('라벨 검사 오류' if labels.error else status)
        self.live_status.setToolTip(labels.error or '일반 N · 중량 H · 취급주의 F')
        self.connection.setText(f'●  RGB 카메라   {connected}/3')
        self.connection.setStyleSheet('color:#68f3c9' if connected == 3 else 'color:#efbd7a')
        self.connection.setToolTip(self.feeds.error)

    def show_inventory(self, data):
        from packing import BOX, BUFFER
        from loading_view import packing_scene
        self.inventory_data = data
        show_support = self.support_toggle.isChecked()
        self.support_key.setVisible(show_support)
        rows = data.get('rows', [])
        sim = data.get('simulation', False)
        self.overlay_rows = [] if sim else rows + data.get('next', [])
        packed = [p for p in rows if p['zone']==BOX]
        held = [p for p in rows if p['zone']==BUFFER]
        unresolved = sum(p['code'] in ('unknown','conflict') for p in held)
        mode = '시뮬레이션' if sim else '실물'
        self.totals.setText(f"{mode}    공급 {data.get('count',0)}/{data.get('target',self.target.value())}    "
                            f"적재 {len(packed)}    버퍼 {len(held)} (라벨 미확인 {unresolved})    미배치 {len(data.get('pending',[]))}")
        if not sim:
            counts = [f"{name} {sum(r['code'].startswith(k) for r in packed+held)}/{target}"
                      for k,name,target in [('N','일반',12),('H','중량',5),('F','취급주의',5)]]
            self.totals.setText(self.totals.text()+'    '+' · '.join(counts))
        self.inventory.setPlainText('\n'.join(
            [f"{p['zone']}  #{p['id']}  {p['shape']}  {p['code']}  {p['top']:.0f} mm"
             + (" · 추가 적재 금지" if p.get("stack_locked") else "") for p in packed+held]
            + [f"보류  #{p['id']}  {p['shape']}  {p['code']}" for p in data.get('pending',[])]))
        if self.box_scene is not None and self.loading_config:
            self.box_scene.data = packing_scene(self.loading_config, packed, show_support)
            self.box_scene.redraw()

    def reset_project(self):
        if self.task or self.project or self.review_only:
            return
        if QMessageBox.question(self,'새 적재 작업','기존 기록을 보관하고 새로 시작할까요? 작업대 외에 버퍼와 적재함이 비어 있어야 합니다.',
                                QMessageBox.Yes | QMessageBox.No,QMessageBox.No) != QMessageBox.Yes:
            return
        if self.state_path.exists():
            self.state_path.rename(self.state_path.with_name(f'packing_{time.time_ns()}.json'))
        self.show_inventory(dict(target=self.target.value()))

    def begin(self, simulation=False):
        if self.review_only or self.task or self.project:
            return
        if simulation:
            self.tabs.setCurrentIndex(2)
            self.start('simulate', str(self.target.value()))
            return
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text())
            if state.get('inflight') or state.get('active_scan') or state['count'] >= state['target']:
                self.report('기존 작업 완료 또는 이송 결과 미확인 | 작업 로그와 현장 확인 후 초기화하세요.')
                return
            self.target.setValue(state['target'])
        else:
            state = dict(count=0,target=self.target.value(),rows=[])
        self.ready = False
        self.project = True
        self.show_inventory(state)
        self.required = min(3,state['target']-state['count'])
        self.initial_deadline = time.monotonic() + 10
        self.start('initial_supply', str(self.required))

    def countdown(self):
        import math
        remaining = max(0,math.ceil(self.resume_at-time.monotonic()))
        if remaining:
            self.status.setText(f'{self.required}개 물체 공급 대기 중   ·   {remaining}초 후 수량 확인')
            return
        self.supply_timer.stop()
        if self.project:
            self.start('resupply', str(self.required))

    def advance(self, task, ok):
        if not self.project:
            return
        if not ok:
            self.project = False
            return
        if task in ('initial_supply', 'resupply'):
            if task == 'initial_supply' and time.monotonic() >= self.initial_deadline:
                self.project = False
                self.report('최초 공급 확인 지연 · 작업자 이탈 확인 후 START를 다시 누르세요.')
                return
            self.start('scan', str(self.required))
        elif task == 'scan' and self.ready:
            self.tabs.setCurrentIndex(0)
            self.start('execute')
        elif task == 'execute':
            data = json.loads(self.state_path.read_text())
            self.show_inventory(data)
            left = data['target']-data['count']
            if left > 0:
                self.required = min(3,left)
                self.resume_at = time.monotonic()+15
                self.supply_timer.start(200)
                self.countdown()
            else:
                self.project = False
                self.tabs.setCurrentIndex(2)
                self.report('공급 종료 · 적재 현황에서 버퍼 잔여 수량을 확인하세요.')
        else:
            self.project = False

    def stage(self, current):
        labels = ['준비', '스캔', '3D 생성', '파지점 계산', '실행 대기']
        if self.task == 'review':
            labels[-1] = '열람 전용'
        elif self.task == 'execute':
            labels[-1] = '전체 파지'
        for i, (label, name) in enumerate(zip(self.steps, labels)):
            color = '#60f4ce' if i <= current else '#848d97'
            mark = '✓' if i < current else '◉' if i == current else '●'
            label.setText(f'&nbsp; <span style="color:{color}; font-size:20px">{mark}</span>'
                          f' &nbsp; <b>{i+1} &nbsp; {name}</b>')
        self.progress.setValue(min(current*25, 100))

    def controls(self):
        for key, button in self.actions.items():
            button.setEnabled(not self.project and not self.task and not self.review_only and (key != 'execute' or self.ready))
        idle = not self.task and not self.project
        self.stop.setVisible(self.project or self.task == 'simulate' or
                             (self.task in self.actions and not getattr(self, 'rendering', False)))
        self.review.setEnabled(idle)
        self.launch.setEnabled(idle and not self.review_only)
        for widget in (self.target, self.simulate, self.reset_job):
            widget.setEnabled(idle and not self.review_only)

    def show_result(self):
        index = self.sub.currentIndex()
        details = index == 5
        self.panel.setVisible(details)
        self.selector.setVisible(index == 4 and self.selector.count() > 0)
        if index == 4:
            index += max(0, self.selector.currentIndex())
        if details:
            index = 1
        if self.viewport is not None:
            self.badge_toggle.setVisible(not details and index < 4)
            badges = self.viewport.badges
            badges.compact = details
            badges.setVisible(bool(self.panel.rows) and index < 4 and
                              (details or self.badge_toggle.isChecked()))
            badges.update()
            scene = Path(self.output.name)/f'{index}.npz' if self.output else None
            active = index in self.images and scene is not None and scene.is_file()
            if active:
                self.viewport.load(scene)
            elif not self.images:
                self.viewport.clear()
            self.viewport.setVisible(active)
            self.tools.setVisible(active)
            self.picture.setVisible(not active)
            if active:
                return
        self.picture.display(self.images.get(index), '표시할 결과가 없습니다.')

    def start(self, task, source=''):
        if task in JAW_ACTIONS and self.project:
            return
        if self.task or (task in self.actions and self.review_only) or (task == 'execute' and not self.ready):
            return
        self.task = task
        self.motion_detail = ''
        self.last_live.clear()
        self.error = ''
        self.warning = ''
        self.rendering = task == 'review'
        self.cancelled = False
        self.stop.setEnabled(True)
        if task in ('scan', 'review'):
            self.ready = False
            self.folder = ''
            self.images.clear()
            self.panel.set_data({})
            self.selector.clear()
            self.show_result()
            self.output = tempfile.TemporaryDirectory()
            self.tabs.setCurrentIndex(int(task == 'review'))
            self.stage(1 if task == 'scan' else 2)
        elif task == 'execute':
            source = self.folder
            self.ready = False
            self.stage(4)
        else:
            self.tabs.setCurrentIndex(2 if task=='simulate' else 0)
        self.controls()
        name = {'simulate':'모의 적재','initial_supply':'최초 공급 확인','resupply':'재공급 수량 확인'}.get(task,'최근 결과')
        self.report(ACTION_NAMES.get(task, name)+' 준비 중')
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.read)
        self.proc.finished.connect(self.finished)
        self.proc.errorOccurred.connect(self.process_error)
        if self.project and task == 'execute':
            (Path(self.output.name)/'project.json').write_text(json.dumps(dict(target=self.target.value())))
        self.proc.start(sys.executable, ['-u', str(HERE/'ui_worker.py'), task,
                                        self.output.name if self.output else '', source])

    def process_error(self, error):
        if error == QProcess.FailedToStart:
            self.error = self.proc.errorString()
            self.finished(1)

    def report(self, line):
        self.log.appendPlainText(line)
        self.status.setText(line)
        self.status.setToolTip(line)

    def read(self):
        while self.proc.canReadLine():
            line = bytes(self.proc.readLine()).decode(errors='replace').strip()
            if not line.startswith('@FR5 '):
                if line:
                    self.report(line)
                continue
            kind, value = json.loads(line[5:])
            if kind == 'inventory':
                self.show_inventory(json.loads(value))
            elif kind == 'motion_detail':
                self.motion_detail = value
            elif kind == 'confirm':
                self.confirm(value)
            elif kind == 'stage':
                self.rendering = True
                self.controls()
                self.stage(int(value))
                self.tabs.setCurrentIndex(1)
                self.sub.setCurrentIndex(3)
                message = '3D 복원 중' if value == '2' else '파지점 및 간섭 이미지 생성 중'
                self.picture.display(message=message)
                self.report(message)
            elif kind == 'review_only':
                self.warning = value
                self.task = 'review'
                self.controls()
                self.report(value)
            elif kind in ('folder', 'review_folder'):
                if kind == 'review_folder':
                    self.task = 'review'
                self.folder = value
                self.report(value)
            elif kind == 'image':
                image = QPixmap(str(Path(self.output.name)/f'{value}.png'))
                if not image.isNull():
                    self.images[int(value)] = image
                    self.show_result()
            elif kind == 'labels':
                data = json.loads((Path(self.output.name)/'labels.json').read_text())
                self.panel.set_data(data)
                self.show_result()
            elif kind == 'object':
                self.selector.addItem('물체 '+value)
            elif kind == 'error':
                self.error = value

    def confirm(self, token):
        if self.cancelled or self.task not in self.actions:
            return
        details = ('스캔 당시 물체 배치가 그대로인지 확인하세요. 실시간 배치 재검사는 꺼져 있습니다.'
                   if self.task == 'execute' else '그리퍼가 비어 있고 완전히 열려 있는지 확인하세요.')
        if self.project and (self.task == 'scan' and self.motion_detail == 'scan' or
                             self.task == 'execute' and self.motion_detail.startswith('분류 이송 |')):
            self.proc.write((token+'\n').encode())
            return
        if self.project:
            self.cancel()
            self.report('자동 운전 중 예상하지 못한 동작 요청 · 중단')
            return
        if self.task == 'execute' and self.motion_detail.startswith('분류 이송'):
            details = self.motion_detail.split('|')[1].strip()
            details += '\n남아 있는 물체의 위치와 목적지의 빈 공간을 확인하세요. 작업대 배치 재검사는 꺼져 있습니다.'
            if '바닥면' in self.motion_detail:
                details += '\n물체를 회전하는 동안 미끄러짐과 낙하 위험을 확인하세요.'
        elif self.task == 'execute' and '바닥면' in self.motion_detail:
            details += '\n' + self.motion_detail.split('|')[0] + '\n물체를 들어 돌리는 동안 미끄러짐과 낙하 위험을 확인하세요.'
        if self.task == 'scan':
            details += '\n정면 → 우측 → 오른쪽 라벨 → 상단 → 좌측 → 왼쪽 라벨 → 정면 복귀\n직행이 어려우면 30·60 mm 위를 경유하거나 그 높이에서 촬영합니다.\n복귀 오차가 크면 촬영 정면으로 저속 미세 조정을 한 번 수행합니다.'
        if self.task in JAW_ACTIONS:
            details = ('물체를 잡고 있다면 열 때 떨어질 수 있습니다. 물체가 받쳐져 있는지 확인하세요.'
                       if self.task == 'jaw_open' else '손가락과 케이블이 그리퍼 사이에 없는지 확인하세요.')
            details += '\n로봇팔이 정지해 있는지 확인하세요. 전송된 개폐 명령은 취소할 수 없습니다.'
        else:
            details += '\nRViz 경로와 주변 사람·장애물·케이블, 비상정지 조작 가능 여부를 확인하세요.'
        box = QMessageBox(QMessageBox.Warning, ACTION_NAMES[self.task]+' · 실물 동작', details)
        yes = box.addButton('확인 후 실물 동작', QMessageBox.AcceptRole)
        no = box.addButton('취소', QMessageBox.RejectRole)
        box.setDefaultButton(no)
        box.setEscapeButton(no)
        proc = self.proc
        box.exec_()
        if self.proc is proc and self.task and not self.cancelled:
            if box.clickedButton() == yes:
                proc.write((token+'\n').encode())
            else:
                self.cancel()

    def cancel(self):
        self.cancelled = True
        self.stop.setEnabled(False)
        self.supply_timer.stop()
        if not self.task:
            self.project = False
            self.controls()
            self.report('공급 대기 중단')
            return
        self.proc.write(b'stop\n')
        self.report('확인 중단 · 이미 전송한 개폐 명령은 계속될 수 있습니다.' if self.task in JAW_ACTIONS
                    else '중단 요청 전송 · 정지 상태를 현장에서 확인하세요.')

    def finished(self, code, status=QProcess.NormalExit):
        self.read()
        task = self.task
        self.proc.deleteLater()
        if self.cancelled or code or status != QProcess.NormalExit:
            self.ready = False
            reason = self.error or ('사용자 요청' if self.cancelled else '작업 로그 확인')
            if self.rendering and self.folder and not self.cancelled:
                self.tabs.setCurrentIndex(1)
                if self.viewport is not None:
                    self.viewport.hide()
                    self.tools.hide()
                    self.picture.show()
                self.picture.display(message='복원 중단 · '+Path(self.folder).name+'\n'+reason)
                self.report('복원 중단  |  '+reason)
            else:
                self.stage(0)
                self.report('중단  |  '+reason)
        elif task in ('scan', 'review'):
            self.ready = task == 'scan' and bool(self.folder) and 3 in self.images
            self.tabs.setCurrentIndex(1)
            self.sub.setCurrentIndex(3)
            self.show_result()
            self.stage(4)
            message = '복원 완료' if self.ready else '열람 전용'
            if self.warning:
                if '정면 복귀 미확인' not in self.warning:
                    message += ' · 정면 복귀 미확인'
                message += ' · ' + self.warning
            self.report(Path(self.folder).name + '  ·  ' + message)
        else:
            if task == 'execute':
                self.stage(0)
                if any('bottom_frames' in row for row in self.panel.rows):
                    self.tabs.setCurrentIndex(1)
                    self.sub.setCurrentIndex(5)
            self.report(ACTION_NAMES.get(task, '모의 적재' if task=='simulate' else '공급 확인')+' 완료')
        self.task = None
        self.advance(task, not self.cancelled and not code and status == QProcess.NormalExit)
        self.controls()

    def closeEvent(self, event):
        if self.task or self.project:
            event.ignore()
            self.report('작업 종료 후 창을 닫아주세요.')
            return
        self.feeds.requestInterruption()
        if self.feeds.isRunning() and not self.feeds.wait(2000):
            event.ignore()
            return
        event.accept()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--review', nargs='?', const='', help='실물 제어 없이 최근 또는 지정한 스캔 열람')
    options = parser.parse_args()
    app = QApplication([sys.argv[0]])
    app.setStyleSheet(STYLE)
    window = Console(options.review)
    window.show()
    sys.exit(app.exec_())
