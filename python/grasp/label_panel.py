"""Qt presentation of scan labels and live detection, independent of robot controls."""
import base64
import time

from PyQt5.QtCore import Qt, QThread, QSize, QRect, QPoint
from PyQt5.QtGui import QImage, QPixmap, QIcon, QColor, QPainter, QPen
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel,
                             QListWidget, QListWidgetItem, QComboBox)

GROUPS = {'N': ('일반', '#58bdff'), 'H': ('중량', '#ffd051'), 'F': ('취급주의', '#ff8382')}
VIEWS = {'worktable': '작업대', 'front': '정면', 'left': '좌측', 'right': '우측', 'top': '상단',
         'label_right': '오른쪽 재검사', 'label_left': '왼쪽 재검사'}


class LiveLabels(QThread):
    """Consume the newest image per camera without queuing up old RGB frames."""
    def __init__(self, frames):
        super().__init__()
        self.frames = frames
        self.results = {}
        self.enabled = True
        self.initialized = False
        self.error = ''

    @staticmethod
    def bgr(img):
        import cv2
        import numpy as np
        buf = img.constBits()
        buf.setsize(img.sizeInBytes())
        rgb = np.ndarray((img.height(), img.width(), 3), np.uint8, buf,
                         strides=(img.bytesPerLine(), 3, 1))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    @staticmethod
    def update_tracks(previous, stamp, bgr, hits):
        import cv2
        from scan_labels import overlaps
        # Keep a short-lived patch per sticker, including separate copies of one code.
        tracks = []
        for hit in hits:
            x, y, w, h = cv2.boundingRect(hit.quad)
            if x < 0 or y < 0 or x+w > bgr.shape[1] or y+h > bgr.shape[0]:
                continue
            tracks.append((stamp, hit, bgr[y:y+h, x:x+w].copy()))
        for seen, old, patch in previous:
            if stamp-seen < .8 and not any(overlaps(old.quad, hit.quad) for hit in hits):
                tracks.append((seen, old, patch))
        return tracks

    @staticmethod
    def overlay(img, stamp, tracks):
        if not tracks:
            return img
        import cv2
        import numpy as np
        from dataclasses import replace
        from scan_labels import annotate, overlaps
        bgr = LiveLabels.bgr(img)
        hits = []
        for seen, hit, patch in tracks:
            if not 0 <= stamp-seen < .8:
                continue
            if stamp != seen:
                # Only bridge missed detections while the sticker is still visible.
                x, y, w, h = cv2.boundingRect(hit.quad)
                left, top = max(0, x-14), max(0, y-14)
                region = bgr[top:y+h+14, left:x+w+14]
                if region.shape[0] < h or region.shape[1] < w:
                    continue
                scores = cv2.matchTemplate(region, patch, cv2.TM_CCOEFF_NORMED)
                _, score, _, (u, v) = cv2.minMaxLoc(scores)
                if score < .78:
                    continue
                offset = np.float32([left+u-x, top+v-y])
                hit = replace(hit, quad=hit.quad+offset)
            if not any(overlaps(hit.quad, other.quad) for other in hits):
                hits.append(hit)
        if not hits:
            return img
        rgb = cv2.cvtColor(annotate(bgr, hits), cv2.COLOR_BGR2RGB)
        return QImage(rgb.data, img.width(), img.height(), rgb.strides[0], QImage.Format_RGB888).copy()

    def run(self):
        try:
            import cv2
            from scan_labels import detector, worktable_hits, wrist_hits
            # Keep OpenCV from spawning a second CPU pool alongside ROS and Qt.
            cv2.setNumThreads(1)
            model = detector()
            self.initialized = True
            last = {}
            while not self.isInterruptionRequested():
                if not self.enabled:
                    self.results.clear()
                    self.msleep(50)
                    continue
                for i in (0, 1):
                    stamp, img = self.frames.get(i, (None, None))
                    if img is None or stamp == last.get(i) or time.monotonic()-stamp > .5:
                        continue
                    last[i] = stamp
                    bgr = self.bgr(img)
                    hits = worktable_hits(model, bgr) if i == 0 else wrist_hits(model, bgr)
                    previous = self.results.get(i, (0, ()))[1]
                    self.results[i] = stamp, self.update_tracks(previous, stamp, bgr, hits)
                self.msleep(5)
        except Exception as exc:
            self.error = str(exc)


def caption(code):
    if code == 'N0':
        return '일반(무라벨)', GROUPS['N'][1]
    if code == 'unknown':
        return '미확인', '#afbac7'
    if code == 'conflict':
        return '판정 불일치', '#ffc463'
    name, color = GROUPS[code[0]]
    return f'{code} · {name}', color


def thumbnail(hit):
    pix = QPixmap()
    pix.loadFromData(base64.b64decode(hit['jpeg']))
    return pix


class LabelPanel(QWidget):
    def __init__(self):
        super().__init__()
        self.setFixedWidth(292)
        self.rows = []
        self.icons = {}
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 0, 0, 0)
        self.title = QLabel()
        layout.addWidget(self.title)
        self.listing = QListWidget()
        self.listing.setIconSize(QSize(46, 46))
        self.listing.setStyleSheet('''
            QListWidget {background:#171c22;border:0;outline:0;}
            QListWidget::item {padding:7px;border:1px solid #303b46;border-radius:6px;}
            QListWidget::item:selected {border:1px solid #62f2d2;background:#203839;}
        ''')
        layout.addWidget(self.listing, 1)
        self.detail = QLabel()
        layout.addWidget(self.detail)
        pair = QHBoxLayout()
        layout.addLayout(pair)
        self.photos = []
        for text in ('Worktable', 'Wrist'):
            col = QVBoxLayout()
            photo = QLabel()
            photo.setFixedSize(132, 98)
            photo.setAlignment(Qt.AlignCenter)
            photo.setStyleSheet('background:#1c232b;color:#91a0ab;border-radius:5px')
            col.addWidget(photo)
            col.addWidget(QLabel(text), 0, Qt.AlignCenter)
            self.photos.append(photo)
            pair.addLayout(col)
        self.views = QComboBox()
        layout.addWidget(self.views)
        self.views.currentIndexChanged.connect(self.update_photos)
        self.listing.currentRowChanged.connect(self.select)
        self.set_data({})

    def set_data(self, data):
        self.listing.clear()
        self.rows = data.get('objects', [])
        self.icons.clear()
        count = sum(r['code'] not in ('unknown', 'conflict') for r in self.rows)
        self.title.setText(f'<b>라벨 검사　 {count} / {len(self.rows)}</b>')
        self.title.setToolTip(data.get('error', '물체별 라벨 확인 수'))
        for row in self.rows:
            hits = row['hits']
            cameras = {h['view'] == 'worktable' for h in hits}
            name, color = caption(row['code'])
            camera_text = ('작업대 ✓' if True in cameras else '작업대 —') + ('    손목 ✓' if False in cameras else '    손목 —')
            if row.get('assumed_normal'):
                camera_text = f"바닥면 검사 {row['bottom_frames']}장 · 미확인 → 일반"
            elif row['code'] == 'N0':
                camera_text = f"바닥면 검사 {row.get('bottom_frames', 0)}장 · 라벨 미검출"
            item = QListWidgetItem(f"물체 {row['id']}   {name}\n{camera_text}")
            item.setForeground(QColor(color))
            winning = [h for h in hits if h['code'] == row['code']]
            if winning:
                icon = thumbnail(max(winning, key=lambda h: h['similarity']))
                self.icons[row['id']] = icon
                item.setIcon(QIcon(icon))
            self.listing.addItem(item)
        if self.rows:
            self.listing.setCurrentRow(0)
        else:
            self.detail.setText('검사 실패' if data.get('error') else '스캔 결과 대기 중')
            self.views.clear()
            for photo in self.photos:
                photo.setText('—')

    def select(self, index):
        if index < 0:
            return
        row = self.rows[index]
        details = f"물체 {row['id']} · 검출 영상"
        if 'bottom_frames' in row:
            details = f"물체 {row['id']} · 바닥면 검사 {row['bottom_frames']}장"
        elif row.get('retry_view'):
            details += ' · ' + VIEWS[row['retry_view']]
        work = [h for h in row['hits'] if h['view'] == 'worktable']
        if len(work) == 1 and 'total_frames' in work[0]:
            details += f"  |  작업대 {work[0]['detected_frames']}/{work[0]['total_frames']}장"
        self.detail.setText(details)
        self.views.blockSignals(True)
        self.views.clear()
        self.fixed = None
        for hit in sorted(row['hits'], key=lambda h: (h['code'] != row['code'], -h['similarity'])):
            if hit['view'] == 'worktable':
                self.fixed = self.fixed or hit
            else:
                self.views.addItem(f"손목 {VIEWS[hit['view']]} · {hit['code']} · 유사도 {hit['similarity']:.2f}", hit)
        self.views.blockSignals(False)
        self.views.setVisible(self.views.count() > 0)
        self.update_photos()

    def update_photos(self):
        for photo, hit in zip(self.photos, (self.fixed, self.views.currentData())):
            if hit:
                photo.setPixmap(thumbnail(hit).scaled(photo.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
                photo.setToolTip(f"{hit['code']} · 유사도 {hit['similarity']:.2f}")
            else:
                photo.setText('미검출')
                photo.setToolTip('')


class Badges(QWidget):
    """Transparent overlay, in the same logical pixels as the GL viewport."""
    def __init__(self, viewport, panel):
        super().__init__(viewport)
        self.panel = panel
        self.compact = False
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_TranslucentBackground)
        panel.listing.currentRowChanged.connect(self.update)
        self.hide()

    def paintEvent(self, event):
        if not self.parent().data:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        font = painter.font()
        font.setBold(True)
        painter.setFont(font)
        taken = []
        for i, row in enumerate(self.panel.rows):
            x, y = self.parent().project(row['anchor'])
            if not self.rect().contains(x, y):
                continue
            name, color = caption(row['code'])
            selected = self.compact and self.panel.listing.currentRow() == i
            w, h = (36, 34) if self.compact else (158, 56)
            left = min(max(3, x-w//2), self.width()-w-3)
            for offset in (-h-65, 60, -2*h-74, h+70, -3*h-82):
                box = QRect(left, min(max(3, y+offset), self.height()-h-3), w, h)
                if not any(box.intersects(old) for old in taken):
                    break
            taken.append(box)
            painter.setPen(QPen(QColor('#65f5d1' if selected else color), 1.5))
            painter.drawLine(box.center(), QPoint(x, y))
            painter.setBrush(QColor('#65f5d1' if selected else '#141b23'))
            painter.drawRoundedRect(box, 8, 8)
            painter.setPen(QColor('#092223' if selected else '#f4f7fa'))
            if self.compact:
                painter.drawText(box, Qt.AlignCenter, str(row['id']))
            else:
                icon = self.panel.icons.get(row['id'])
                if icon:
                    painter.drawPixmap(box.x()+7, box.y()+7, 42, 42, icon)
                else:
                    painter.drawText(box.adjusted(0, 0, -108, 0), Qt.AlignCenter, 'N' if row['code'] == 'N0' else '?')
                painter.drawText(box.x()+56, box.y()+22, f"물체 {row['id']}")
                painter.setPen(QColor(color))
                painter.drawText(box.x()+56, box.y()+44, name)
        painter.end()
