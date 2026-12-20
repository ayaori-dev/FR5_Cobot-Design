"""Sticker detections for live RGB and the registered, stationary scan views."""
import base64
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera_live.label_camera import DEFAULT_PDF, GROUP_COLORS, LabelDetector, overlaps


SINGLE_VIEW_MIN = .82


def wrist_hits(model, bgr):
    return [h for h in model.detect(bgr, wrist=True) if h.similarity >= SINGLE_VIEW_MIN]


def detector():
    return LabelDetector(DEFAULT_PDF)


def worktable_hits(model, bgr):
    """A second pass makes foreshortened side stickers easier to localize."""
    hits = list(model.detect(bgr))
    stretched = cv2.resize(bgr, None, fx=1., fy=2., interpolation=cv2.INTER_CUBIC)
    for hit in model.detect(stretched):
        if hit.similarity < SINGLE_VIEW_MIN:
            continue
        quad = hit.quad.copy()
        quad[:, 1] = (quad[:, 1]+.5)/2-.5
        if not any(overlaps(existing.quad, quad) for existing in hits):
            hits.append(replace(hit, quad=quad))
    return hits


def earlier_colors(folder):
    """Previous stationary RGBs in the same rectified grid as the object IDs."""
    with np.load(folder/'worktable.npz') as data:
        if 'label_bgr' not in data.files:
            return
        k, d = data['k'].reshape(3, 3), data['d']
        images = data['label_bgr']
    maps = None
    if np.any(d):
        maps = cv2.initUndistortRectifyMap(k, d, None, k, images.shape[2:0:-1], cv2.CV_32FC1)
    for image in images:
        yield cv2.remap(image, *maps, cv2.INTER_LINEAR) if maps else image


def annotate(bgr, detections):
    """Draw only on the frame used by the detector. Scores are template similarity."""
    h, w = bgr.shape[:2]
    used = []
    for hit in detections:
        color = GROUP_COLORS[hit.group]
        quad = np.rint(hit.quad).astype(np.int32)
        cv2.polylines(bgr, [quad], True, color, 2, cv2.LINE_AA)
        text = f'{hit.label_id}  {hit.similarity:.2f}'
        (tw, th), base = cv2.getTextSize(text, 0, .55, 2)
        x, y, width, height = cv2.boundingRect(quad)
        bw, bh = tw+14, th+base+9
        left = max(0, min(x+width//2-bw//2, w-bw))
        for top in [y-bh-2, y+height+2, max(0, min(h-bh, y))]:
            if 0 <= top <= h-bh and not any(abs(left-u)<bw and abs(top-v)<bh for u,v in used):
                break
        used.append((left, top))
        cv2.rectangle(bgr, (left, top), (left+bw, top+bh), color, -1)
        cv2.putText(bgr, text, (left+7, top+th+4), 0, .55, (13, 19, 23), 2, cv2.LINE_AA)
    return bgr


def owner(hit, ids):
    """Match a sticker to a single depth segment, never by left-to-right order."""
    mask = np.zeros(ids.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(hit.quad).astype(np.int32), 1)
    values = ids[mask != 0]
    if not len(values):
        return None
    counts = np.bincount(values)
    counts[0] = 0
    number = int(counts.argmax())
    if counts[number] >= .60*len(values) and counts.sum()-counts[number] <= .10*len(values):
        return number
    return None


def sample(bgr, hit, name):
    x, y, w, h = cv2.boundingRect(hit.quad.astype(np.float32))
    pad = max(w, h)//3
    crop = bgr[max(0,y-pad):y+h+pad, max(0,x-pad):x+w+pad]
    ok, image = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError('라벨 사진 저장 실패')
    return dict(view=name, code=hit.label_id, similarity=round(hit.similarity, 4),
                jpeg=base64.b64encode(image).decode('ascii'))


def winning_label(counts, minimum=1):
    if not counts:
        return 'unknown'
    most = max(counts.values())
    winners = [code for code, n in counts.items() if n == most]
    if len(winners) > 1:
        return 'conflict'
    return winners[0] if most >= minimum else 'unknown'


def frame_counts(hits):
    counts = Counter()
    for hit in hits:
        counts[hit['code']] += hit.get('detected_frames', 1)
    return counts


def verdict(hits):
    return winning_label(frame_counts(hits))


def inspect_labels(frames, clouds, model, colors=()):
    rows = [dict(id=i, anchor=np.asarray(cloud.get_center() if hasattr(cloud, "get_center") else cloud).tolist(), hits=[])
            for i, cloud in enumerate(clouds, 1)]
    for name, (_, matched, rgb, *_) in frames.items():
        if not matched:
            continue
        ids = np.zeros(rgb.shape[:2], np.int32)
        for index, obj in matched.items():
            ids[obj.pixels] = index+1
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if name != 'worktable':
            # Each object and sticker code gets at most one vote per image.
            best = {}
            for hit in wrist_hits(model, bgr):
                number = owner(hit, ids)
                if number is None:
                    continue
                key = number, hit.label_id
                if key not in best or hit.similarity > best[key].similarity:
                    best[key] = hit
            for (number, _), hit in best.items():
                rows[number-1]['hits'].append(sample(bgr, hit, name))
            continue

        # Count independent frames, never duplicate detections on a single frame.
        best, counts = {}, {}
        images = [*colors, bgr]
        for image in images:
            seen = set()
            for hit in worktable_hits(model, image):
                number = owner(hit, ids)
                if number is None:
                    continue
                key = number, hit.label_id
                seen.add(key)
                if key not in best or hit.similarity > best[key][0].similarity:
                    best[key] = hit, image
            for key in seen:
                counts[key] = counts.get(key, 0)+1
        for key, (hit, image) in best.items():
            number, code = key
            count = counts[key]
            if count < 2 and hit.similarity < SINGLE_VIEW_MIN:
                print(f'물체 {number} | {code} 단일 저유사도 검출 보류')
                continue
            record = sample(image, hit, name)
            record.update(detected_frames=count, total_frames=len(images))
            rows[number-1]['hits'].append(record)
            print(f'물체 {number} | 작업대 {code} 검출 {count}/{len(images)}장')
    for row in rows:
        row['code'] = verdict(row['hits'])
        print(f"물체 {row['id']} | 라벨 {row['code']} | 사진별 득표 {dict(frame_counts(row['hits']))}")
    return rows


def save_labels(folder, frames, clouds):
    try:
        from label_retry import merge_views
        model = detector()
        rows = inspect_labels(frames, clouds, model, earlier_colors(folder))
        reference = frames['worktable'][1]
        centers = np.asarray([reference[i].center for i in range(len(rows))])
        merge_views(folder, rows, centers, model)
        prior = folder/'labels.json'
        if prior.is_file():
            try:
                old = json.loads(prior.read_text()).get('objects', [])
                for row, saved in zip(rows, old):
                    if (row['code'] == 'unknown' and 'bottom_frames' in saved
                            and row['id'] == saved['id']
                            and np.linalg.norm(np.asarray(row['anchor'])-saved['anchor']) < .005):
                        for key in ('bare_frames', 'assumed_normal', 'bottom_diagnostic'):
                            if key in saved:
                                row[key] = saved[key]
                        for key in ('code', 'hits', 'bottom_frames'):
                            row[key] = saved[key]
            except (ValueError, KeyError, TypeError):
                print('이전 바닥면 검사 결과를 연결할 수 없습니다.')
        data = dict(objects=rows)
    except (OSError, RuntimeError, ValueError, cv2.error) as error:
        print('라벨 검사 실패 |', error)
        data = dict(objects=[], error=str(error))
    (folder/'labels.json').write_text(json.dumps(data, ensure_ascii=False, indent=2))
