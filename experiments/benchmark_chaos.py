"""P7 CPU step replay; one complete stream per condition, no synthetic detections.

Time is source-frame time unless explicitly ms of processing. JSON lines on stdout
contain window summaries; --output writes all per-frame curves to a NEW file.
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.cpp_bridge import CppCoreEngine, RtTelemetryP7
from experiments.tracking_metrics import read_labels, iou

VIDEO = ROOT / 'data/test_videos/102.mp4'
MODEL = ROOT / 'models/polyp_best_int8_qdq.onnx'
START = 44
STABLE = 3
LEVELS = {'control': [0], 'blur': [9, 23, 51], 'glare': [22, 58, 105],
          'wash': [16, 48, 64], 'cpu': [2, 4, 7]}


def perturb(image, kind, strength, offset):
    if kind == 'blur':
        return cv2.blur(image, (strength, 1))
    if kind == 'glare':
        # Short moving pulses of specular clipping, not injected detector boxes.
        if offset % 5 < 2:
            cv2.circle(image, (310 + round(65 * np.sin(offset / 6)), 285),
                       strength, (255, 255, 255), -1, cv2.LINE_AA)
        return image
    if kind == 'wash':
        # Full replacement: no underlying lesion pixels or inherited positive labels.
        h, w = image.shape[:2]
        y, x = np.ogrid[:h, :w]
        water = 187 + 36 * np.cos(x / 31 + y / 68 + offset * .6) + 20 * np.sin(y / 18 - offset)
        return cv2.merge([np.clip(water + c, 0, 255).astype(np.uint8) for c in (22, 8, 0)])
    return image


def make_video(path, kind, strength, end):
    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), fps, (560, 480))
    try:
        if not cap.isOpened() or not writer.isOpened() or fps <= 0:
            raise RuntimeError('Cannot prepare lossless replay')
        n = 0
        while True:
            ok, image = cap.read()
            if not ok:
                break
            if START <= n < end:
                image = perturb(image, kind, strength, n - START)
            writer.write(image)
            n += 1
        if n != 242:
            raise RuntimeError(f'Expected 242 frames, got {n}')
        return fps, n
    finally:
        cap.release()
        writer.release()


def burn(active, done, ready):
    ready.set()
    x = 1
    while not done.is_set():
        if not active.wait(.05):
            continue
        for _ in range(20000):
            x = (x * 33 + 17) % 1000003


@contextmanager
def contention(count):
    ctx = mp.get_context('spawn')
    active, done = ctx.Event(), ctx.Event()
    workers = []
    try:
        for _ in range(count):
            ready = ctx.Event()
            p = ctx.Process(target=burn, args=(active, done, ready), daemon=True)
            p.start()
            workers.append(p)
            if not ready.wait(30):
                raise RuntimeError('CPU worker did not initialize')
        yield active
        if any(not p.is_alive() for p in workers):
            raise RuntimeError('CPU worker ended prematurely')
    finally:
        done.set()
        active.set()
        for p in workers:
            p.join(2)
            if p.is_alive():
                p.terminate()
                p.join()
            p.close()


def sustained(rows, start, predicate):
    """Zero-based delay to first frame of three consecutive successes."""
    for i in range(start, len(rows) - STABLE + 1):
        if all(predicate(row) for row in rows[i:i + STABLE]):
            return i - start
    return None


def false_events(rows, indices, fps):
    previous, events = -2, 0
    for i in sorted(indices):
        if rows[i]['ids']:
            events += i != previous + 1
            previous = i
    seconds = len(indices) / fps
    return dict(seconds=seconds, events=events if seconds else None,
                fpm=round(60 * events / seconds, 3) if seconds else None)


def distribution(values):
    return [round(float(v), 6) for v in np.percentile(values, [50, 95, 99, 100])]


def summarize(rows, end, fps, labels, wash):
    window = rows[START:end]
    prior = rows[START - 1]
    original = prior['primary'] if prior['primary'] in prior['ids'] else None
    peak = max(r['level'] for r in window)
    negatives = [i for i, box in labels.items() if box is None and not (wash and START <= i < end)]
    positives = [i for i, box in labels.items() if box is not None and START <= i < end and not wash]
    lost = original is not None and any(original not in r['ids'] for r in window)
    phi = [r['phi_ms'] for r in rows]
    # Only a new HSV gallery event with the original observed identity is credited.
    gallery = next((i - end for i in range(end, len(rows)) if original in rows[i]['gallery_ids']), None)
    return dict(n=len(rows), window=[START, end], window_n=len(window),
                quality_bad=sum(r['bad'] for r in window),
                measured=sum(bool(r['ids']) for r in window),
                labeled_positives=len(positives), matched=sum(rows[i]['matched'] for i in positives),
                filtered=rows[end - 1]['noise'] - prior['noise'], filtered_total=rows[-1]['noise'],
                real_negative=false_events(rows, negatives, fps),
                window_negative=false_events(rows, [i for i in negatives if START <= i < end], fps),
                synthetic_negative=false_events(rows, range(START, end) if wash else [], fps),
                original=original, lost=lost, hsv=rows[-1]['hsv'] - prior['hsv'],
                gallery=rows[-1]['gallery'] - prior['gallery'], gallery_delay=gallery,
                same_id_delay=sustained(rows, end, lambda r: original in r['ids']) if lost else None,
                measured_delay=sustained(rows, end, lambda r: bool(r['ids'])),
                quality_delay=sustained(rows, end, lambda r: not r['bad']),
                governor=[prior['level'], peak, rows[-1]['level']],
                governor_delay=sustained(rows, end, lambda r: not r['level']) if peak else None,
                latency_ms=distribution([r['ms'] for r in window]),
                phi_ms=distribution(phi), phi_over=sum(t >= .15 for t in phi),
                masked=sum(r['masked'] for r in rows))


def run(kind, strength, directory, target):
    end = START + (strength if kind == 'wash' else 64)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / 'source.avi'
        cases = Path(tmp) / 'cases'
        fps, n = make_video(path, kind, strength, end)
        try:
            labels = read_labels(VIDEO, 560, 480, n)
        except FileNotFoundError:
            labels = {}
        rows, cpu = [], []
        with contention(strength if kind == 'cpu' else 0) as active, CppCoreEngine(
                MODEL, 560, 480, render_annotations=False, ep='cpu', threads=4,
                phi_mask='auto', mine_dir=cases, latency_target_ms=target) as core:
            core.start(path)
            psutil.cpu_percent()
            for i in range(n):
                if i in (START, end):
                    cpu.append(psutil.cpu_percent())
                    if kind == 'cpu':
                        active.set() if i == START else active.clear()
                core.step()
                if core.poll_latest_view().frame_index != i:
                    raise RuntimeError('Source frame skipped')
                t = core.telemetry()
                if not isinstance(t, RtTelemetryP7):
                    raise RuntimeError('P7 required')
                observed = [tr for tr in core.tracks() if tr.observed]
                label = labels.get(i) if not (kind == 'wash' and START <= i < end) else None
                matched = label is not None and any(iou(label, (tr.x1,tr.y1,tr.x2,tr.y2)) >= .5 for tr in observed)
                rows.append(dict(index=i, source_ms=round(i * 1000 / fps, 3),
                                 phase='pre' if i < START else 'injection' if i < end else 'recovery',
                                 primary=t.primary_track_id, ids=[tr.id for tr in observed],
                                 matched=matched, bad=bool(t.is_degraded), level=t.governor_level,
                                 noise=t.filtered_noise, hsv=t.reid_recoveries, gallery=t.gallery_recoveries,
                                 gallery_ids=[], ms=round(t.last_total_ms, 4), phi_ms=t.phi_mask_ms,
                                 masked=t.phi_masked_regions))
            cpu.append(psutil.cpu_percent())
            core.stop()
            stats = core.mining_stats()
            device = core.ep_device_label
        for meta in cases.glob('case_*/metadata.json'):
            event = json.loads(meta.read_text())
            if event['event'] == 'hsv_gallery_recovery':
                rows[event['current']['frame_index']]['gallery_ids'].append(event['track_id'])
        if stats[0] != len(list(cases.glob('case_*/metadata.json'))):
            raise RuntimeError('Mining completion count mismatch')
        result = summarize(rows, end, fps, labels, kind == 'wash')
        result.update(kind=kind, strength=strength, cpu_pct=cpu, mining=stats, fps=fps, device=device)
        return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New NDJSON file; defaults to a timestamped experiments/p7_chaos_*.jsonl')
    parser.add_argument('--target-ms', type=float, default=60, help='Fixed governor processing target')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if not np.isfinite(args.target_ms) or args.target_ms <= 0:
        parser.error('--target-ms must be positive and finite')
    path = args.output or ROOT / 'experiments' / (
        'p7_chaos_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.jsonl')
    metadata = dict(target_ms=args.target_ms, threads=4, cores=os.cpu_count(), stable=STABLE,
                    quantiles=[50,95,99,100], window='[start,end)', steps='unpaced',
                    units='blur horizontal pixels; glare radius px (2/5 frames); wash frames; cpu children',
                    cpu_pct='pre/window/post', mining='completed/dropped/errors',
                    governor='pre/window peak/final', delay='source frames after window',
                    phi_mask='auto', model=MODEL.name, video=VIDEO.name,
                    fpm='observed-track episode on explicitly labeled negative source time only; wash is synthetic')
    print(json.dumps(metadata))
    print('curves_file=' + path.name, flush=True)
    timings = []
    output = path.open('x', encoding='utf8')
    try:
        print(json.dumps(dict(metadata=metadata)), file=output, flush=True)
        with tempfile.TemporaryDirectory(prefix='rt-chaos-') as directory:
            for kind, levels in LEVELS.items():
                for strength in levels:
                    summary, rows = run(kind, strength, directory, args.target_ms)
                    print(json.dumps(summary, allow_nan=False), flush=True)
                    print(json.dumps(dict(summary=summary, rows=rows), allow_nan=False), file=output, flush=True)
                    timings.extend(r['phi_ms'] for r in rows)
        totals = dict(n=len(timings), phi_ms=distribution(timings),
                      phi_over=sum(t >= .15 for t in timings))
        print(json.dumps(totals))
        print(json.dumps(dict(totals=totals)), file=output, flush=True)
    finally:
        output.close()


if __name__ == '__main__':
    main()
