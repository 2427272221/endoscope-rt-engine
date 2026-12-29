"""Offline P5 ablation. Only synthetic masks or supplied pixel labels are ground truth."""
import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from engine.cpp_bridge import CppCoreEngine

BUILD = ROOT / 'cpp_engine/build'
MODEL = ROOT / 'models/polyp_seg_lite.onnx'
METHODS = ('BOX', 'HEURISTIC_ROI', 'ONNX_SEG')


def boundary(mask, width):
    # Erosion sees an explicit zero border, including for a full rectangle.
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=width,
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return mask & (inner == 0)


def mask_metrics(prediction, reference):
    """Foreground Dice, IoU and Boundary IoU at 2% of the evaluation ROI diagonal."""
    p, g = np.asarray(prediction, bool), np.asarray(reference, bool)
    if p.shape != g.shape or p.ndim != 2:
        raise ValueError('expected same-sized 2-D masks')
    size = np.count_nonzero(p) + np.count_nonzero(g)
    if not size:
        return 1., 1., 1.
    overlap = np.count_nonzero(p & g)
    width = max(1, round(.02 * math.hypot(*p.shape)))
    pb, gb = boundary(p, width), boundary(g, width)
    return (2 * overlap / size, overlap / (size - overlap),
            np.count_nonzero(pb & gb) / np.count_nonzero(pb | gb))


def weak_reference(image, box):
    """Box-constrained GrabCut proxy, independent of the training ellipse and both decoders."""
    x, y, w, h = box
    labels = np.zeros(image.shape[:2], np.uint8)
    labels[y:y+h, x:x+w] = cv2.GC_PR_FGD
    if not np.any(labels == cv2.GC_BGD):
        raise ValueError('GrabCut requires padding around the box')
    labels[y+h*2//5:y+h*3//5, x+w*2//5:x+w*3//5] = cv2.GC_FGD
    cv2.grabCut(image, labels, None, None, None, 3, cv2.GC_INIT_WITH_MASK)
    return (labels & 1).astype(bool)


def validation_cases(count, mask_dir):
    from tools.export_lite_seg_onnx import DATA, labeled_rois
    cv2.setRNGSeed(505)
    for stem, image, box, (left, top) in labeled_rois(DATA, 'val', count, 505):
        if mask_dir is None:
            truth = weak_reference(image, box)
        else:
            label = cv2.imread(str(mask_dir / (stem + '.png')), cv2.IMREAD_GRAYSCALE)
            if label is None:
                raise ValueError(f'Missing pixel label for {stem}')
            h, w = image.shape[:2]
            truth = label[top:top+h, left:left+w] > 0
            if truth.shape != (h, w) or not truth.any():
                raise ValueError(f'Invalid full-frame pixel label for {stem}')
        yield image, box, truth


def synthetic_cases(count):
    """Lobulated boundaries, smooth lighting, variable box slack and specular occlusion."""
    rng = np.random.default_rng(521)
    t = np.linspace(0, 2*np.pi, 256, endpoint=False)
    yy, xx = np.mgrid[:200, :240]
    for i in range(count):
        rx, ry = rng.uniform(26, 78), rng.uniform(18, 62)
        radius = 1 + .12*np.sin((3+i%4)*t + rng.uniform(0, 6)) + .06*np.sin(7*t)
        points = np.column_stack((120 + rx*radius*np.cos(t), 100 + ry*radius*np.sin(t)))
        mask = cv2.fillPoly(np.zeros((200, 240), np.uint8), [np.rint(points).astype(np.int32)], 1)
        x, y, w, h = cv2.boundingRect(mask)
        pad = int(rng.integers(0, 6))
        box = (x-pad, y-pad, w+2*pad, h+2*pad)
        base = rng.uniform([40, 55, 100], [85, 105, 170])
        delta = rng.uniform([-26, -35, 12], [18, 12, 70])
        light = 14*np.sin(xx/44 + i) + 12*np.cos(yy/39)
        image = base + light[..., None] + mask[..., None]*delta + rng.normal(0, 5, (200, 240, 3))
        if i % 3 == 0:
            cv2.circle(image, (125, 96), 5, (252, 252, 252), -1)
        image = cv2.GaussianBlur(image.clip(0, 255).astype(np.uint8), (5, 5), 1.2)
        # Same evaluation domain as the real crops, including the outer 12%.
        x, y, w, h = box
        dx, dy = math.ceil(.12*w), math.ceil(.12*h)
        l, t0 = max(0, x-dx), max(0, y-dy)
        crop = np.s_[t0:y+h+dy, l:x+w+dx]
        yield image[crop], (x-l, y-t0, w, h), mask[crop].astype(bool)


def evaluate(cases, model):
    # The native tool emits the actual max component, before polygon decimation.
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        labels, lines = [], []
        for i, (image, box, truth) in enumerate(cases):
            if not cv2.imwrite(str(directory / f'{i}.png'), image):
                raise OSError('cannot write input crop')
            lines.append('%d %d %d %d\n' % box)
            labels.append((box, truth))
        subprocess.run([BUILD / 'segmentation_replay.exe', model.resolve()], cwd=directory,
                       input=''.join(lines), text=True, check=True)
        results = {key: [] for key in METHODS}
        for i, ((x, y, w, h), truth) in enumerate(labels):
            for method in METHODS:
                pred = np.zeros_like(truth)
                if method == 'BOX':
                    pred[y:y+h, x:x+w] = True
                else:
                    raw = cv2.imread(str(directory / f'{i}_{method}.png'), cv2.IMREAD_GRAYSCALE)
                    if raw is None or raw.shape != (h, w):
                        raise ValueError('invalid native mask')
                    pred[y:y+h, x:x+w] = raw > 0
                results[method].append(mask_metrics(pred, truth))
        return results


def fixture_detector(path, channels=6):
    """Constant localizer only; the real native tip finder and segmenter still run."""
    import onnx
    from onnx import helper, numpy_helper
    boxes = np.zeros((1, channels, 2), np.float32)
    boxes[0, :5, 0] = (172, 208, 116, 116, .97)
    if channels >= 6:
        boxes[0, :6, 1] = (277, 208, 132, 140, .25, .96)
    node = helper.make_node('Constant', [], ['out'], value=numpy_helper.from_array(boxes))
    graph = helper.make_graph([node], 'fixture', [
        helper.make_tensor_value_info('rgb', onnx.TensorProto.FLOAT, [1, 3, 416, 416])
    ], [helper.make_tensor_value_info('out', onnx.TensorProto.FLOAT, boxes.shape)])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8), path)


def fixture_video(path, span=70, frames=16):
    image = np.full((416, 416, 3), (60, 80, 140), np.uint8)
    truth = np.zeros((416, 416), np.uint8)
    cv2.circle(truth, (172, 208), 48, 1, -1)
    image[truth > 0] = (50, 65, 225)
    if span:
        for sign in (-1, 1):
            cv2.line(image, (316, 208), (245, 208 + sign*span//2), (202, 209, 213), 4)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), 25, (416, 416))
    if not writer.isOpened():
        raise RuntimeError('cannot create lossless test video')
    try:
        for _ in range(frames):
            writer.write(image)
    finally:
        writer.release()
    return int(truth.sum())


def calibration(model):
    # Separate the scale error from end-to-end errors (tip localization + segmentation).
    with tempfile.TemporaryDirectory() as tmp:
        detector = Path(tmp, 'fixture.onnx')
        fixture_detector(detector)
        for seg in (None, model):
            errors = []
            for span in (36, 48, 60, 70, 84, 96):
                video = Path(tmp, f'{span}.avi')
                pixels = fixture_video(video, span, frames=48)
                with CppCoreEngine(detector, 416, 416, seg_model=seg, latency_target_ms=1000) as core:
                    core.start(video)
                    for _ in range(48):
                        core.step()
                        core.poll_latest_view()
                        t = core.telemetry()
                        if t.physical_area_mm2 > 0:
                            k = 7 / span
                            area = pixels * k**2
                            errors.append((100*abs(t.scale_mm_per_px/k-1),
                                           abs(t.physical_diameter_mm - math.sqrt(4*area/math.pi)),
                                           abs(t.physical_area_mm2 - area)))
                            break
                        time.sleep(.025)
            if not errors:
                raise RuntimeError('No calibration measurements')
            print('calibration', 'ONNX_SEG' if seg else 'HEURISTIC_ROI', f'{len(errors)}/6',
                  'scale MAPE % / diameter MAE mm / area MAE mm2:', np.mean(errors, axis=0).round(4))


def timing(model, repeats):
    variants = {'DISABLED': ['--no-stage2'], 'HEURISTIC_ROI': [], 'ONNX_SEG': ['--seg-model', model]}
    metrics = {name: [] for name in variants}
    with tempfile.TemporaryDirectory() as tmp:
        csv_path, trace = Path(tmp, 'frames.csv'), Path(tmp, 'trace.json')
        for i in range(repeats):
            order = list(variants) if i % 2 == 0 else list(reversed(variants))
            for name in order:
                subprocess.run([BUILD / 'rt_engine_cli.exe', '--mode', 'fifo', '--ep', 'cpu',
                                '--video', 'data/test_videos/102.mp4', '--threads', '4', '--no-governor',
                                '--metrics', csv_path, '--trace', trace, *variants[name]], cwd=ROOT,
                               stdout=subprocess.DEVNULL, check=True)
                with csv_path.open() as stream:
                    rows = list(csv.DictReader(stream))
                if not rows or any(r['seg_backend'] != name for r in rows):
                    raise RuntimeError('unexpected segmentation backend')
                events = json.loads(trace.read_text())['traceEvents']
                worker = [e['dur']/1000 for e in events if e['name'] == 'stage2_refine']
                if name != 'DISABLED' and not worker:
                    raise RuntimeError('no Stage 2 trace events')
                dispatch = [float(r['stage2_dispatch_ms']) for r in rows]
                metrics[name].append([len(rows), len(worker), np.mean(dispatch), np.percentile(dispatch, 95),
                                      np.mean(worker) if worker else 0, np.mean([float(r['infer_ms']) for r in rows]),
                                      sum(int(r['scale_calibrated']) for r in rows)])
    print(f'102.mp4, FIFO CPU 4 threads, {repeats} runs; mean frames/jobs/dispatch ms/p95 ms/worker ms/Stage1 ms/calibrated frames')
    for name, rows in metrics.items():
        print(name, np.mean(rows, axis=0).round(4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seg-model', type=Path, default=MODEL)
    parser.add_argument('--mask-dir', type=Path, help='Optional full-frame binary validation PNGs named by frame stem')
    parser.add_argument('--count', type=int, default=128, help='ROIs per dataset')
    parser.add_argument('--repeats', type=int, default=2)
    args = parser.parse_args()
    if min(args.count, args.repeats) < 1:
        parser.error('count and repeats must be positive')
    cv2.setNumThreads(1)
    model = args.seg_model.resolve()
    if not model.is_file():
        parser.error('export the local segmentation model with tools/export_lite_seg_onnx.py first')
    print('dataset / method / n / Dice / foreground mIoU / Boundary IoU (2% ROI diagonal)')
    for name, cases in [('val-pixel' if args.mask_dir else 'val-weak-GrabCut', validation_cases(args.count, args.mask_dir)),
                        ('synthetic-truth', synthetic_cases(args.count))]:
        for method, values in evaluate(cases, model).items():
            print(name, method, len(values), np.mean(values, axis=0).round(5), flush=True)
    calibration(model)
    timing(model, args.repeats)


if __name__ == '__main__':
    main()
