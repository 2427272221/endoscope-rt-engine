"""P6 paired ablations. Print measurements only; never replace published reports."""
import argparse
import csv
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.eval_segmentation import BUILD, fixture_detector

CLI = BUILD / 'rt_engine_cli.exe'
DEPTH = ROOT / 'models/endo_depth_lite.onnx'
DETECTOR = ROOT / 'models/polyp_best_int8_qdq.onnx'
CLIPS = {101: 181, 102: 242, 103: 132, 117: 59}


def run(directory, model, video, *args):
    metrics = directory / 'frames.csv'
    command = [CLI, '--model', model, '--video', video, '--metrics', metrics,
               '--trace', directory / 'trace.json', *args]
    proc = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, text=True,
                          check=True, timeout=300)
    summary = dict(word.split('=', 1) for word in proc.stdout.split() if '=' in word)
    with metrics.open(newline='') as f:
        rows = list(csv.DictReader(f))
    if not rows or len(rows) != int(summary['inferred']):
        raise ValueError('inconsistent result count')
    return summary, rows


def column(rows, key):
    return np.array([float(row[key]) for row in rows])


def benchmark(directory, threads, gpu_id):
    providers = subprocess.check_output([CLI, '--list-eps'], text=True).strip()
    print(providers, 'threads=', threads, flush=True)
    cases = [('cpu', False), ('cpu', True)]
    for ep, provider in [('dml', 'DmlExecutionProvider'), ('openvino', 'OpenVINOExecutionProvider')]:
        if provider in providers.split():
            cases.append((ep, True))
    results = {case: [] for case in cases}
    for index, (clip, expected) in enumerate(CLIPS.items()):
        video = ROOT / f'data/test_videos/{clip}.mp4'
        for ep, binding in (cases if index % 2 == 0 else reversed(cases)):
            info, rows = run(directory, DETECTOR, video, '--mode', 'ring', '--ep', ep,
                             '--gpu-id', str(gpu_id), '--threads', str(threads), '--warmup', '3',
                             *([] if binding else ['--no-io-binding']))
            dropped = sum(int(info[key]) for key in ('overwritten', 'skipped', 'result_overwritten', 'result_skipped'))
            if int(info['captured']) != expected or len(rows) + dropped != expected:
                raise ValueError(f'capture/drop count mismatch: {clip}')
            span = (int(rows[-1]['infer_done_ns']) - int(rows[0]['capture_ns'])) / 1e9
            # The first output may follow a skipped input. Use CLI effective FPS,
            # whose start is the first capture, even when that frame was skipped.
            if int(rows[0]['frame_index']):
                span = len(rows) / float(info['effective_fps'])
            actual = tuple(info[k] for k in ('active_ep', 'ep_device_label', 'ep_fallback',
                                              'io_binding', 'io_binding_fallback'))
            results[ep, binding].append((actual, span, rows))
            print(clip, ep, int(binding), actual, len(rows), round(column(rows, 'infer_ms').mean(), 3), flush=True)
    for case, runs in results.items():
        devices = {r[0] for r in runs}
        if len(devices) != 1:
            raise ValueError(f'mixed sessions; do not aggregate: {devices}')
        rows = [row for _, _, clip_rows in runs for row in clip_rows]
        infer = column(rows, 'infer_ms')
        depth = column(rows, 'depth_ms')
        n = sum(CLIPS.values())
        print(f'{case} actual={devices.pop()} {len(rows)}/{n} infer_ms={infer.mean():.4f} '
              f'p95_ms={np.percentile(infer, 95):.4f} fps={len(rows)/sum(r[1] for r in runs):.4f} '
              f'drop={100*(1-len(rows)/n):.4f}% depth_ms(mean/p95/max)='
              f'{depth.mean():.6f}/{np.percentile(depth,95):.6f}/{depth.max():.6f} '
              f'depth_over_budget={(depth >= .2).sum()}')


def synthetic_video(path, far, seed, count=32):
    """Negative: oscillating wall; positive: contracting distant field with drift."""
    w, h = 560, 480
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, (3*h, 3*w)).astype(np.float32)
    base = cv2.GaussianBlur(base, (15, 15), 3.4)
    base *= 10 / base.std()
    y, x = np.ogrid[-1:1:complex(h), -1:1:complex(w)]
    light = (38 if far else 210) * (1 - .35 * np.minimum(1, x*x + y*y))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'FFV1'), 25, (w, h))
    if not writer.isOpened():
        raise RuntimeError('FFV1 unavailable')
    try:
        for i in range(count):
            scale = .976**i if far else 1.
            # A constant 8 px per-frame drift under repeated 0.976 scaling.
            dx = 8 * (1 - scale) / .024 if far else (-7.5 if i % 2 else 7.5)
            affine = np.array([[scale, 0, w*(.5-1.5*scale) + dx], [0, scale, h*(.5-1.5*scale)]])
            texture = cv2.warpAffine(base, affine, (w, h), borderMode=cv2.BORDER_REFLECT)
            frame = np.clip(light + texture, 0, 255).astype(np.uint8)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
    finally:
        writer.release()


def synthetic(directory):
    detector = directory / 'fixture.onnx'
    fixture_detector(detector, channels=5)
    video = directory / 'flow.avi'
    for far in (False, True):
        samples = {'PROXY': [], 'ONNX': []}
        for seed in (601, 602, 603):
            synthetic_video(video, far, seed)
            for backend, results in samples.items():
                args = ['--depth-model', DEPTH] if backend == 'ONNX' else []
                _, rows = run(directory, detector, video, '--mode', 'fifo', '--ep', 'cpu',
                              '--threads', '1', '--no-stage2', '--no-governor', *args)
                if len(rows) != 32 or any(row['depth_backend'] != backend for row in rows):
                    raise ValueError('incomplete synthetic run')
                results.extend(rows)
        for backend, rows in samples.items():
            # Include initialization and debounce in frame rates; no warm-up cut.
            print('far' if far else 'near', backend, 'n=', len(rows),
                  'raw/adjusted RAPID=', *(int((column(rows, k) == 2).sum())
                    for k in ('raw_withdrawal_status', 'withdrawal_status')),
                  *(f'{k}={column(rows, k).mean():.4f}' for k in ('camera_sweep_px_s',
                    'relative_depth', 'calibrated_sweep_speed', 'axial_motion_score', 'depth_ms')),
                  flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--only', choices=['ep', 'qc'])
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if args.only != 'qc':
            benchmark(Path(tmp), args.threads, args.gpu_id)
        if args.only != 'ep':
            synthetic(Path(tmp))
