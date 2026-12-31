"""AV-15: three sequential, lossless FIFO passes over the AV-14 clip."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.benchmark_av8 import MODEL, VIDEO
from experiments.benchmark_av10 import digest_file
from experiments.benchmark_av14 import FRAMES, evaluate
from experiments.run_ablation import (AV15_VARIANTS, CPP_CLI, CPP_COUNTERS, av15_comparisons,
                                      av15_ranks, run_cpp_case, validate_av15)
from experiments.tracking_metrics import read_labels


def capture(directory, arm, kalman=False):
    directory.mkdir()
    interval, spin = AV15_VARIANTS[arm]
    fast = interval == 'auto'
    scale, reuse, stride, backend = ('0.5', 'on', '2', 'auto') if fast else ('1', 'off', '1', 'd3d11')
    args = ('--ep', 'cpu', '--threads', '2', '--demuxer', 'ffmpeg', '--clock-domain', 'file',
            '--gpu-preprocess', backend, '--gpu-async', 'on', '--phi-mask', 'off', '--stream-codec', 'h264',
            '--clip-dir', str(directory / 'fifo'), '--audio-source', 'synthetic', '--async-media', 'off',
            '--burn-osd', 'on', '--osd-simd', 'on', '--no-governor', '--no-stage2', '--flow-scale', scale,
            '--flow-reuse', reuse, '--hsv-stride', stride, '--detect-interval', str(interval), '--ort-spin', str(spin))
    run = run_cpp_case('cpp_fifo', VIDEO, MODEL, directory,
                       (*args, '--kalman-track', str(int(kalman)), '--fused-frontend', '0'))
    rows, telemetry = run['frames'], run['av15']
    if (len(rows) != FRAMES or run['frames_captured'] != FRAMES or any(run[key] for key in CPP_COUNTERS) or
            telemetry['ort_spinning_enabled'] is not bool(spin) or telemetry['detect_interval'] != interval):
        raise ValueError(f'{arm}: FIFO loss or unexpected session settings')
    for i, row in enumerate(rows):
        if (int(row['frame_index']) != i or row['active_ep'] != 'CPUExecutionProvider' or int(row['ep_fallback']) or
                row['clock_domain'] != 'FILE_PTS' or row['demuxer_backend'] != rows[0]['demuxer_backend'] or
                row['osd_enabled'] != '1' or not 0 < float(row['osd_compose_ms']) < math.inf or
                int(row['phi_masked_regions']) or int(row['encode_dropped_frames']) or int(row['stage2_runs']) or
                int(row['ort_spinning_enabled']) != spin or int(row['yuv_direct_preprocess_active']) != fast or
                int(row['gpu_preprocess_active']) != (not fast)):
            raise ValueError(f'{arm}: invalid pipeline state at frame {i}')
        if int(row['infer_skipped']) and (float(row['preprocess_ms']) or int(row['detections']) or
                int(row['primary_track_measured']) or not int(row['primary_track_id']) or int(row['withdrawal_status']) == 2):
            raise ValueError(f'{arm}: invalid prediction at frame {i}')

    return run


def fifo(directory, labels, arm):
    run = capture(directory, arm)
    rows, telemetry = run['frames'], run['av15']
    fast = arm == 'C'
    scale, stride = (0.5, 2) if fast else (1, 1)

    def indices(flag):
        return [i for i, row in enumerate(rows) if int(row[flag])]

    infer = [float(row['infer_ms']) for row in rows]
    return {**telemetry, **evaluate(rows, labels), **{key: run[key] for key in CPP_COUNTERS},
            'frames_captured': run['frames_captured'], 'frames_inferred': FRAMES - telemetry['infer_skipped_frames'],
            'effective_fps': run['effective_fps'], 'decision_span_ns': int(rows[-1]['infer_done_ns']) - int(rows[0]['capture_ns']),
            'pipeline_wall_s': run['pipeline_wall_s'], 'pipeline_wall_fps': FRAMES / run['pipeline_wall_s'],
            'active_ep': rows[0]['active_ep'], 'decoder': rows[0]['demuxer_backend'],
            'flow_scale': float(scale), 'hsv_stride': int(stride), 'reuse_features': fast,
            'encode_dropped_frames': int(rows[-1]['encode_dropped_frames']),
            'frame_indices': [int(row['frame_index']) for row in rows], 'skipped_indices': indices('infer_skipped'),
            'aborted_indices': indices('extrapolation_aborted'), 'reused_indices': indices('features_reused'),
            'queue_wait_ms': [float(row['queue_wait_ms']) for row in rows], 'infer_ms': infer,
            'cnn_infer_ms': av15_ranks(ms for ms, row in zip(infer, rows) if not int(row['infer_skipped']))}


def main():
    if len(sys.argv) != 1:
        raise SystemExit('Usage: benchmark_av15.py')
    labels = read_labels(VIDEO, 560, 480, FRAMES)
    if sum(bool(box) for box in labels.values()) != 29:
        raise ValueError('Expected all 29 labeled positives for 102.mp4')
    with tempfile.TemporaryDirectory(prefix='endoscope_av15_') as temporary:
        runs = {arm: fifo(Path(temporary) / arm, labels, arm) for arm in AV15_VARIANTS}
    now = datetime.now(timezone.utc)
    result = {'experiment': 'av15', 'source_clip': VIDEO.stem, 'requested_frames': FRAMES,
              'measured_at_utc': now.isoformat(), 'runs': runs, 'comparisons': av15_comparisons(runs),
              'sha256': {path.relative_to(ROOT).as_posix(): digest_file(path) for path in (VIDEO, MODEL, CPP_CLI)}}
    validate_av15(result)
    archive = ROOT / 'experiments' / now.strftime('av15_%Y%m%dT%H%M%S%fZ.json')
    with archive.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    print(archive.relative_to(ROOT).as_posix())
    for arm, sample in runs.items():
        print(f"{arm}: {sample['effective_fps']:.3f} FPS, CNN {sample['frames_inferred']}, "
              f"aborts {sample['extrapolation_aborted_frames']}, wait P95 {sample['queue_wait_p95_ms']:.3f} ms, "
              f"CNN P95 {sample['cnn_infer_ms']['p95']:.3f} ms, coverage {sample['matched_frames']}/29")


if __name__ == '__main__':
    main()
