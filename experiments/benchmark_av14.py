"""AV-14: matched FIFO configurations, GT primary-box coverage and direct tensor probe."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import fmean
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.benchmark_av8 import VIDEO, MODEL
from experiments.benchmark_av10 import digest_file
from experiments.run_ablation import CPP_CLI, CPP_COUNTERS, TEST_FRAMES, run_cpp_case, validate_av14
from experiments.tracking_metrics import read_labels, iou

PROBE = CPP_CLI.with_name('av14_probe.exe')
FRAMES = TEST_FRAMES[VIDEO.name]


def evaluate(rows, labels):
    """A coasting box may sustain localization but is never a CNN observation."""
    centers, matched, primary = {}, {}, {}
    observed = 0
    for i, row in enumerate(rows):
        track = int(row['primary_track_id'])
        if not track:
            continue
        primary[i] = track
        box = tuple(float(row['primary_' + k]) for k in ('x1', 'y1', 'x2', 'y2'))
        centers[i] = [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2]
        if labels.get(i) and iou(box, labels[i]) >= .5:
            matched[i] = track
            observed += int(row['primary_track_measured'])
    # LDPolypVideo annotations are sparse; continuity is a property of output,
    # not a ground-truth identity score. Never bridge a gap without a primary.
    adjacent = [primary[i] == primary[i-1] for i in primary if i-1 in primary]
    positive = sum(bool(box) for box in labels.values())
    return {'positive_frames': positive, 'primary_frames': len(centers), 'observed_frames': observed,
            'matched_frames': len(matched), 'matched_coverage_pct': 100 * len(matched) / positive,
            'observed_coverage_pct': 100 * observed / positive, 'adjacent_primary_pairs': len(adjacent),
            'same_id_pairs': sum(adjacent), 'id_retention_pct': 100 * sum(adjacent) / len(adjacent) if adjacent else None,
            'id_switches': int(rows[-1]['id_switches']), 'centers': centers}


def fifo(directory, labels, accelerated):
    directory.mkdir()
    settings = ('auto', '0.5', 'on', '2', 'auto') if accelerated else ('1', '1', 'off', '1', 'd3d11')
    interval, scale, reuse, stride, backend = settings
    args = ('--ep', 'cpu', '--threads', '2', '--demuxer', 'ffmpeg', '--clock-domain', 'file',
            '--gpu-preprocess', backend, '--gpu-async', 'on', '--phi-mask', 'off', '--stream-codec', 'h264',
            '--clip-dir', str(directory / 'fifo'), '--audio-source', 'synthetic', '--async-media', 'off',
            '--burn-osd', 'on', '--osd-simd', 'on', '--no-governor', '--no-stage2', '--flow-scale', scale,
            '--flow-reuse', reuse, '--hsv-stride', stride, '--detect-interval', interval)
    run = run_cpp_case('cpp_fifo', VIDEO, MODEL, directory, args)
    rows, result = run['frames'], run['av14']
    if (any(run[key] for key in CPP_COUNTERS) or run['frames_captured'] != FRAMES or len(rows) != FRAMES or
            any(int(row['frame_index']) != i or row['osd_enabled'] != '1' or float(row['osd_compose_ms']) <= 0 or
                int(row['phi_masked_regions']) or int(row['encode_dropped_frames']) or
                int(row['yuv_direct_preprocess_active']) != accelerated or int(row['gpu_preprocess_active']) == accelerated
                for i, row in enumerate(rows))):
        raise ValueError('FIFO loss, noncomposited output or preprocessing fallback')
    skipped = []
    for i, row in enumerate(rows):
        if int(row['infer_skipped']):
            if (i == 0 or float(row['infer_ms']) != 0 or int(row['detections']) or int(row['primary_track_measured']) or
                    not int(row['primary_track_id']) or int(row['withdrawal_status']) == 2 or
                    (len(skipped) >= 2 and skipped[-2] == i - 2)):
                raise ValueError(f'Invalid prediction at frame {i}')
            skipped.append(i)
    if len(skipped) != result['infer_skipped_frames'] or sum(int(row['features_reused']) for row in rows) != result['track_feature_reused_frames']:
        raise ValueError('Per-frame and P21 counters disagree')
    return {**result, **evaluate(rows, labels), 'frames_captured': FRAMES, 'frames_inferred': FRAMES - len(skipped),
            'effective_fps': run['effective_fps'], 'skipped_indices': skipped, 'decoder': rows[0]['demuxer_backend'],
            'flow_scale': float(scale), 'hsv_stride': int(stride), 'reuse_features': accelerated}


def compare(a, b):
    common = sorted(a.keys() & b.keys())
    errors = sorted(math.dist(a[i], b[i]) for i in common)
    if not errors:
        raise ValueError('No paired primary boxes')
    return {'paired_frames': len(errors), 'center_mean_px': fmean(errors),
            'center_p95_px': errors[math.ceil(.95 * len(errors)) - 1], 'center_max_px': max(errors)}


def main():
    if len(sys.argv) != 1:
        raise SystemExit('Usage: benchmark_av14.py')
    labels = read_labels(VIDEO, 560, 480, FRAMES)
    with tempfile.TemporaryDirectory(prefix='endoscope_av14_') as temporary:
        root = Path(temporary)
        baseline = fifo(root / 'baseline', labels, False)
        accelerated = fifo(root / 'accelerated', labels, True)
        native = subprocess.run([PROBE, VIDEO], cwd=root, capture_output=True, timeout=120)
        if native.returncode:
            raise RuntimeError(native.stderr.decode(errors='replace'))
    now = datetime.now(timezone.utc)
    result = {'experiment': 'av14', 'source_clip': VIDEO.stem, 'requested_frames': FRAMES,
              'measured_at_utc': now.isoformat(), 'native': json.loads(native.stdout),
              'schedule': 'association-handoff',
              'baseline': baseline, 'accelerated': accelerated,
              'comparison': compare(baseline['centers'], accelerated['centers']),
              'sha256': {path.relative_to(ROOT).as_posix(): digest_file(path) for path in (VIDEO, MODEL, PROBE, CPP_CLI)}}
    validate_av14(result)
    archive = ROOT / 'experiments' / now.strftime('av14_%Y%m%dT%H%M%S%fZ.json')
    with archive.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    print(archive.relative_to(ROOT).as_posix())
    for sample in (baseline, accelerated):
        print({k: v for k, v in sample.items() if k not in ('centers', 'skipped_indices')})
    print(result['comparison'], result['native'])


if __name__ == '__main__':
    main()
