"""AV-16: paired native FIFO runs, controlled artifact injection and UDP recovery."""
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

from experiments.benchmark_av10 import digest_file
from experiments.benchmark_av15 import capture, VIDEO, MODEL, FRAMES
from experiments.run_ablation import CPP_CLI, run_cpp_case, av15_ranks
from experiments.tracking_metrics import iou, read_labels

PROBE = CPP_CLI.with_name('av16_probe.exe')
ARMS = ('A0', 'C0', 'A1', 'C1')
TAIL = range(131, 153)


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def localization(boxes, truth):
    # No IoU preselection: even zero-overlap boxes contribute to center error.
    errors = [math.dist(center(boxes[i]), center(truth[i])) for i in truth if i in boxes]
    overlaps = [iou(boxes[i], box) if i in boxes else 0.0 for i, box in truth.items()]
    return dict(gt_pairs=len(errors), gt_positive_frames=len(truth),
                gt_center_mean_px=fmean(errors) if errors else None,
                gt_center_p95_px=av15_ranks(errors)['p95'] if errors else None,
                gt_miou=fmean(overlaps), matched_frames=sum(x >= .5 for x in overlaps))


def drift(reference, candidate, skipped):
    distances = {int(i): math.dist(center(box), center(candidate[i]))
                 for i, box in reference.items() if i in candidate}
    result = {}
    for label, indices in [('all', distances), ('cnn', distances.keys() - set(skipped)), ('tail', TAIL)]:
        values = [distances[i] for i in indices if i in distances]
        result[label + '_pairs'] = len(values)
        result[label + '_p95_px'] = av15_ranks(values)['p95'] if values else None
    return result


def measure(directory, arm):
    run = capture(directory / arm, arm[0], arm[1] == '1')
    rows = run['frames']
    boxes = {str(i): [float(r['primary_' + k]) for k in ('x1', 'y1', 'x2', 'y2')]
             for i, r in enumerate(rows) if int(r['primary_track_id'])}
    return {**run['av16'], 'frames_captured': run['frames_captured'], 'frames_processed': len(rows),
            'active_ep': rows[0]['active_ep'], 'decoder': rows[0]['demuxer_backend'],
            'effective_fps': run['effective_fps'], 'detect_interval': run['av15']['detect_interval'],
            'ort_spinning_enabled': run['av15']['ort_spinning_enabled'], 'boxes': boxes,
            'skipped_indices': [i for i, r in enumerate(rows) if int(r['infer_skipped'])],
            'measured_indices': [i for i, r in enumerate(rows) if int(r['primary_track_measured'])],
            'flagged_indices': [i for i, r in enumerate(rows) if int(r['artifact_flagged'])],
            'artifact_ms': [float(r['artifact_ms']) for r in rows],
            'clear_frame_ratio': float(rows[-1]['clear_frame_ratio']), 'eqi_score': float(rows[-1]['eqi_score'])}


def inject(directory):
    """Hold detector output constant so attenuation is independent of CNN response."""
    import cv2
    import numpy as np
    from experiments.eval_segmentation import fixture_detector

    video, detector = directory / 'injection.avi', directory / 'constant.onnx'
    fixture_detector(detector, channels=5)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'FFV1'), 25, (560, 480))
    if not writer.isOpened():
        raise RuntimeError('FFV1 injection writer unavailable')
    try:
        texture = np.random.default_rng(16).integers(16, 200, (480, 560, 3), dtype=np.uint8)
        writer.write(texture)
        glare = texture.copy()
        glare[:, :280] = 255
        writer.write(glare)
        # Integrate a long horizontal camera pan with vertical jitter.
        writer.write(cv2.blur(texture, (81, 7)))
    finally:
        writer.release()
    run = run_cpp_case('cpp_fifo', video, detector, directory,
                       ('--ep', 'cpu', '--gpu-preprocess', 'cpu', '--audio-source', 'off',
                        '--no-governor', '--no-stage2', '--phi-mask', 'off', '--fused-frontend', '0'))
    fields = ('glare_ratio', 'sharpness_score', 'confidence_scale', 'top_polyp_score',
              'artifact_flagged', 'artifact_suppressed', 'clear_frame_ratio')
    return {name: {k: float(row[k]) for k in fields} for name, row in
            zip(('clear', 'glare', 'blur'), run['frames'], strict=True)}


def summarize(result):
    """Recompute CSV and report numbers from frame observations on every publication."""
    runs, truth = result['runs'], result['positive_boxes']
    if (result['experiment'] != 'av16' or result['source_clip'] != '102' or result['requested_frames'] != FRAMES
            or set(runs) != set(ARMS) or len(truth) != 29):
        raise ValueError('AV16 requires four 242-frame runs and all 29 labeled positives')
    for boxes in [truth, *(s['boxes'] for s in runs.values())]:
        for index, (x1, y1, x2, y2) in boxes.items():
            if not (str(int(index)) == index and 0 <= int(index) < FRAMES and 0 <= x1 < x2 <= 560 and 0 <= y1 < y2 <= 480):
                raise ValueError(f'Invalid AV16 box at {index}')
    samples = {}
    for arm in ARMS:
        run = runs[arm]
        times, skipped = run['artifact_ms'], run['skipped_indices']
        fast = arm.startswith('C')
        if (run['schema_version'] != 23 or run['kalman_track'] is not arm.endswith('1') or
                run['frames_processed'] != FRAMES or run['frames_captured'] != FRAMES or
                run['active_ep'] != 'CPUExecutionProvider' or run['decoder'] != runs['A0']['decoder'] or
                run['detect_interval'] != ('auto' if fast else 1) or run['ort_spinning_enabled'] is not (not fast) or
                len(times) != FRAMES or not all(0 < t < math.inf for t in times) or
                skipped != sorted(set(skipped)) or (not fast and skipped) or
                any(str(i) not in run['boxes'] or i in run['measured_indices'] for i in skipped) or
                not 0 <= run['artifact_suppressed_frames'] <= len(run['flagged_indices']) <= FRAMES):
            raise ValueError(f'Inconsistent P23 observations for {arm}')
        sample = {k: v for k, v in run.items() if not isinstance(v, (list, dict))}
        sample.update(localization(run['boxes'], truth), frames_inferred=FRAMES - len(skipped),
                      artifact_flagged_frames=len(run['flagged_indices']), artifact_mean_ms=fmean(times),
                      artifact_p95_ms=av15_ranks(times)['p95'], artifact_max_ms=max(times))
        tail_truth = {k: v for k, v in truth.items() if int(k) in TAIL}
        if tail_truth:
            sample.update({'tail_' + key: value for key, value in localization(run['boxes'], tail_truth).items()})
        if fast:
            sample.update(drift(runs['A' + arm[1]]['boxes'], run['boxes'], skipped))
            sample['tail_measured'] = sum(i in TAIL for i in run['measured_indices'])
            sample['tail_skipped'] = sum(i in TAIL for i in skipped)
            sample['fixed_a0_p95_px'] = drift(runs['A0']['boxes'], run['boxes'], skipped)['all_p95_px']
        samples[arm] = sample
    injection = result['injection']
    clear, glare, blur = (injection[k] for k in ('clear', 'glare', 'blur'))
    if (clear['artifact_flagged'] or clear['artifact_suppressed'] or not math.isclose(clear['top_polyp_score'], .97, abs_tol=1e-5)
            or glare['glare_ratio'] < .49 or blur['sharpness_score'] >= 40 or any(
                not r['artifact_flagged'] or not r['artifact_suppressed'] or not 0 < r['confidence_scale'] < 1 or
                not math.isclose(r['top_polyp_score'], .97 * r['confidence_scale'], abs_tol=2e-6) for r in (glare, blur))):
        raise ValueError('Artifact injection did not attenuate the controlled detections')
    net = result['network']
    curve = net['abr_curve_kbps']
    if (net['frames'] != FRAMES or net['fec_group'] != 4 or net['media_packets'] // 4 != net['groups'] or
            len(curve) != net['rtcp_rr_received'] or len(curve) != FRAMES or not 0 < net['congestion_reports'] < FRAMES or
            not 0 < net['fec_recovered_packets'] <= net['eligible_groups'] <= net['single_loss_groups'] <= net['lost_packets'] or
            not math.isclose(net['single_loss_recovery_rate'], net['fec_recovered_packets'] / net['eligible_groups'], abs_tol=1e-6) or
            not math.isclose(net['recovery_rate'], net['fec_recovered_packets'] / net['lost_packets'], abs_tol=1e-6) or
            not 0 < net['recovery_p95_ms'] <= net['recovery_max_ms'] or net['encoder_restarts'] or
            not all(net['abr_min_kbps'] <= k <= net['abr_max_kbps'] for k in curve) or
            not min(curve) < min(net['abr_initial_kbps'], curve[-1])):
        raise ValueError('Invalid FEC or SRTCP response observations')
    return samples


def main():
    if len(sys.argv) != 1:
        raise SystemExit('Usage: benchmark_av16.py')
    truth = {str(i): box for i, box in read_labels(VIDEO, 560, 480, FRAMES).items() if box}
    with tempfile.TemporaryDirectory(prefix='endoscope_av16_') as temp:
        directory = Path(temp)
        runs = {arm: measure(directory, arm) for arm in ARMS}
        injection = inject(directory)
        probe = subprocess.run([PROBE, VIDEO], cwd=directory, capture_output=True, timeout=90)
        if probe.returncode:
            raise RuntimeError(probe.stderr.decode(errors='replace'))
    now = datetime.now(timezone.utc)
    result = {'experiment': 'av16', 'source_clip': VIDEO.stem, 'requested_frames': FRAMES,
              'measured_at_utc': now.isoformat(), 'positive_boxes': truth, 'runs': runs,
              'tracking_policy': 'sweep-uncertainty', 'artifact_stripes': 4,
              'injection': injection, 'network': json.loads(probe.stdout),
              'sha256': {p.relative_to(ROOT).as_posix(): digest_file(p) for p in (VIDEO, MODEL, CPP_CLI, PROBE)}}
    samples = summarize(result)
    archive = ROOT / 'experiments' / now.strftime('av16_%Y%m%dT%H%M%S%fZ.json')
    with archive.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    print(archive.relative_to(ROOT).as_posix())
    for arm, sample in samples.items():
        print(arm, {k: v for k, v in sample.items() if k.startswith(('gt_', 'artifact_', 'tail_', 'cnn_', 'all_'))})
    print(injection, {k: v for k, v in result['network'].items() if not isinstance(v, list)})


if __name__ == '__main__':
    main()
