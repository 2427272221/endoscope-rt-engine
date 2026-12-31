"""AV-17: counterbalanced AV-16 C1 replay and labeled optical stress controls."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from statistics import fmean
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.benchmark_av10 import digest_file
from experiments.benchmark_av16 import localization
from experiments.run_ablation import (CPP_CLI, CPP_COUNTERS, TEST_FRAMES, VIDEO_DIR,
                                      av15_ranks, run_cpp_case)
from experiments.tracking_metrics import read_labels

MODEL = ROOT / 'models/polyp_best_int8_qdq.onnx'
PAIR_CLIP = '102.mp4'
WIDTH, HEIGHT, FPS = 560, 480, 25
# Positive and explicitly empty label counts. Unlabeled frames are unknown.
LABEL_COUNTS = {'101.mp4': (20, 3), '102.mp4': (29, 2), '103.mp4': (13, 4), '117.mp4': (6, 2)}
C1_FLAGS = ('--ep', 'cpu', '--threads', '2', '--demuxer', 'ffmpeg', '--clock-domain', 'file',
            '--gpu-preprocess', 'auto', '--gpu-async', 'on', '--phi-mask', 'off', '--stream-codec', 'h264',
            '--audio-source', 'synthetic', '--async-media', 'off', '--burn-osd', 'on', '--osd-simd', 'on',
            '--no-governor', '--no-stage2', '--flow-scale', '0.5', '--flow-reuse', 'on', '--hsv-stride', '2',
            '--detect-interval', 'auto', '--ort-spin', '0', '--kalman-track', '1')
OPTICAL_MODELS = {
    'modeled_glare': {
        'source': PAIR_CLIP, 'start': 0, 'stop': 96,
        # Peak amplitude and normalized center/standard deviations, left lobe then right.
        'lobes': [[1.35, .20, .35, .18, .34], [1.22, .84, .73, .13, .25]],
        'drift_amplitude': [.015, .012], 'drift_radians_per_frame': [.17, .13], 'gamma': 2.0,
    },
    'modeled_blur': {
        'source': '117.mp4', 'start': 0, 'stop': 59,
        'exposure_samples': 21, 'translation_px': [22.0, 7.7], 'zoom_span': .035,
    },
}
# This order balances linear thermal/order drift within the raw 102 pair. The
# first F1 observation on 102 also represents 102 in the raw scene bucket.
PLAN = (('pair-1', 'F0', 'raw', PAIR_CLIP), ('pair-1', 'F1', 'raw', PAIR_CLIP),
        ('pair-2', 'F1', 'raw', PAIR_CLIP), ('pair-2', 'F0', 'raw', PAIR_CLIP),
        ('scene', 'F1', 'raw', '101.mp4'), ('scene', 'F1', 'raw', '103.mp4'), ('scene', 'F1', 'raw', '117.mp4'),
        *(('scene', 'F1', scene, model['source']) for scene, model in OPTICAL_MODELS.items()))
FRAME_FLAGS = ('infer_skipped', 'primary_track_measured', 'artifact_flagged', 'artifact_suppressed',
               'glare_suppressed', 'blur_suppressed', 'gray_plane_reused')
FRAME_VALUES = ('artifact_ms', 'glare_ratio', 'sharpness_score', 'confidence_scale')
BOX_FIELDS = ('primary_x1', 'primary_y1', 'primary_x2', 'primary_y2')


def render_artifact(frame, scene, source_index):
    """Model a wet-surface highlight or camera exposure without moving the mid-exposure GT."""
    import cv2
    import numpy as np

    spec = OPTICAL_MODELS[scene]
    height, width = frame.shape[:2]
    if scene == 'modeled_glare':
        ys, xs = np.ogrid[0:1:height * 1j, 0:1:width * 1j]
        drift = (math.sin, math.cos)
        lobes = []
        for j, (peak, x, y, sx, sy) in enumerate(spec['lobes']):
            x += spec['drift_amplitude'][j] * drift[j](source_index * spec['drift_radians_per_frame'][j])
            lobes.append(peak * np.exp(-0.5 * (((xs - x) / sx)**2 + ((ys - y) / sy)**2)))
        gloss = np.maximum(*lobes).astype(np.float32)
        gamma = spec['gamma']
        radiance = (frame.astype(np.float32) / 255) ** gamma + gloss[..., None] ** gamma
        return np.rint(np.minimum(radiance, 1) ** (1 / gamma) * 255).astype(np.uint8)

    # Symmetric pan and radial scale across one exposure, centered at t=0.
    # Reflection extends the source for the boundary samples, not the GT.
    center = ((width - 1) / 2, (height - 1) / 2)
    dx, dy = spec['translation_px']
    n = spec['exposure_samples']
    exposure = np.zeros(frame.shape, dtype=np.float32)
    for t in np.linspace(-.5, .5, n):
        transform = cv2.getRotationMatrix2D(center, 0, 1 + t * spec['zoom_span'])
        transform[:, 2] += (t * dx, t * dy)
        cv2.accumulate(cv2.warpAffine(frame, transform, (width, height), borderMode=cv2.BORDER_REFLECT_101), exposure)
    return np.rint(exposure / n).astype(np.uint8)


def write_modeled_clip(video, output, scene):
    """Generate ordered, lossless FFV1 frames outside the timed native runs."""
    import cv2

    spec = OPTICAL_MODELS[scene]
    capture = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG)
    writer = cv2.VideoWriter(str(output), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*'FFV1'), FPS, (WIDTH, HEIGHT))
    try:
        if not capture.isOpened() or capture.get(cv2.CAP_PROP_FPS) != FPS or not writer.isOpened():
            raise RuntimeError(f'Cannot prepare FFV1 fixture from {video.name}')
        for index in range(spec['stop']):
            ok, frame = capture.read()
            if not ok or frame.shape != (HEIGHT, WIDTH, 3):
                raise RuntimeError(f'Cannot read source frame {video.name}:{index}')
            if index >= spec['start']:
                writer.write(render_artifact(frame, scene, index))
    finally:
        capture.release()
        writer.release()


def case_window(scene, clip):
    if scene == 'raw':
        return 0, TEST_FRAMES[clip]
    spec = OPTICAL_MODELS[scene]
    return spec['start'], spec['stop']


def capture_case(directory, video, trial, arm, scene, clip):
    directory.mkdir()
    run = run_cpp_case('cpp_fifo', video, MODEL, directory,
                       (*C1_FLAGS, '--clip-dir', str(directory / 'fifo'), '--fused-frontend', str(int(arm == 'F1'))))
    rows = run['frames']
    flags = {name: [] for name in FRAME_FLAGS}
    decoder = rows[0]['demuxer_backend']
    yuv_direct = 0
    boxes = {}
    for index, row in enumerate(rows):
        active_yuv = int(row['yuv_direct_preprocess_active'])
        if (int(row['frame_index']) != index or row['active_ep'] != 'CPUExecutionProvider'
                or int(row['ep_fallback']) or row['clock_domain'] != 'FILE_PTS' or row['demuxer_backend'] != decoder
                or row['osd_enabled'] != '1' or not 0 < float(row['osd_compose_ms']) < math.inf
                or any(int(row[k]) for k in ('phi_masked_regions', 'encode_dropped_frames', 'stage2_runs', 'ort_spinning_enabled'))
                or active_yuv not in (0, 1)
                or (clip == PAIR_CLIP and scene == 'raw' and (not active_yuv or int(row['gpu_preprocess_active'])))):
            raise ValueError(f'{trial} {arm} {scene} {clip}: unexpected pipeline state at frame {index}')
        if int(row['infer_skipped']) and (float(row['preprocess_ms']) or int(row['detections']) or int(row['withdrawal_status']) == 2):
            raise ValueError(f'{trial} {arm} {scene} {clip}: invalid skipped prediction at frame {index}')
        yuv_direct += active_yuv
        for name in FRAME_FLAGS:
            value = row[name]
            if value not in ('0', '1'):
                raise ValueError(f'{name} should be a binary flag at frame {index}')
            if value == '1':
                flags[name].append(index)
        if int(row['primary_track_id']):
            boxes[str(index)] = [float(row[field]) for field in BOX_FIELDS]
    telemetry = run['av15']
    return {'trial': trial, 'arm': arm, 'scene': scene, 'source_clip': clip, 'decoder': decoder,
            'active_ep': rows[0]['active_ep'], 'detect_interval': telemetry['detect_interval'],
            'ort_spinning_enabled': telemetry['ort_spinning_enabled'], 'kalman_track': run['av16']['kalman_track'],
            'frames_captured': run['frames_captured'], 'frames_processed': len(rows), 'yuv_direct_frames': yuv_direct,
            'effective_fps': run['effective_fps'], 'pipeline_wall_s': run['pipeline_wall_s'],
            'decision_span_ns': max(int(row['infer_done_ns']) for row in rows) - int(rows[0]['capture_ns']),
            **{k: run[k] for k in CPP_COUNTERS}, 'av17': run['av17'],
            'artifact_suppressed_frames': run['av16']['artifact_suppressed_frames'],
            'boxes': boxes, 'flags': flags, 'quality': {k: [float(row[k]) for row in rows] for k in FRAME_VALUES}}


def validate_boxes(boxes, count, *, allow_negative=False):
    for index, box in boxes.items():
        if not (str(int(index)) == index and 0 <= int(index) < count):
            raise ValueError(f'Invalid AV17 box index: {index}')
        if box is None and allow_negative:
            continue
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= WIDTH and 0 <= y1 < y2 <= HEIGHT):
            raise ValueError(f'Invalid AV17 box at index {index}')


def _observations(run, labels):
    """Validate the native counters and rebuild a run's localization denominators."""
    trial, arm, scene, clip = (run[k] for k in ('trial', 'arm', 'scene', 'source_clip'))
    start, stop = case_window(scene, clip)
    frames = stop - start
    fused = arm == 'F1'
    p24 = run['av17']
    if (run['frames_captured'] != frames or run['frames_processed'] != frames or any(run[k] != 0 for k in CPP_COUNTERS)
            or run['active_ep'] != 'CPUExecutionProvider' or not run['decoder'].startswith('FFmpeg')
            or run['detect_interval'] != 'auto' or run['ort_spinning_enabled'] is not False or run['kalman_track'] is not True
            or not 0 <= run['yuv_direct_frames'] <= frames or (trial.startswith('pair') and run['yuv_direct_frames'] != frames)
            or p24['schema_version'] != 24 or p24['fused_frontend_active'] is not fused
            or not (0 < run['effective_fps'] < math.inf and 0 < run['pipeline_wall_s'] < math.inf and run['decision_span_ns'] > 0)
            # CLI prints three decimal places; publish from the precise CSV timestamps.
            or not math.isclose(run['effective_fps'], frames * 1e9 / run['decision_span_ns'], abs_tol=.000501)):
        raise ValueError(f'AV17 lost frames or did not run the requested C1/P24 path: {trial} {arm} {scene} {clip}')
    boxes, flags, quality = run['boxes'], run['flags'], run['quality']
    validate_boxes(boxes, frames)
    if set(flags) != set(FRAME_FLAGS) or set(quality) != set(FRAME_VALUES):
        raise ValueError('Incomplete AV17 per-frame observations')
    for values in flags.values():
        if (any(type(i) is not int or not 0 <= i < frames for i in values) or values != sorted(set(values))):
            raise ValueError('Invalid AV17 frame flags')
    flagged, suppressed, glare, blur, reused, skipped, measured = (set(flags[name]) for name in (
        'artifact_flagged', 'artifact_suppressed', 'glare_suppressed', 'blur_suppressed',
        'gray_plane_reused', 'infer_skipped', 'primary_track_measured'))
    if (not suppressed <= flagged or glare & blur or (glare | blur) != suppressed or skipped & suppressed
            or skipped & measured or any(str(i) not in boxes for i in measured)
            or len(suppressed) != run['artifact_suppressed_frames'] or len(blur) != p24['blur_suppressed_frames']
            or len(reused) != p24['gray_plane_reused_frames'] or (not fused and reused)
            or (trial.startswith('pair') and fused and not reused)):
        raise ValueError('Inconsistent AV17 skip, suppression or gray plane reuse counters')
    if any(len(series) != frames for series in quality.values()):
        raise ValueError('Missing AV17 frame quality observations')
    for i, (ms, ratio, lap, scale) in enumerate(zip(*(quality[k] for k in FRAME_VALUES), strict=True)):
        glare_severity, blur_severity = (ratio - .15) / .35, 1 - lap / 40
        severity = max(glare_severity, blur_severity)
        expected_scale = 1 - .5 * min(1, max(0, severity))
        if (not (0 < ms < math.inf and 0 <= ratio <= 1 and 0 <= lap < math.inf and .5 <= scale <= 1)
                or (abs(severity) > 2e-6 and ((i in flagged) != (severity > 0)))
                or not math.isclose(scale, expected_scale, abs_tol=2e-6)
                or (i in glare and glare_severity + 2e-6 < blur_severity)
                or (i in blur and blur_severity + 2e-6 < glare_severity)):
            raise ValueError(f'Invalid AV17 artifact measurements at frame {i}')
    if (scene == 'modeled_glare' and not any(quality['sharpness_score'][i] >= 40 for i in glare)
            or scene == 'modeled_blur' and not any(quality['glare_ratio'][i] <= .15 for i in blur)):
        raise ValueError(f'{scene} did not produce independent native candidate attenuation')
    truth = {str(int(i) - start): box for i, box in labels.items() if box is not None and start <= int(i) < stop}
    return boxes, truth


def _summary(group):
    """Pool labeled frame observations (not per-clip means) and frames/time for FPS."""
    boxes, truth = {}, {}
    for i, (_, pred, gt) in enumerate(group):
        for key, box in gt.items():
            index = f'{i}:{key}'
            truth[index] = box
            if key in pred:
                boxes[index] = pred[key]
    runs = [run for run, _, _ in group]
    times = [ms for run in runs for ms in run['quality']['artifact_ms']]
    glare = [ratio for run in runs for ratio in run['quality']['glare_ratio']]
    sharpness = [lap for run in runs for lap in run['quality']['sharpness_score']]
    frames = len(times)

    def count(flag):
        return sum(len(run['flags'][flag]) for run in runs)

    return dict(localization(boxes, truth), frames_captured=frames, frames_processed=frames,
                frames_inferred=frames - count('infer_skipped'), active_ep=runs[0]['active_ep'],
                demuxer_backend='/'.join(sorted({run['decoder'] for run in runs})),
                fused_frontend_active=int(runs[0]['av17']['fused_frontend_active']),
                effective_fps=frames * 1e9 / sum(run['decision_span_ns'] for run in runs),
                pipeline_wall_fps=frames / sum(run['pipeline_wall_s'] for run in runs),
                yuv_direct_frames=sum(run['yuv_direct_frames'] for run in runs),
                artifact_mean_ms=fmean(times), artifact_p95_ms=av15_ranks(times)['p95'],
                artifact_max_ms=max(times), artifact_flagged_frames=count('artifact_flagged'),
                artifact_suppressed_frames=count('artifact_suppressed'), glare_suppressed_frames=count('glare_suppressed'),
                blur_suppressed_frames=count('blur_suppressed'), gray_plane_reused_frames=count('gray_plane_reused'),
                max_glare_ratio=max(glare), min_sharpness_score=min(sharpness),
                glare_threshold_frames=sum(ratio > .15 for ratio in glare),
                blur_threshold_frames=sum(lap < 40 for lap in sharpness))


def _summarize(result):
    if (result['experiment'] != 'av17' or result['archive_version'] != 1
            or result['c1_flags'] != list(C1_FLAGS) or result['optical_models'] != OPTICAL_MODELS
            or result['media_format'] != [WIDTH, HEIGHT, FPS] or set(result['labels']) != set(TEST_FRAMES)):
        raise ValueError('Unexpected AV17 configuration, sources or optical model')
    measured = datetime.fromisoformat(result['measured_at_utc'])
    if measured.utcoffset() != timezone.utc.utcoffset(measured):
        raise ValueError('AV17 measurement time must be UTC')
    sha256 = result['sha256']
    expected = {p.relative_to(ROOT).as_posix() for p in (CPP_CLI, MODEL, *(VIDEO_DIR / c for c in TEST_FRAMES))}
    if set(sha256) != expected or any(not re.fullmatch(r'[0-9a-f]{64}', sha) for sha in sha256.values()):
        raise ValueError('Missing or invalid AV17 input/build fingerprints')
    runs = result['runs']
    if tuple(tuple(run[k] for k in ('trial', 'arm', 'scene', 'source_clip')) for run in runs) != PLAN:
        raise ValueError('AV17 requires the counterbalanced paired runs and all scene observations')
    labels = result['labels']
    for clip, annotations in labels.items():
        validate_boxes(annotations, TEST_FRAMES[clip], allow_negative=True)
        negatives = sum(box is None for box in annotations.values())
        if (len(annotations) - negatives, negatives) != LABEL_COUNTS[clip]:
            raise ValueError(f'Incomplete validation labels for {clip}')
    if len({run['decoder'] for run in runs[:4]}) != 1:
        raise ValueError('Paired 102.mp4 runs used different decoders')
    observed = [(run, *_observations(run, labels[run['source_clip']])) for run in runs]
    per_run = [{'trial': run['trial'], 'variant': run['arm'], 'scene': run['scene'], 'video': run['source_clip'],
                **_summary([(run, pred, gt)])} for run, pred, gt in observed]
    paired = {arm: _summary([record for record in observed[:4] if record[0]['arm'] == arm]) for arm in ('F0', 'F1')}
    raw = _summary([record for record in observed[1:] if record[0]['scene'] == 'raw' and record[0]['trial'] != 'pair-2'])
    return per_run, paired, raw


def summarize(result):
    """Recompute all publication statistics from archived observations, without media."""
    try:
        return _summarize(result)
    except (KeyError, TypeError, IndexError, AttributeError) as error:
        raise ValueError('Malformed AV17 observations') from error


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='New JSON archive path (default: timestamped in experiments/)')
    args = parser.parse_args()
    import cv2
    cv2.setNumThreads(1)  # deterministic fixture generation; native CLI controls its own threads
    now = datetime.now(timezone.utc)
    assets = (CPP_CLI, MODEL, *(VIDEO_DIR / clip for clip in TEST_FRAMES))
    result = {'experiment': 'av17', 'archive_version': 1, 'measured_at_utc': now.isoformat(),
              'media_format': [WIDTH, HEIGHT, FPS], 'c1_flags': list(C1_FLAGS), 'optical_models': OPTICAL_MODELS,
              'sha256': {p.relative_to(ROOT).as_posix(): digest_file(p) for p in assets},
              'labels': {clip: {str(i): box for i, box in read_labels(VIDEO_DIR / clip, WIDTH, HEIGHT, count).items()}
                         for clip, count in TEST_FRAMES.items()}, 'runs': []}
    with tempfile.TemporaryDirectory(prefix='endoscope_av17_') as temp:
        directory = Path(temp)
        for i, (trial, arm, scene, clip) in enumerate(PLAN):
            video = VIDEO_DIR / clip
            if scene != 'raw':
                original, video = video, directory / f'{scene}.avi'
                write_modeled_clip(original, video, scene)
            run = capture_case(directory / f'{i:02d}', video, trial, arm, scene, clip)
            if scene != 'raw':
                print(f"{scene}: glare / blur attenuated {len(run['flags']['glare_suppressed'])} / "
                      f"{len(run['flags']['blur_suppressed'])}", flush=True)
            _observations(run, result['labels'][clip])
            result['runs'].append(run)
            print(f"{trial} {arm} {scene} {clip}: {run['effective_fps']:.3f} FPS", flush=True)
    _, paired, _ = summarize(result)
    archive = args.output or ROOT / 'experiments' / now.strftime('av17_%Y%m%dT%H%M%S%fZ.json')
    with archive.open('x', encoding='utf-8') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    for arm, stats in paired.items():
        print(f"{arm}: {stats['artifact_mean_ms']:.4f} ms front end, {stats['effective_fps']:.3f} effective FPS")
    print(archive.resolve().relative_to(ROOT).as_posix() if archive.resolve().is_relative_to(ROOT) else archive)


if __name__ == '__main__':
    main()
