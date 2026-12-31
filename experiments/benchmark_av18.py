"""AV-18: paired precision HUD pipeline timings and native corner-glyph controls."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
from statistics import fmean
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.benchmark_av10 import digest_file
from experiments.benchmark_av17 import C1_FLAGS, FPS, HEIGHT, MODEL, PAIR_CLIP, WIDTH
from experiments.run_ablation import CPP_CLI, CPP_COUNTERS, TEST_FRAMES, VIDEO_DIR, av15_ranks, run_cpp_case

PROBE = CPP_CLI.with_name('av18_probe.exe')
VIDEO = VIDEO_DIR / PAIR_CLIP
ASSETS = (CPP_CLI, PROBE, VIDEO, MODEL)
N = TEST_FRAMES[PAIR_CLIP]
MODES = {'off': 3, 'solid': 2, 'vignette': 0, 'frosted': 1}
# AV-17 F1 with a fixed CNN pass on every frame, independent of adaptive skip decisions.
_interval = C1_FLAGS.index('--detect-interval') + 1
FLAGS = (*C1_FLAGS[:_interval], '1', *C1_FLAGS[_interval + 1:], '--fused-frontend', '1', '--hud-style', 'precision')


def capture_case(directory, mode, extra_flags=(), *, telemetry=()):
    directory.mkdir()
    run = run_cpp_case('cpp_fifo', VIDEO, MODEL, directory,
                       (*FLAGS, '--privacy-mode', mode, *extra_flags, '--clip-dir', str(directory / 'clips')))
    frames = run['frames']
    decoder = frames[0]['demuxer_backend']
    simd = int(frames[0]['osd_simd_active'])
    for i, frame in enumerate(frames):
        if (frame['active_ep'] != 'CPUExecutionProvider' or frame['demuxer_backend'] != decoder
                or frame['clock_domain'] != 'FILE_PTS' or frame['osd_enabled'] != '1'
                or int(frame['osd_simd_active']) != simd or any(int(frame[k]) for k in (
                    'ep_fallback', 'infer_skipped', 'stage2_runs', 'phi_masked_regions', 'encode_dropped_frames'))):
            raise ValueError(f'{mode}: invalid CLI pipeline state on frame {i}')
    return {'mode': mode, 'av18': run['av18'], 'decoder': decoder, 'osd_simd_active': simd,
            'frames_captured': run['frames_captured'], **{k: run[k] for k in (*CPP_COUNTERS, *telemetry)},
            'frame_indices': [int(f['frame_index']) for f in frames],
            'osd_compose_ms': [float(f['osd_compose_ms']) for f in frames],
            'effective_fps': run['effective_fps'], 'pipeline_wall_s': run['pipeline_wall_s'],
            'decision_span_ns': max(int(f['infer_done_ns']) for f in frames) - int(frames[0]['capture_ns'])}


def pipeline_summary(run):
    mode = run['mode']
    p25 = run['av18']
    ratio = p25['privacy_masked_ratio']
    wall = run['pipeline_wall_s']
    span = run['decision_span_ns'] / 1e9
    compose = run['osd_compose_ms']
    if (p25['schema_version'] != 25 or p25['privacy_mask_mode'] != MODES[mode] or p25['hud_style_mode'] != 0
            or not 0 <= ratio <= 1 or (ratio == 0) != (mode == 'off')
            or run['frames_captured'] != N or run['frame_indices'] != list(range(N))
            or any(run[k] != 0 for k in CPP_COUNTERS) or run['osd_simd_active'] not in (0, 1)
            or not 0 < wall < math.inf or not 0 < span <= wall + .000501
            or not math.isclose(N / span, run['effective_fps'], abs_tol=.000501)
            or len(compose) != N or any(not 0 < ms < math.inf for ms in compose)):
        raise ValueError(f'{mode}: invalid P25, throughput or frame evidence')
    return dict(variant=mode, video=PAIR_CLIP, hud_style='precision', **p25,
                frames_captured=run['frames_captured'], frames_processed=len(compose), frames_inferred=len(compose),
                demuxer_backend=run['decoder'], osd_simd_active=run['osd_simd_active'],
                osd_compose_mean_ms=fmean(compose), osd_compose_p95_ms=av15_ranks(compose)['p95'],
                effective_fps=N / span, pipeline_wall_fps=N / wall)


def privacy_summary(mode, frames, ratio):
    before_total = after_total = 0
    worst_residual = 0
    privacy = []
    for i, frame in enumerate(frames):
        sample = frame[mode]
        before, after = frame['input_energy'], sample['energy']
        if (frame['frame_index'] != i or len(before) != 4 or len(after) != 4
                or any(type(x) is not int or x <= 0 for x in before)
                or any(type(x) is not int or x < 0 for x in after)
                or (mode == 'off' and after != before) or sample['center_max_error'] != 0
                or not 0 < sample['privacy_ms'] < math.inf
                or not math.isclose(sample['masked_ratio'], ratio, abs_tol=.000501)):
            raise ValueError(f'{mode}: invalid corner/center observations on frame {i}')
        before_total += sum(before)
        after_total += sum(after)
        worst_residual = max(worst_residual, *(y / x for x, y in zip(before, after, strict=True)))
        privacy.append(sample['privacy_ms'])
    return dict(privacy_mean_ms=fmean(privacy), privacy_p95_ms=av15_ranks(privacy)['p95'],
                gradient_suppression_pct=100 * (1 - after_total / before_total),
                worst_corner_suppression_pct=100 * (1 - worst_residual),
                center_max_error=max(frame[mode]['center_max_error'] for frame in frames))


def validate_round(result, experiment, modes):
    probe, runs = result['probe'], result['runs']
    hashes = result['sha256']
    measured = datetime.fromisoformat(result['measured_at_utc'])
    if (result['experiment'] != experiment or result['archive_version'] != 1 or result['flags'] != list(FLAGS)
            or measured.utcoffset() != timezone.utc.utcoffset(measured)
            or set(hashes) != {p.relative_to(ROOT).as_posix() for p in ASSETS}
            or any(not re.fullmatch('[0-9a-f]{64}', digest) for digest in hashes.values())
            or probe['media_format'] != [WIDTH, HEIGHT, FPS] or probe['corner_size'] != [WIDTH // 5, HEIGHT // 10]
            or probe['center_size'] != [WIDTH // 2, HEIGHT // 2] or len(probe['frames']) != N
            or [r['mode'] for r in runs] != list(modes)
            or len({(r['decoder'], r['osd_simd_active']) for r in runs}) != 1):
        raise ValueError(f'{experiment}: expected paired precision HUD runs and all probe frames')


def paired_deltas(rows):
    for row in rows:
        for metric in ('pipeline_wall_fps', 'effective_fps'):
            row[f'{metric}_delta_pct'] = 100 * (row[metric] / rows[0][metric] - 1)


def summarize(result):
    """Recompute the four rows from paired observations, without loading models or media."""
    try:
        validate_round(result, 'av18', MODES)
        rows = [pipeline_summary(run) for run in result['runs']]
        for row in rows:
            row.update(privacy_summary(row['variant'], result['probe']['frames'], row['privacy_masked_ratio']))
        paired_deltas(rows)
        return rows
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError('Malformed AV18 observations') from error


def new_archive(experiment, description):
    parser = ArgumentParser(description=description)
    parser.add_argument('--output', type=Path, help='New JSON path (default: timestamped in experiments/)')
    args = parser.parse_args()
    now = datetime.now(timezone.utc)
    archive = args.output or ROOT / 'experiments' / now.strftime(f'{experiment}_%Y%m%dT%H%M%S%fZ.json')
    if archive.exists():
        raise FileExistsError(archive)
    result = {'experiment': experiment, 'archive_version': 1, 'measured_at_utc': now.isoformat(),
              'flags': list(FLAGS), 'sha256': {p.relative_to(ROOT).as_posix(): digest_file(p) for p in ASSETS},
              'runs': []}
    return archive, result


def capture_probe(directory):
    probe = subprocess.run([str(PROBE), str(VIDEO)], cwd=directory, capture_output=True, timeout=120, check=True)
    return json.loads(probe.stdout)


def write_archive(archive, result):
    with archive.open('x', encoding='utf-8') as out:
        json.dump(result, out, allow_nan=False, separators=(',', ':'))
        out.write('\n')


def main():
    archive, result = new_archive('av18', __doc__)
    with tempfile.TemporaryDirectory(prefix='endoscope_av18_') as temp:
        directory = Path(temp)
        result['probe'] = capture_probe(directory)
        for mode in MODES:
            # P26 defaults to both layers on; keep AV-18's precision-only HUD.
            run = capture_case(directory / mode, mode, ('--hud-trail', 'off', '--hud-radar', 'off'))
            result['runs'].append(run)
            print(f"{mode}: {len(run['osd_compose_ms'])} frames, {run['pipeline_wall_s']:.3f} s", flush=True)
    rows = summarize(result)
    write_archive(archive, result)
    for row in rows:
        print(f"{row['variant']}: OSD {row['osd_compose_mean_ms']:.4f}/{row['osd_compose_p95_ms']:.4f} ms, "
              f"wall {row['pipeline_wall_fps']:.3f} FPS ({row['pipeline_wall_fps_delta_pct']:+.2f}%), "
              f"gradient suppression {row['gradient_suppression_pct']:.5f}% "
              f"(worst {row['worst_corner_suppression_pct']:.5f}%)")
    print(archive.resolve().relative_to(ROOT).as_posix() if archive.resolve().is_relative_to(ROOT) else archive)


if __name__ == '__main__':
    main()
