"""AV-19: frosted privacy probe and paired precision HUD trail/radar throughput."""
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import benchmark_av18 as av18

HISTORICAL = ROOT / 'experiments/av18_20261231T103737537997Z.json'
LAYERS = ('off', 'on')
P26_FIELDS = ('schema_version', 'hud_trail_active', 'hud_radar_active', 'active_track_trail_len')
BUDGET_MS = .5


def layer_flags(state):
    return ['--hud-trail', state, '--hud-radar', state]


def historical_frosted(hashes):
    """Use the original AV-18 measurements, not a rerun with the new compositor."""
    history = json.loads(HISTORICAL.read_text(encoding='utf-8'))
    for asset in (av18.VIDEO, av18.MODEL):
        key = asset.relative_to(ROOT).as_posix()
        if hashes[key] != history['sha256'][key]:
            raise ValueError(f'AV19: {key} differs from AV18')
    return next(row for row in av18.summarize(history) if row['variant'] == 'frosted')


def summarize(result):
    """Keep the one mask-only observation separate from both full pipeline runs."""
    try:
        av18.validate_round(result, 'av19', ['frosted', 'frosted'])
        rows = []
        for state, run in zip(LAYERS, result['runs'], strict=True):
            row = av18.pipeline_summary(run)
            p26 = {k: run['av19'][k] for k in P26_FIELDS}
            enabled = int(state == 'on')
            if (run['layer_flags'] != layer_flags(state) or p26['schema_version'] != 26
                    or any(type(value) is not int for value in p26.values())
                    or p26['hud_trail_active'] != enabled or p26['hud_radar_active'] != enabled
                    or not 0 <= p26['active_track_trail_len'] <= 16 * enabled):
                raise ValueError(f'AV19: inconsistent P26 layer state for {state}')
            row.update(p26, variant=f'layers-{state}')
            rows.append(row)
        av18.paired_deltas(rows)
        ratio = rows[0]['privacy_masked_ratio']
        if rows[1]['privacy_masked_ratio'] != ratio:
            raise ValueError('AV19: frosted mask changed between HUD passes')
        frames = result['probe']['frames']
        mask = av18.privacy_summary('frosted', frames, ratio)
        mask.update(variant='frosted', video=av18.PAIR_CLIP, frames_processed=len(frames),
                    privacy_masked_ratio=ratio, privacy_max_ms=max(f['frosted']['privacy_ms'] for f in frames),
                    privacy_over_budget_frames=sum(f['frosted']['privacy_ms'] >= BUDGET_MS for f in frames))
        return mask, rows, historical_frosted(result['sha256'])
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise ValueError('Malformed AV19 observations') from error


def main():
    archive, result = av18.new_archive('av19', __doc__)
    with tempfile.TemporaryDirectory(prefix='endoscope_av19_') as temp:
        directory = Path(temp)
        result['probe'] = av18.capture_probe(directory)
        for state in LAYERS:
            flags = layer_flags(state)
            run = av18.capture_case(directory / state, 'frosted', flags, telemetry=('av19',))
            run['layer_flags'] = flags
            result['runs'].append(run)
            print(f"Layers {state}: {len(run['osd_compose_ms'])} frames, {run['pipeline_wall_s']:.3f} s", flush=True)
    mask, rows, old = summarize(result)
    av18.write_archive(archive, result)
    for label, sample in (('AV18 historical', old), ('AV19', mask)):
        print(f"{label}: frosted mean/P95 {sample['privacy_mean_ms']:.4f}/{sample['privacy_p95_ms']:.4f} ms, "
              f"gradient reduction pooled/worst {sample['gradient_suppression_pct']:.5f}%/"
              f"{sample['worst_corner_suppression_pct']:.5f}%, center max error {sample['center_max_error']}")
    print(f"AV19: {mask['privacy_over_budget_frames']}/{av18.N} frames >= {BUDGET_MS} ms, "
          f"max {mask['privacy_max_ms']:.4f} ms")
    for sample in (old, *rows):
        label = 'AV18 historical' if sample is old else sample['variant']
        print(f"{label}: OSD mean/P95 {sample['osd_compose_mean_ms']:.4f}/{sample['osd_compose_p95_ms']:.4f} ms, "
              f"wall {sample['pipeline_wall_fps']:.3f} FPS, effective {sample['effective_fps']:.3f} FPS")
    print(archive.resolve().relative_to(ROOT).as_posix() if archive.resolve().is_relative_to(ROOT) else archive)


if __name__ == '__main__':
    main()
