"""AV-18 paired statistics and archive preservation; no native runs or media required."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments import benchmark_av18 as bench
from experiments import run_ablation as ab


def observations():
    n = bench.N
    frames = [{'frame_index': i, 'input_energy': [100, 200, 300, 400]} for i in range(n)]
    result = {'experiment': 'av18', 'archive_version': 1, 'measured_at_utc': '2026-01-01T00:00:00+00:00',
              'flags': list(bench.FLAGS), 'runs': [],
              'sha256': {p.relative_to(bench.ROOT).as_posix(): 'a' * 64 for p in bench.ASSETS},
              'probe': {'media_format': [560, 480, 25], 'corner_size': [112, 48],
                        'center_size': [280, 240], 'frames': frames}}
    for name, mode in bench.MODES.items():
        rate = 20 if name == 'off' else 16
        ratio = 0 if name == 'off' else .08
        result['runs'].append(dict(
            mode=name, av18=dict(schema_version=25, privacy_mask_mode=mode, hud_style_mode=0, privacy_masked_ratio=ratio),
            decoder='FFmpeg-CPU', osd_simd_active=1, frames_captured=n, frame_indices=list(range(n)),
            osd_compose_ms=[i / 1000 for i in range(1, n + 1)], effective_fps=rate, decision_span_ns=n * 10**9 // rate,
            pipeline_wall_s=n / (10 if name == 'off' else 8), **dict.fromkeys(ab.CPP_COUNTERS, 0)))
        for frame in frames:
            energy = frame['input_energy'].copy() if name == 'off' else [0, 0, 0, 0]
            if name == 'frosted':
                energy[0] = 2
            frame[name] = dict(privacy_ms=.04, masked_ratio=ratio, center_max_error=0, energy=energy)
    return result


class Av18BenchmarkTests(unittest.TestCase):
    def test_paired_deltas_nearest_rank_and_worst_corner_are_not_pooled_means(self):
        off, solid, _, frosted = bench.summarize(observations())
        self.assertEqual(off['gradient_suppression_pct'], 0)
        self.assertEqual(solid['gradient_suppression_pct'], 100)
        self.assertAlmostEqual(frosted['gradient_suppression_pct'], 99.8)
        self.assertEqual(frosted['worst_corner_suppression_pct'], 98)
        self.assertAlmostEqual(frosted['osd_compose_mean_ms'], .1215)
        self.assertEqual(frosted['osd_compose_p95_ms'], .230)
        self.assertEqual(frosted['pipeline_wall_fps'], 8)
        self.assertEqual(frosted['effective_fps'], 16)
        self.assertAlmostEqual(frosted['pipeline_wall_fps_delta_pct'], -20)

    def test_rejects_partial_or_unpaired_runs_nonfinite_times_and_changed_center(self):
        data = observations()
        run = data['runs'][2]
        frame = data['probe']['frames'][-1]
        for target, key, bad in (
                (data, 'runs', data['runs'][:-1]), (run, 'frame_indices', list(range(1, bench.N + 1))),
                (run, 'pipeline_wall_s', .001), (run, 'osd_compose_ms', [float('nan')] * bench.N),
                (run['av18'], 'hud_style_mode', 1), (run['av18'], 'privacy_mask_mode', 2),
                (frame, 'input_energy', [0, 200, 300, 400]), (frame['off'], 'energy', [0] * 4),
                (frame['vignette'], 'center_max_error', 1), (frame['frosted'], 'masked_ratio', 0),
                (frame['frosted'], 'privacy_ms', float('inf'))):
            with self.subTest(field=key), patch.dict(target, {key: bad}), self.assertRaises(ValueError):
                bench.summarize(data)

    def test_publish_once_per_source_preserves_past_and_future_sections_and_reports_local_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            report, readme = root / 'report.md', root / 'README.md'
            summary, archive = root / 'summary.csv', root / 'observed.json'
            report.write_text('## 29. AV-17 old\n\n## 31. AV-19 future\n\n## Engineering Limits\n', encoding='utf-8')
            readme.write_text('### 2.22 AV-17 old\n\n## 3. 消融实验与传输实测\n', encoding='utf-8')
            prior = [{'experiment': experiment, 'source': 'previous.json', 'variant': 'off',
                      'scope': 'paired-round', 'video': '102.mp4', 'osd_compose_mean_ms': '0.0123456789012345',
                      'legacy_evidence': 'previous, exact\nmultiline'} for experiment in ('av17', 'av18')]
            data = observations()
            data['probe']['frames'][-1]['frosted']['energy'][0] = 3  # pooled passes, one corner misses 98%
            archive.write_text(json.dumps(data), encoding='utf-8')
            with patch.multiple(ab, PROJECT_ROOT=root, EXPERIMENTS=root, REPORT_PATH=report, SUMMARY_PATH=summary), \
                    contextlib.redirect_stdout(io.StringIO()):
                ab.write_summary_rows(prior)
                ab.refresh_av18(archive)
                paths = summary, report, readme
                once = [p.read_bytes() for p in paths]
                rows = ab.read_csv_rows(summary)
                self.assertEqual([{k: row[k] for k in old} for row, old in zip(rows, prior)], prior)
                self.assertEqual([r['variant'] for r in rows[2:]], list(bench.MODES))
                self.assertEqual(float(rows[-1]['worst_corner_suppression_pct']), 97)
                text = report.read_text(encoding='utf-8')
                self.assertTrue(text.index('AV-17 old') < text.index('AV-18') < text.index('AV-19 future'))
                self.assertIn('**not met**', text)
                self.assertIn('AV-18', readme.read_text(encoding='utf-8'))
                ab.refresh_av18(archive)
                self.assertEqual([p.read_bytes() for p in paths], once)
                data['probe']['frames'].pop()
                archive.write_text(json.dumps(data), encoding='utf-8')
                with self.assertRaises(ValueError):
                    ab.refresh_av18(archive)
                self.assertEqual([p.read_bytes() for p in paths], once)


if __name__ == '__main__':
    unittest.main()
