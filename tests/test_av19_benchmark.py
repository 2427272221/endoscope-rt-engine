"""AV-19 statistics, CLI parsing and archive refresh, without native inference or media."""
import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments import benchmark_av19 as bench
from experiments import run_ablation as ab


def observations():
    # Reuse the checked-in input metadata and corner controls. Give the two test
    # arms distinct wall times, and put exactly one probe frame on the budget.
    data = json.loads(bench.HISTORICAL.read_text(encoding='utf-8'))
    frosted = next(r for r in data['runs'] if r['mode'] == 'frosted')
    data.update(experiment='av19', runs=[])
    for enabled, state in enumerate(('off', 'on')):
        run = deepcopy(frosted)
        run.update(pipeline_wall_s=40 + enabled * 10,
                   layer_flags=['--hud-trail', state, '--hud-radar', state],
                   av19=dict(schema_version=26, hud_trail_active=enabled,
                             hud_radar_active=enabled, active_track_trail_len=16 * enabled))
        data['runs'].append(run)
    frames = data['probe']['frames']
    for i, frame in enumerate(frames):
        frame['frosted']['privacy_ms'] = (i + 1) / 1000
    frames[-1]['frosted']['privacy_ms'] = .5
    return data


class Av19BenchmarkTests(unittest.TestCase):
    def test_frosted_probe_is_separate_from_paired_and_historical_rates(self):
        mask, (off, on), historical = bench.summarize(observations())
        self.assertAlmostEqual(mask['privacy_mean_ms'], (.1215 * 242 - .242 + .5) / 242)
        self.assertEqual(mask['privacy_p95_ms'], .230)
        self.assertEqual(mask['privacy_over_budget_frames'], 1)
        self.assertEqual(mask['center_max_error'], 0)
        self.assertGreater(mask['gradient_suppression_pct'], mask['worst_corner_suppression_pct'])
        self.assertNotIn('pipeline_wall_fps', mask)
        self.assertNotIn('privacy_mean_ms', on)
        self.assertEqual(off['pipeline_wall_fps'], 242 / 40)
        self.assertEqual(on['pipeline_wall_fps'], 242 / 50)
        self.assertAlmostEqual(on['pipeline_wall_fps_delta_pct'], -20)
        self.assertEqual(on['effective_fps_delta_pct'], 0)
        self.assertAlmostEqual(historical['privacy_mean_ms'], 9.9783, places=4)
        self.assertAlmostEqual(historical['pipeline_wall_fps'], 7.184, places=3)

    def test_rejects_wrong_layers_partial_runs_changed_inputs_and_invalid_probe(self):
        data = observations()
        off, on = data['runs']
        mask = data['probe']['frames'][-1]['frosted']
        for target, key, bad in (
                (data, 'runs', [on]), (data, 'flags', [*data['flags'], '--burn-osd', 'off']),
                (data['sha256'], 'data/test_videos/102.mp4', '0' * 64),
                (on, 'frame_indices', on['frame_indices'][1:]), (on, 'layer_flags', off['layer_flags']),
                (on['av18'], 'privacy_mask_mode', 0), (on['av18'], 'privacy_masked_ratio', .1),
                (on['av19'], 'schema_version', 25), (on['av19'], 'hud_trail_active', True),
                (on['av19'], 'hud_radar_active', 0), (on['av19'], 'active_track_trail_len', 17),
                (off['av19'], 'active_track_trail_len', 1), (mask, 'privacy_ms', float('nan')),
                (mask, 'center_max_error', 1)):
            with self.subTest(field=key, value=bad), patch.dict(target, {key: bad}), self.assertRaises(ValueError):
                bench.summarize(data)

    def test_cli_keeps_p25_and_p26_separate(self):
        stdout = ('captured=1 inferred=1 overwritten=0 skipped=0 result_overwritten=0 result_skipped=0 '
                  'pipeline_wall_s=1.2 effective_fps=1.0\nAV15 {}\n'
                  'AV18 {"schema_version":25,"privacy_mask_mode":1}\n'
                  'AV19 {"schema_version":26,"hud_trail_active":1,"hud_radar_active":0,"active_track_trail_len":4}\n')
        with tempfile.TemporaryDirectory() as temp, patch.object(
                ab.subprocess, 'run', return_value=subprocess.CompletedProcess([], 0, stdout, '')):
            (Path(temp) / '102_cpp_fifo.csv').write_text(
                'frame_index,capture_ns,infer_done_ns,e2e_freshness_ms,e2e_result_ms\n0,0,1000000000,1000,1100\n',
                encoding='utf-8')
            run = ab.run_cpp_case('cpp_fifo', Path('102.mp4'), Path('model.onnx'), temp, ('--hud-radar', 'off'))
        self.assertEqual(run['av18']['schema_version'], 25)
        self.assertEqual(run['av19']['active_track_trail_len'], 4)
        self.assertEqual(run['pipeline_wall_s'], 1.2)

    def test_refresh_retains_every_historical_field_and_reports_failed_corner_once(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            directory = root / 'experiments'
            directory.mkdir()
            summary, archive = directory / 'summary.csv', directory / 'fixture.json'
            summary.write_bytes(ab.SUMMARY_PATH.read_bytes())
            prior = ab.read_csv_rows(summary)
            report, readme = directory / 'report.md', root / 'README.md'
            report.write_text('## 30. AV-18 old\n\n## 32. AV-20 future\n\n## Engineering Limits\n', encoding='utf-8')
            readme.write_text('### 2.23 AV-18 old\n\n## 3. 消融实验与传输实测\n', encoding='utf-8')
            data = observations()
            frame = data['probe']['frames'][0]
            frame['frosted']['energy'][0] = frame['input_energy'][0] // 20
            archive.write_text(json.dumps(data), encoding='utf-8')
            with patch.multiple(ab, PROJECT_ROOT=root, EXPERIMENTS=directory, REPORT_PATH=report, SUMMARY_PATH=summary), \
                    patch.object(sys, 'argv', ['run_ablation.py', '--av19-archive', str(archive)]), \
                    contextlib.redirect_stdout(io.StringIO()):
                ab.main()
                paths = summary, report, readme
                once = [p.read_bytes() for p in paths]
                rows = ab.read_csv_rows(summary)
                self.assertEqual([{k: row[k] for k in old} for row, old in zip(rows, prior)], prior)
                self.assertEqual([r['variant'] for r in rows[len(prior):]], ['frosted', 'layers-off', 'layers-on'])
                self.assertEqual(rows[-1]['schema_version'], '26')
                self.assertGreater(float(rows[-3]['gradient_suppression_pct']), 98)
                self.assertLess(float(rows[-3]['worst_corner_suppression_pct']), 98)
                text = report.read_text(encoding='utf-8')
                self.assertTrue(text.index('AV-18 old') < text.index('AV-19') < text.index('AV-20 future'))
                self.assertIn('**not met**', text)
                self.assertIn('(fixture.json)', text)
                self.assertIn('(experiments/fixture.json)', readme.read_text(encoding='utf-8'))
                ab.main()
                self.assertEqual([p.read_bytes() for p in paths], once)
                data['probe']['frames'].pop()
                archive.write_text(json.dumps(data), encoding='utf-8')
                with self.assertRaises(ValueError):
                    ab.main()
                self.assertEqual([p.read_bytes() for p in paths], once)


if __name__ == '__main__':
    unittest.main()
