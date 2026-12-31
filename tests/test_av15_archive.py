"""AV15 archive acceptance, independent of the native DLL, model and input video."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments import run_ablation as ab


def observation():
    runs = {}
    for arm, (x, y) in zip('ABC', ((30, 40), (33, 40), (33, 44))):
        auto = arm == 'C'
        skipped = [i for i in range(242) if i % 3] if auto else []
        stages = {stage: {'p50': 1, 'p95': 2, 'p99': 3} for stage in ab.AV13_STAGES}
        stages['infer'] = ({'p50': 0, 'p95': 69, 'p99': 79} if auto else
                           {'p50': 121, 'p95': 230, 'p99': 240})
        if auto:
            stages['preprocess']['p50'] = 0
        runs[arm] = {
            'schema_version': 22, 'frames_captured': 242, 'frames_processed': 242,
            'frames_inferred': 242 - len(skipped), 'frame_indices': list(range(242)),
            'detect_interval': 'auto' if auto else 1, 'ort_spinning_enabled': arm == 'A',
            'active_ep': 'CPUExecutionProvider', 'decoder': 'FFmpeg-CPU',
            'gpu_transfer_mode': 'CPU-YUV-AVX2' if auto else 'D3D11-AsyncPingPong',
            'yuv_direct_preprocess_active': auto, 'flow_scale': .5 if auto else 1,
            'reuse_features': auto, 'hsv_stride': 2 if auto else 1,
            'effective_fps': 12.1, 'decision_span_ns': 20_000_000_000,
            'pipeline_wall_s': 22, 'pipeline_wall_fps': 11, 'latency_ms': stages,
            'queue_wait_ms': list(range(1, 243)), 'queue_wait_p50_ms': 121.00049999, 'queue_wait_p95_ms': 229.9996,
            'infer_ms': [0 if i % 3 else 1 + i // 3 for i in range(242)] if auto else list(range(1, 243)),
            'cnn_infer_ms': {'p50': 41, 'p95': 77, 'p99': 81} if auto else dict(stages['infer']),
            'skipped_indices': skipped, 'infer_skipped_frames': len(skipped),
            'aborted_indices': [3, 6] if auto else [], 'extrapolation_aborted_frames': 2 if auto else 0,
            'reused_indices': [1] if auto else [], 'track_feature_reused_frames': int(auto),
            'encode_dropped_frames': 0, **dict.fromkeys(ab.CPP_COUNTERS, 0),
            'positive_frames': 29, 'matched_frames': 23, 'observed_frames': 10 if auto else 23,
            'matched_coverage_pct': 2300 / 29, 'observed_coverage_pct': (1000 if auto else 2300) / 29,
            'centers': {str(i): [x, y] for i in range(242)}, 'primary_frames': 242,
            'adjacent_primary_pairs': 241, 'same_id_pairs': 241, 'id_switches': 0, 'id_retention_pct': 100,
        }
    pairs = {name: {'paired_frames': 242, 'center_mean_px': px, 'center_p95_px': px, 'center_max_px': px}
             for name, px in (('B_vs_A', 3), ('C_vs_A', 5), ('C_vs_B', 4))}
    return {'experiment': 'av15', 'source_clip': '102', 'requested_frames': 242, 'runs': runs, 'comparisons': pairs}


class Av15ArchiveTests(unittest.TestCase):
    def test_publish_preserves_history_and_keeps_cnn_and_prediction_ranks_separate(self):
        prior = ab.read_csv_rows(ab.SUMMARY_PATH)[:212]
        self.assertEqual(len(prior), 212)
        old = ab.EXPERIMENTS / 'av14_20261231T042155266221Z.json'
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temp)
            directory = root / 'experiments'
            directory.mkdir()
            summary, report, readme = directory / 'summary.csv', directory / 'report.md', root / 'README.md'
            report.write_text('## 26. AV-14\nHistory\n## Engineering Limits\n', encoding='utf-8')
            readme.write_text('### 2.19 AV-14\nHistory\n## 3. 消融实验与传输实测\n', encoding='utf-8')
            source = directory / 'av15_fixture.json'
            result = observation()
            source.write_text(json.dumps(result), encoding='utf-8')
            older = directory / old.name
            older.write_bytes(old.read_bytes())
            with patch.multiple(ab, PROJECT_ROOT=root, EXPERIMENTS=directory, SUMMARY_PATH=summary,
                                REPORT_PATH=report), patch.object(sys, 'argv', ['run_ablation.py', '--av15-archive', str(source)]):
                ab.write_summary_rows(prior)
                ab.main()
                rows = ab.read_csv_rows(summary)
                self.assertEqual(len(rows), 215)
                self.assertEqual([{k: row[k] for k in before} for before, row in zip(prior, rows)], prior)
                self.assertEqual([s['variant'] for s in rows[-3:]], list('ABC'))
                c = rows[-1]
                self.assertEqual((c['p50_infer_ms'], c['p95_infer_ms'], c['p99_infer_ms']), ('0', '69', '79'))
                self.assertEqual((c['p50_cnn_infer_ms'], c['p95_cnn_infer_ms'], c['p99_cnn_infer_ms']), ('41', '77', '81'))
                self.assertEqual((c['center_p95_px_vs_a'], c['center_p95_px_vs_b']), ('5', '4'))
                self.assertEqual(c['queue_wait_p50_ms'], '121.00049999')
                self.assertEqual(c['extrapolation_aborted_frames'], '2')
                self.assertEqual((c['skip_paired_frames_vs_a'], c['cnn_paired_frames_vs_a']), ('161', '81'))
                self.assertEqual(float(c['skip_center_p95_px_vs_a']), 5.0)
                paths = (summary, report, readme)
                published = [p.read_bytes() for p in paths]
                ab.main()
                self.assertEqual([p.read_bytes() for p in paths], published)
                sections = []
                for path in paths[1:]:
                    text = path.read_text(encoding='utf-8')
                    self.assertIn('History', text)
                    self.assertIn('41.0000 / 77.0000 / 81.0000', text)
                    self.assertIn('10/29 (34.48%)', text)
                    self.assertIn('C vs B | 242 | 4.000', text)
                    sections.append(text.split('AV-15 / P22')[1])
                ab.refresh_av14(older)
                self.assertEqual(summary.read_bytes(), published[0])
                for path, section in zip(paths[1:], sections):
                    self.assertEqual(path.read_text(encoding='utf-8').split('AV-15 / P22')[1:], [section])
                other = directory / 'av15_second.json'
                other.write_bytes(source.read_bytes())
                ab.refresh_av15(other)
                self.assertEqual(len(ab.read_csv_rows(summary)), 218)
                published = [p.read_bytes() for p in paths]
                del result['runs']['C']['latency_ms']['encode']
                source.write_text(json.dumps(result), encoding='utf-8')
                with self.assertRaises(ValueError):
                    ab.main()
                self.assertEqual([p.read_bytes() for p in paths], published)

    def test_rejects_loss_fallback_bad_wait_ranks_and_invalid_skip_accounting(self):
        for arm, key, bad in (
                ('A', 'ort_spinning_enabled', False), ('B', 'detect_interval', 'auto'), ('B', 'schema_version', 21),
                ('C', 'frame_indices', [0, 0, *range(2, 242)]), ('C', 'result_overwritten', 1), ('C', 'encode_dropped_frames', 1),
                ('C', 'gpu_transfer_mode', 'D3D11-Sync'), ('B', 'pipeline_wall_fps', 13), ('A', 'effective_fps', 12.2),
                ('C', 'queue_wait_p95_ms', 230.001), ('A', 'queue_wait_p50_ms', float('nan')),
                ('C', 'aborted_indices', [1, 6]), ('C', 'extrapolation_aborted_frames', 1), ('C', 'frames_inferred', 82),
                ('C', 'observed_coverage_pct', 100), ('C', 'matched_frames', 24), ('C', 'cnn_infer_ms', {'p50': 0, 'p95': 69, 'p99': 79})):
            result = observation()
            result['runs'][arm][key] = bad
            with self.subTest(arm=arm, key=key), self.assertRaises(ValueError):
                ab.validate_av15(result)

    def test_recomputes_center_statistics_and_rejects_unordered_tails(self):
        result = observation()
        result['comparisons']['C_vs_B']['center_p95_px'] = 0
        with self.assertRaises(ValueError):
            ab.validate_av15(result)
        result = observation()
        result['runs']['B']['latency_ms']['track']['p95'] = 4
        with self.assertRaises(ValueError):
            ab.validate_av15(result)
