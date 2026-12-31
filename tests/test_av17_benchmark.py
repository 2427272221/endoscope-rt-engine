"""AV-17 archive validation and labeled optical stress controls, without inference."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments import benchmark_av17 as bench
from experiments import run_ablation as ab


BOX = [10, 10, 20, 20]
MISLOCATED = [40, 50, 50, 60]  # zero IoU and a 50 px center error


def observations():
    result = {
        'experiment': 'av17', 'archive_version': 1, 'measured_at_utc': '2026-01-01T00:00:00+00:00',
        'c1_flags': list(bench.C1_FLAGS), 'optical_models': bench.OPTICAL_MODELS,
        'media_format': [bench.WIDTH, bench.HEIGHT, bench.FPS],
        'sha256': {p.relative_to(bench.ROOT).as_posix(): 'a' * 64 for p in (
            bench.CPP_CLI, bench.MODEL, *(bench.VIDEO_DIR / c for c in bench.TEST_FRAMES))},
        'labels': {clip: {str(i): BOX if i < positives else None for i in range(positives + negatives)}
                   for clip, (positives, negatives) in bench.LABEL_COUNTS.items()},
        'runs': [],
    }
    for trial, arm, scene, clip in bench.PLAN:
        start, stop = bench.case_window(scene, clip)
        n = stop - start
        fused = arm == 'F1'
        is_glare, is_blur = scene == 'modeled_glare', scene == 'modeled_blur'
        attenuated = int(is_glare or is_blur)
        rate = 10 if trial == 'pair-2' else 20
        flags = {name: [] for name in bench.FRAME_FLAGS}
        flags['gray_plane_reused'] = [1] if fused else []
        flags['primary_track_measured'] = [0]
        if attenuated:
            flags['artifact_flagged'] = [0, 1]  # second frame has no candidate
            flags['artifact_suppressed'] = flags['glare_suppressed' if is_glare else 'blur_suppressed'] = [0]
        quality = {'artifact_ms': [.25 if fused else .5] * n, 'glare_ratio': [0.01] * n,
                   'sharpness_score': [80] * n, 'confidence_scale': [1] * n}
        if is_glare:
            quality['glare_ratio'][:2] = [.5, .5]
        elif is_blur:
            quality['sharpness_score'][:2] = [0, 0]
        if attenuated:
            quality['confidence_scale'][:2] = [.5, .5]
        result['runs'].append(dict(
            trial=trial, arm=arm, scene=scene, source_clip=clip, decoder='FFmpeg-CPU', active_ep='CPUExecutionProvider',
            detect_interval='auto', ort_spinning_enabled=False, kalman_track=True,
            frames_captured=n, frames_processed=n, yuv_direct_frames=n if scene == 'raw' else 0,
            effective_fps=rate, decision_span_ns=n * 10**9 // rate, pipeline_wall_s=n / rate + 1,
            artifact_suppressed_frames=attenuated, boxes={'0': BOX, '1': MISLOCATED, '50': BOX}, flags=flags, quality=quality,
            av17=dict(schema_version=24, fused_frontend_active=fused, gray_plane_reused_frames=int(fused),
                      blur_suppressed_frames=int(is_blur)), **dict.fromkeys(bench.CPP_COUNTERS, 0)))
    return result


class Av17BenchmarkTests(unittest.TestCase):
    def test_pools_frames_and_decision_time_not_means_and_keeps_misses_in_miou(self):
        runs, pooled, raw = bench.summarize(observations())
        self.assertEqual(raw['gt_positive_frames'], 68)  # each unique original clip once
        self.assertEqual((pooled['F1']['gt_positive_frames'], pooled['F1']['gt_pairs'], pooled['F1']['matched_frames']),
                         (58, 4, 2))
        self.assertEqual(pooled['F1']['gt_center_mean_px'], 25)
        self.assertEqual(pooled['F1']['gt_center_p95_px'], 50)
        self.assertAlmostEqual(pooled['F1']['gt_miou'], 2 / 58)
        self.assertAlmostEqual(pooled['F1']['effective_fps'], 2 / (1 / 10 + 1 / 20))
        self.assertEqual((runs[-2]['glare_suppressed_frames'], runs[-2]['glare_threshold_frames']), (1, 2))
        self.assertEqual((runs[-1]['glare_suppressed_frames'], runs[-1]['blur_suppressed_frames']), (0, 1))

    def test_rejects_wrong_geometry_settings_and_suppression_evidence(self):
        baseline = observations()
        bad = copy.deepcopy(baseline)
        bad['runs'][0]['av17']['fused_frontend_active'] = True
        with self.assertRaisesRegex(ValueError, 'requested C1/P24 path'):
            bench.summarize(bad)
        bad = copy.deepcopy(baseline)
        bad['runs'][:2] = reversed(bad['runs'][:2])
        with self.assertRaisesRegex(ValueError, 'counterbalanced'):
            bench.summarize(bad)
        bad = copy.deepcopy(baseline)
        bad['labels']['103.mp4']['0'] = [0, 0, 561, 20]
        with self.assertRaisesRegex(ValueError, 'Invalid AV17 box'):
            bench.summarize(bad)
        bad = copy.deepcopy(baseline)
        bad['runs'][-1]['flags']['glare_suppressed'] = [0]
        with self.assertRaisesRegex(ValueError, 'suppression'):
            bench.summarize(bad)
        bad = copy.deepcopy(baseline)
        blur = bad['runs'][-1]
        blur['flags']['blur_suppressed'] = blur['flags']['artifact_suppressed'] = []
        blur['av17']['blur_suppressed_frames'] = blur['artifact_suppressed_frames'] = 0
        with self.assertRaisesRegex(ValueError, 'independent native candidate attenuation'):
            bench.summarize(bad)

    def test_modeled_glare_saturates_locally_and_blur_spreads_an_impulse_along_travel(self):
        import numpy as np

        matte = np.full((100, 120, 3), (40, 65, 90), dtype=np.uint8)
        glare = bench.render_artifact(matte, 'modeled_glare', 20)
        clipped = np.all(glare == 255, axis=2)
        self.assertGreater(np.mean(clipped), .15)
        self.assertLess(np.mean(clipped), .5)
        self.assertTrue(np.all(glare >= matte))
        impulse = np.zeros_like(matte)
        impulse[50, 60] = 255
        blur = bench.render_artifact(impulse, 'modeled_blur', 0)
        ys, xs = np.nonzero(blur[..., 0])
        self.assertGreater(np.ptp(xs), 2 * np.ptp(ys))
        self.assertAlmostEqual(xs.mean(), 60, delta=1)
        self.assertAlmostEqual(ys.mean(), 50, delta=1)
        self.assertLess(blur.max(), 32)

    def test_archive_regeneration_appends_each_round_and_scene_without_touching_history(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            summary, archive = root / 'summary.csv', root / 'observed.json'
            report, readme = root / 'report.md', root / 'README.md'
            report.write_text('## 28. AV-16 legacy value 0.0123456789012\n\n## Engineering Limits\n', encoding='utf-8')
            readme.write_text('### 2.21 AV-16 legacy value 0.0123456789012\n\n## 3. 消融实验与传输实测\n', encoding='utf-8')
            history = [row for row in ab.read_csv_rows(ab.SUMMARY_PATH) if row['experiment'] != 'av17']
            result = observations()
            archive.write_text(json.dumps(result), encoding='utf-8')
            with patch.multiple(ab, PROJECT_ROOT=root, EXPERIMENTS=root, SUMMARY_PATH=summary, REPORT_PATH=report), \
                    contextlib.redirect_stdout(io.StringIO()):
                ab.write_summary_rows(history)
                ab.refresh_av17(archive)
                once = (summary.read_bytes(), report.read_bytes(), readme.read_bytes())
                rows = ab.read_csv_rows(summary)
                self.assertEqual([{k: row[k] for k in previous} for row, previous in zip(rows, history)], history)
                new = rows[len(history):]
                self.assertEqual(len(new), 12)
                self.assertEqual([(r['trial'], r['variant']) for r in new if r['scope'] == 'paired-round'],
                                 [('pair-1', 'F0'), ('pair-1', 'F1'), ('pair-2', 'F1'), ('pair-2', 'F0')])
                blur = next(r for r in new if r['scene'] == 'modeled_blur')
                self.assertEqual((blur['video'], blur['glare_suppressed_frames'], blur['blur_suppressed_frames']),
                                 ('117.mp4', '0', '1'))
                ab.refresh_av17(archive)
                self.assertEqual((summary.read_bytes(), report.read_bytes(), readme.read_bytes()), once)
                text = report.read_text(encoding='utf-8')
                self.assertIn('AV-16 legacy value 0.0123456789012', text)
                self.assertIn('Modeled stress (not naturally captured artifacts)', text)
                self.assertIn('the <0.25 ms target was **not met**', text)
                result['runs'].pop()
                archive.write_text(json.dumps(result), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'scene observations'):
                    ab.refresh_av17(archive)
                self.assertEqual((summary.read_bytes(), report.read_bytes(), readme.read_bytes()), once)


if __name__ == '__main__':
    unittest.main()
