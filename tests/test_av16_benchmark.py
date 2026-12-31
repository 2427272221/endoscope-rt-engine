"""AV-16: independent localization, tail boundaries and native artifact attenuation."""
import subprocess
import tempfile
import unittest
from pathlib import Path

from experiments import benchmark_av16 as bench


class Av16Tests(unittest.TestCase):
    def test_unknown_missing_and_zero_overlap_are_different(self):
        box = (0, 0, 10, 10)
        scores = bench.localization({'1': box, '2': (30, 40, 40, 50), '4': box},
                                    {'1': box, '2': box, '3': box})
        self.assertEqual(scores['gt_pairs'], 2)
        self.assertEqual(scores['gt_center_mean_px'], 25)
        self.assertEqual(scores['gt_center_p95_px'], 50)
        self.assertAlmostEqual(scores['gt_miou'], 1 / 3)
        self.assertEqual(scores['matched_frames'], 1)
        missing = bench.localization({}, {'1': box})
        self.assertIsNone(missing['gt_center_mean_px'])
        self.assertEqual(missing['gt_miou'], 0)

    def test_tail_uses_inclusive_source_indices_and_common_primary_only(self):
        a = {str(i): (0, 0, 10, 10) for i in range(130, 154)}
        c = {str(i): (d, 0, d + 10, 10) for i, d in [(130, 9), (131, 12), (152, 7), (153, 19), (160, 90)]}
        self.assertEqual(bench.drift(a, c, [131, 153]), {
            'all_pairs': 4, 'all_p95_px': 19, 'cnn_pairs': 2, 'cnn_p95_px': 9,
            'tail_pairs': 2, 'tail_p95_px': 12})

    def test_invalid_controls_rejected_before_loading_media(self):
        for flag, args in [('--kalman-track', ('-1', '2', 'true', '01')), ('--fec-group', ('1', '-1', '33', '4.1'))]:
            for value in args:
                with self.subTest(flag=flag, value=value):
                    run = subprocess.run([bench.CPP_CLI, flag, value], capture_output=True, timeout=10)
                    self.assertNotEqual(run.returncode, 0)
                    self.assertIn(flag.encode(), run.stderr)

    def test_native_glare_and_blur_penalize_boxes_before_tracking(self):
        with tempfile.TemporaryDirectory() as directory:
            result = bench.inject(Path(directory))
        self.assertAlmostEqual(result['clear']['top_polyp_score'], .97, places=5)
        self.assertAlmostEqual(result['glare']['glare_ratio'], .5, places=4)
        self.assertLess(result['blur']['sharpness_score'], 40)
        for name in ('glare', 'blur'):
            self.assertEqual(result[name]['artifact_suppressed'], 1)
            self.assertLess(result[name]['top_polyp_score'], .6)
            self.assertLess(result[name]['clear_frame_ratio'], result['clear']['clear_frame_ratio'])
