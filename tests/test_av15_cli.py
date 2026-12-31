"""Post-capture queue boundaries and same-frame CNN fallback in the Release CLI."""
import math
from pathlib import Path
import subprocess
import tempfile
import unittest

import cv2
import numpy as np

from experiments.eval_segmentation import fixture_detector
from experiments.run_ablation import CPP_CLI, run_cpp_case


class SchedulingCliTests(unittest.TestCase):
    def test_invalid_spin_values_fail_before_model_load(self):
        for args in ([], ['2'], ['-1'], ['01'], ['true'], ['0.0']):
            with self.subTest(args=args):
                result = subprocess.run([CPP_CLI, '--ort-spin', *args], capture_output=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(b'--ort-spin', result.stderr)

    def test_queue_boundaries_and_same_frame_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model, video = root / 'detector.onnx', root / 'scene.avi'
            fixture_detector(model, channels=5)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'FFV1'), 25, (560, 480))
            self.assertTrue(writer.isOpened())
            try:
                rng = np.random.default_rng(42)
                for _ in range(2):
                    image = rng.integers(20, 210, (480, 560, 3), dtype=np.uint8)
                    for _ in range(4):
                        writer.write(image)
            finally:
                writer.release()
            common = ('--ep', 'cpu', '--threads', '2', '--gpu-preprocess', 'cpu', '--audio-source', 'off',
                      '--no-governor', '--no-stage2', '--phi-mask', 'off')
            for spin, interval in ((None, 'auto'), ('0', '1'), ('1', '1')):
                with self.subTest(spin=spin):
                    args = (*common, '--detect-interval', interval)
                    if spin is not None:
                        args += ('--ort-spin', spin)
                    run = run_cpp_case('cpp_fifo', video, model, root, args)
                    sample, rows = run['av15'], run['frames']
                    self.assertIs(sample['ort_spinning_enabled'], spin == '1')
                    self.assertEqual([int(row['frame_index']) for row in rows], list(range(8)))
                    waits = []
                    for row in rows:
                        times = [int(row[key]) for key in ('capture_ns', 'input_ready_ns', 'input_taken_ns',
                                 'infer_start_ns', 'infer_done_ns', 'output_ready_ns', 'output_taken_ns', 'postprocess_start_ns')]
                        self.assertEqual(times, sorted(times))
                        wait = (times[2] - times[1] + times[6] - times[5] + int(row['media_wait_ns'])) / 1e6
                        self.assertAlmostEqual(float(row['queue_wait_ms']), wait, delta=.000501)
                        waits.append(wait)
                    for p in (50, 95):
                        self.assertAlmostEqual(sample[f'queue_wait_p{p}_ms'], sorted(waits)[math.ceil(len(waits)*p/100)-1])
                    if interval == 'auto':
                        self.assertEqual(rows[3]['infer_skipped'], '1')
                        self.assertEqual(float(rows[3]['infer_ms']), 0)
                        self.assertEqual(rows[4]['extrapolation_aborted'], '1')
                        self.assertEqual(rows[4]['infer_skipped'], '0')
                        self.assertGreater(int(rows[4]['detections']), 0)
                        self.assertGreater(sample['extrapolation_aborted_frames'], 0)
                    else:
                        self.assertEqual(sample['infer_skipped_frames'], 0)
                        self.assertEqual(sample['extrapolation_aborted_frames'], 0)
