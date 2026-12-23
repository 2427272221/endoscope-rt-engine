import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.benchmark_onnx import WARMUP_FRAMES, measure_end_to_end, measure_pure


class FakeCapture:
    def __init__(self, frames):
        self.frames = iter(frames)

    @staticmethod
    def isOpened():
        return True

    def read(self):
        try:
            return True, next(self.frames)
        except StopIteration:
            return False, None

    @staticmethod
    def release():
        pass


class BenchmarkOnnxTests(unittest.TestCase):
    def test_pure_benchmark_excludes_warmup_from_sample_count(self):
        inputs = [np.zeros((1, 3, 8, 8), dtype=np.float32) for _ in range(59)]
        calls = []

        def runner(value):
            calls.append(value)

        summary, measured_frames = measure_pure(inputs, runner, "cpu")

        self.assertEqual(measured_frames, 59 - WARMUP_FRAMES)
        self.assertEqual(len(calls), 59)
        self.assertEqual(len(summary), 3)

    def test_end_to_end_benchmark_excludes_warmup_frames(self):
        frames = [np.zeros((480, 560, 3), dtype=np.uint8) for _ in range(59)]
        calls = []

        def runner(value):
            calls.append(value)

        with tempfile.TemporaryDirectory() as temp_dir:
            video_path = Path(temp_dir) / "117.mp4"
            video_path.touch()
            with patch(
                "tools.benchmark_onnx.cv2.VideoCapture",
                side_effect=lambda _: FakeCapture(frames),
            ):
                summary, measured_frames = measure_end_to_end(
                    video_path, runner, 416, "cpu"
                )

        self.assertEqual(measured_frames, 59 - WARMUP_FRAMES)
        self.assertEqual(len(calls), 59)
        self.assertEqual(len(summary), 3)


if __name__ == "__main__":
    unittest.main()
