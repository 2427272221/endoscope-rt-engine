import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "cpp_engine" / "build" / "smoke_infer.exe"
MODEL = ROOT / "models" / "polyp_best.onnx"
VIDEO = ROOT / "data" / "test_videos" / "117.mp4"
IMAGE_SIZE = 416
THREADS = 4
TOLERANCE = 1e-4


def python_reference(frame):
    resized = cv2.resize(
        frame, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = np.ascontiguousarray(
        rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    )
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(MODEL), sess_options=options, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    return session.run(None, {input_name: tensor})[0]


class CppSmokeInferTests(unittest.TestCase):
    def test_cpp_smoke_infer_matches_python_onnxruntime(self):
        self.assertTrue(EXE.is_file(), f"Build smoke_infer.exe first: {EXE}")
        self.assertTrue(MODEL.is_file(), f"Model not found: {MODEL}")
        self.assertTrue(VIDEO.is_file(), f"Video not found: {VIDEO}")

        capture = cv2.VideoCapture(str(VIDEO))
        self.assertTrue(capture.isOpened(), f"Unable to open video: {VIDEO}")
        try:
            ok, frame = capture.read()
        finally:
            capture.release()
        self.assertTrue(ok and frame is not None, "Unable to read first frame")

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "cpp_output.f32"
            process = subprocess.run(
                [
                    str(EXE),
                    "--model",
                    str(MODEL),
                    "--video",
                    str(VIDEO),
                    "--frame",
                    "0",
                    "--output",
                    str(output_path),
                    "--warmup",
                    "2",
                    "--runs",
                    "5",
                    "--threads",
                    str(THREADS),
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=180,
            )
            self.assertEqual(
                process.returncode,
                0,
                f"smoke_infer failed\nstdout:\n{process.stdout}\nstderr:\n{process.stderr}",
            )
            self.assertTrue(
                output_path.is_file(), "smoke_infer did not write its raw output"
            )
            raw = np.fromfile(output_path, dtype="<f4")

        self.assertRegex(process.stdout, r"avg_infer_ms=\d+\.\d+")
        match = re.search(r"avg_infer_ms=([0-9.]+)", process.stdout)
        self.assertIsNotNone(match)
        self.assertGreater(float(match.group(1)), 0.0)

        reference = python_reference(frame)
        self.assertEqual(reference.shape, (1, 5, 3549))
        self.assertEqual(raw.size, reference.size)
        cpp_output = raw.reshape(reference.shape)
        self.assertTrue(np.isfinite(cpp_output).all())

        max_abs_diff = float(np.max(np.abs(cpp_output - reference)))
        self.assertLess(
            max_abs_diff,
            TOLERANCE,
            f"max_abs_diff={max_abs_diff:.9f} exceeds tolerance {TOLERANCE}",
        )
        print(f"\nmax_abs_diff={max_abs_diff:.9f} avg_infer_ms={match.group(1)}")


if __name__ == "__main__":
    unittest.main()
