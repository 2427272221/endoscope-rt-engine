import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from tools import quantize_static_qdq as qdq


class QuantizeStaticQdqTests(unittest.TestCase):
    def test_sample_positions_is_bounded_and_deterministic(self):
        positions = qdq.sample_positions(614, 128)
        self.assertEqual(len(positions), 128)
        self.assertEqual(positions[0], 0)
        self.assertEqual(positions[-1], 613)
        self.assertEqual(positions, sorted(set(positions)))
        self.assertEqual(qdq.sample_positions(3, 8), [0, 1, 2])

    def test_find_tail_nodes_excludes_reachable_decode_ops_after_last_conv(self):
        nodes = [
            SimpleNamespace(
                op_type="Conv", name="head_conv", input=["x"], output=["conv_out"]
            ),
            SimpleNamespace(
                op_type="Sigmoid", name="head_sigmoid", input=["conv_out"], output=["sig_out"]
            ),
            SimpleNamespace(
                op_type="Reshape", name="head_reshape", input=["sig_out"], output=["reshape_out"]
            ),
            SimpleNamespace(
                op_type="Add", name="head_add", input=["reshape_out"], output=["output"]
            ),
        ]
        model = SimpleNamespace(
            graph=SimpleNamespace(
                node=nodes, output=[SimpleNamespace(name="output")]
            )
        )
        with patch.object(qdq.onnx, "load", return_value=model):
            names, ops = qdq.find_tail_nodes(Path("model.onnx"))
        self.assertEqual(names, ["head_sigmoid", "head_reshape", "head_add"])
        self.assertEqual(ops, ["Sigmoid", "Reshape", "Add"])

    def test_main_uses_qdq_int8_per_channel_and_writes_comparison_rows(self):
        frames = [np.zeros((8, 8, 3), dtype=np.uint8) for _ in range(120)]
        tensor = np.zeros((1, 3, 416, 416), dtype=np.float32)
        fake_input = SimpleNamespace(name="images")
        fake_onnx_model = object()
        latency = {
            "pure_avg_ms": 1.0,
            "pure_p99_ms": 2.0,
            "e2e_avg_ms": 3.0,
            "e2e_p99_ms": 4.0,
            "fps": 333.333,
            "frames": 49,
        }
        benchmark_rows = []
        validation_rows = []

        with tempfile.TemporaryDirectory(dir=qdq.PROJECT_ROOT) as temp_dir:
            temp = Path(temp_dir)
            model_path = temp / "polyp_best.onnx"
            video_path = temp / "117.mp4"
            output_path = temp / "polyp_best_int8_qdq.onnx"
            benchmark_path = temp / "benchmark.csv"
            validation_path = temp / "validation.csv"
            model_path.touch()
            video_path.touch()

            def fake_quantize(_model, output, _reader, **kwargs):
                Path(output).write_bytes(b"quantized")
                fake_quantize.kwargs = kwargs

            def fake_map50(path, _data, _image_size, _workers):
                return 0.50 if Path(path) == model_path else 0.48

            with patch.object(qdq, "collect_frames", return_value=frames), patch.object(
                qdq, "prepare_frame", return_value=tensor
            ), patch.object(
                qdq.ort, "InferenceSession", return_value=SimpleNamespace(
                    get_inputs=lambda: [fake_input]
                ),
            ), patch.object(
                qdq, "find_tail_nodes", return_value=(
                    ["decode_sigmoid", "decode_reshape"], ["Sigmoid", "Reshape"]
                ),
            ), patch.object(qdq, "quantize_static", side_effect=fake_quantize), patch.object(
                qdq.onnx, "load", return_value=fake_onnx_model
            ), patch.object(qdq.onnx.checker, "check_model"), patch.object(
                qdq, "alignment_metrics", return_value={
                    "top_box_iou_avg": 0.99,
                    "top_box_iou_p05": 0.95,
                    "top_box_iou_min": 0.90,
                    "top_box_iou_samples": 120,
                },
            ), patch.object(
                qdq, "benchmark_latency", return_value=latency
            ), patch.object(
                qdq, "evaluate_map50", side_effect=fake_map50
            ), patch.object(
                qdq, "write_validation_row", side_effect=lambda _path, row: validation_rows.append(row)
            ), patch.object(
                qdq, "upsert_benchmark_row", side_effect=lambda _path, row: benchmark_rows.append(row)
            ), patch.object(
                sys, "argv", [
                    "quantize_static_qdq.py",
                    "--model",
                    str(model_path),
                    "--output",
                    str(output_path),
                    "--source",
                    str(temp),
                    "--video",
                    str(video_path),
                    "--benchmark",
                    str(benchmark_path),
                    "--validation-output",
                    str(validation_path),
                ],
            ):
                qdq.main()

        self.assertEqual(fake_quantize.kwargs["quant_format"], qdq.QuantFormat.QDQ)
        self.assertEqual(fake_quantize.kwargs["activation_type"], qdq.QuantType.QUInt8)
        self.assertEqual(fake_quantize.kwargs["weight_type"], qdq.QuantType.QInt8)
        self.assertTrue(fake_quantize.kwargs["per_channel"])
        self.assertEqual(
            fake_quantize.kwargs["nodes_to_exclude"],
            ["decode_sigmoid", "decode_reshape"],
        )
        self.assertEqual(
            [row["Model Variant"] for row in benchmark_rows],
            ["ONNX FP32", "ONNX Static QDQ INT8"],
        )
        self.assertEqual(len(validation_rows), 1)
        self.assertEqual(validation_rows[0]["calibration_frames"], 120)
        self.assertEqual(validation_rows[0]["fp32_val_map50"], "0.500000")
        self.assertEqual(validation_rows[0]["int8_val_map50"], "0.480000")


if __name__ == "__main__":
    unittest.main()
