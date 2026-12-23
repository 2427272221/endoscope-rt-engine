import argparse
import csv
import math
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WARMUP_FRAMES = 10


def prepare_frame(frame, image_size):
    resized = cv2.resize(
        frame, (image_size, image_size), interpolation=cv2.INTER_LINEAR
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor)


def synchronize(device):
    if device != "cpu":
        torch.cuda.synchronize()


def latency_summary(values):
    values = np.asarray(values, dtype=np.float64)
    average = float(values.mean())
    return (
        average,
        float(np.percentile(values, 99)),
        1000.0 / average if average > 0 else math.inf,
    )


def create_session(model_path, providers):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path), sess_options=options, providers=providers
    )


def torch_runner(model_path, device):
    model = YOLO(str(model_path))
    module = model.model.to(device).eval()

    def run(input_array):
        tensor = torch.from_numpy(input_array).to(device)
        with torch.inference_mode():
            output = module(tensor)
        synchronize(device)
        return output

    return run


def ort_runner(session):
    input_name = session.get_inputs()[0].name

    def run(input_array):
        return session.run(None, {input_name: input_array})

    return run


def measure_pure(inputs, runner, device):
    if len(inputs) <= WARMUP_FRAMES:
        raise ValueError(f"At least {WARMUP_FRAMES + 1} inputs are required")
    for input_array in inputs[:WARMUP_FRAMES]:
        runner(input_array)
    values = []
    for input_array in inputs[WARMUP_FRAMES:]:
        synchronize(device)
        start = time.perf_counter_ns()
        runner(input_array)
        synchronize(device)
        values.append((time.perf_counter_ns() - start) / 1_000_000)
    return latency_summary(values), len(values)


def measure_end_to_end(video_path, runner, image_size, device):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    values = []
    try:
        for _ in range(WARMUP_FRAMES):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Video ended during warmup")
            runner(prepare_frame(frame, image_size))

        while True:
            synchronize(device)
            start = time.perf_counter_ns()
            ok, frame = capture.read()
            if not ok:
                break
            runner(prepare_frame(frame, image_size))
            synchronize(device)
            values.append((time.perf_counter_ns() - start) / 1_000_000)
    finally:
        capture.release()
    if not values:
        raise RuntimeError(f"No frames measured from video: {video_path}")
    return latency_summary(values), len(values)


def read_video_frames(video_path):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(frame)
    finally:
        capture.release()
    return frames


def validate_onnx(model_path, image_size):
    model = onnx.load(str(model_path))
    opsets = [item.version for item in model.opset_import]
    if 17 not in opsets:
        raise ValueError(f"Expected ONNX opset 17, found {opsets}: {model_path}")
    shape = [
        dimension.dim_value
        for dimension in model.graph.input[0].type.tensor_type.shape.dim
    ]
    if shape != [1, 3, image_size, image_size]:
        raise ValueError(
            f"Expected static input [1,3,{image_size},{image_size}], found {shape}"
        )


def evaluate_map50(model_path, data_path, image_size, device, workers):
    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(data_path),
        imgsz=image_size,
        batch=1,
        device=device,
        workers=workers,
        plots=False,
        verbose=False,
    )
    return float(metrics.box.map50)


def write_results(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "Model Variant",
        "Avg Latency ms",
        "P99 Latency ms",
        "FPS",
        "Val mAP50",
        "Pure Avg Latency ms",
        "Pure P99 Latency ms",
        "End-to-End Avg Latency ms",
        "End-to-End P99 Latency ms",
        "Device",
        "ONNX Runtime Provider",
        "Frames",
        "Warmup Frames",
    ]
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def print_markdown(rows):
    print("| Model Variant | Avg Latency ms | P99 Latency ms | FPS | Val mAP50 |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(
            f"| {row['Model Variant']} | {row['Avg Latency ms']} | {row['P99 Latency ms']} | "
            f"{row['FPS']} | {row['Val mAP50']} |"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark PyTorch and ONNX polyp detectors."
    )
    parser.add_argument(
        "--weights", type=Path, default=PROJECT_ROOT / "models/polyp_best.pt"
    )
    parser.add_argument(
        "--onnx", type=Path, default=PROJECT_ROOT / "models/polyp_best.onnx"
    )
    parser.add_argument(
        "--int8", type=Path, default=PROJECT_ROOT / "models/polyp_best_int8.onnx"
    )
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data/ldpolyp.yaml")
    parser.add_argument(
        "--video", type=Path, default=PROJECT_ROOT / "data/test_videos/117.mp4"
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "experiments/onnx_benchmark.csv"
    )
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    for required in (args.weights, args.onnx, args.data, args.video):
        if not required.is_file():
            parser.error(f"Required file does not exist: {required}")

    device = (
        0
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    providers = ["CPUExecutionProvider"]
    if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    frames = read_video_frames(args.video)
    if len(frames) != 59:
        raise ValueError(f"Expected 59 frames in {args.video}, found {len(frames)}")
    inputs = [prepare_frame(frame, args.imgsz) for frame in frames]
    validate_onnx(args.onnx, args.imgsz)
    if not args.int8.exists():
        quantize_dynamic(
            str(args.onnx),
            str(args.int8),
            weight_type=QuantType.QInt8,
            per_channel=True,
            reduce_range=True,
        )
    if not args.int8.is_file():
        raise FileNotFoundError(
            f"Quantization did not produce an INT8 model: {args.int8}"
        )

    variants = [
        ("PyTorch FP32", args.weights, torch_runner(args.weights, device), "PyTorch"),
        (
            "ONNX FP32",
            args.onnx,
            ort_runner(create_session(args.onnx, providers)),
            providers[0],
        ),
        (
            "ONNX INT8",
            args.int8,
            ort_runner(create_session(args.int8, providers)),
            providers[0],
        ),
    ]
    rows = []
    for variant, model_path, runner, provider in variants:
        pure_stats, pure_frames = measure_pure(
            inputs, runner, device if variant.startswith("PyTorch") else "cpu"
        )
        e2e_stats, e2e_frames = measure_end_to_end(
            args.video,
            runner,
            args.imgsz,
            device if variant.startswith("PyTorch") else "cpu",
        )
        map50 = evaluate_map50(
            model_path,
            args.data,
            args.imgsz,
            device if variant.startswith("PyTorch") else "cpu",
            args.workers,
        )
        rows.append(
            {
                "Model Variant": variant,
                "Avg Latency ms": f"{e2e_stats[0]:.3f}",
                "P99 Latency ms": f"{e2e_stats[1]:.3f}",
                "FPS": f"{e2e_stats[2]:.3f}",
                "Val mAP50": f"{map50:.6f}",
                "Pure Avg Latency ms": f"{pure_stats[0]:.3f}",
                "Pure P99 Latency ms": f"{pure_stats[1]:.3f}",
                "End-to-End Avg Latency ms": f"{e2e_stats[0]:.3f}",
                "End-to-End P99 Latency ms": f"{e2e_stats[1]:.3f}",
                "Device": str(
                    device if variant.startswith("PyTorch") else "onnxruntime"
                ),
                "ONNX Runtime Provider": provider,
                "Frames": str(min(pure_frames, e2e_frames)),
                "Warmup Frames": str(WARMUP_FRAMES),
            }
        )

    write_results(args.output, rows)
    print_markdown(rows)
    print(f"benchmark csv: {args.output}")
    print(f"int8 model: {args.int8}")


if __name__ == "__main__":
    main()
