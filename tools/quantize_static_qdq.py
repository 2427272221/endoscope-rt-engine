"""Create and validate a static QDQ INT8 model for the polyp detector."""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import yaml
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.pipeline import decode_detections, prepare_frame, probe_video

DEFAULT_MODEL = PROJECT_ROOT / "models/polyp_best.onnx"
DEFAULT_OUTPUT = PROJECT_ROOT / "models/polyp_best_int8_qdq.onnx"
DEFAULT_SOURCE = PROJECT_ROOT / "data/test_videos"
DEFAULT_VIDEO = PROJECT_ROOT / "data/test_videos/117.mp4"
DEFAULT_DATA = PROJECT_ROOT / "data/ldpolyp.yaml"
DEFAULT_BENCHMARK = PROJECT_ROOT / "experiments/onnx_benchmark.csv"
DEFAULT_VALIDATION = PROJECT_ROOT / "experiments/quantize_static_qdq_validation.csv"
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}
TAIL_DECODE_OPS = {
    "Add",
    "Concat",
    "Div",
    "Gather",
    "Mul",
    "Reshape",
    "Sigmoid",
    "Slice",
    "Softmax",
    "Sub",
    "Transpose",
}
WARMUP_FRAMES = 10


def natural_key(path):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", str(path))
    ]


def sample_positions(total, count):
    if total <= 0 or count <= 0:
        return []
    if count >= total:
        return list(range(total))
    return sorted(
        {
            int(round(position))
            for position in np.linspace(0, total - 1, count)
        }
    )


def list_sources(source):
    source = Path(source)
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise FileNotFoundError(f"Calibration source does not exist: {source}")
    videos = sorted(
        [path for path in source.iterdir() if path.is_file() and path.suffix.lower() == ".mp4"],
        key=natural_key,
    )
    if videos:
        return videos
    images = sorted(
        [path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS],
        key=natural_key,
    )
    if not images:
        raise FileNotFoundError(f"No MP4 videos or image files found under: {source}")
    return images


def read_video_samples(path, count):
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open calibration video: {path}")
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        positions = sample_positions(total, count)
        samples = []
        for position in positions:
            capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            ok, frame = capture.read()
            if ok and frame is not None:
                samples.append(frame)
        return samples
    finally:
        capture.release()


def collect_frames(source, target_count):
    if not 120 <= target_count <= 160:
        raise ValueError("calibration frame count must be between 120 and 160")
    paths = list_sources(source)
    if all(path.suffix.lower() == ".mp4" for path in paths):
        counts = []
        for path in paths:
            _, _, _, total = probe_video(path)
            counts.append(max(1, int(total)))
        total_source = sum(counts)
        requested = [
            max(1, int(round(target_count * count / total_source)))
            for count in counts
        ]
        while sum(requested) > target_count:
            index = max(range(len(requested)), key=requested.__getitem__)
            if requested[index] > 1:
                requested[index] -= 1
            else:
                break
        while sum(requested) < target_count:
            index = max(range(len(counts)), key=counts.__getitem__)
            requested[index] += 1
        frames = []
        for path, count in zip(paths, requested):
            frames.extend(read_video_samples(path, count))
    else:
        selected = sample_positions(len(paths), target_count)
        frames = []
        for index in selected:
            frame = cv2.imread(str(paths[index]), cv2.IMREAD_COLOR)
            if frame is not None:
                frames.append(frame)
    if len(frames) < 120 or len(frames) > 160:
        raise RuntimeError(f"Collected {len(frames)} calibration frames, expected 120-160")
    return frames


class VideoCalibrationDataReader(CalibrationDataReader):
    def __init__(self, frames, input_name, image_size):
        self._batches = [
            {input_name: prepare_frame(frame, image_size)} for frame in frames
        ]
        self._index = 0

    def get_next(self):
        if self._index >= len(self._batches):
            return None
        batch = self._batches[self._index]
        self._index += 1
        return batch

    def rewind(self):
        self._index = 0


def find_tail_nodes(model_path):
    model = onnx.load(str(model_path))
    producers = {}
    for index, node in enumerate(model.graph.node):
        for output in node.output:
            producers[output] = index

    reachable = set()
    pending = [output.name for output in model.graph.output]
    while pending:
        name = pending.pop()
        index = producers.get(name)
        if index is None or index in reachable:
            continue
        reachable.add(index)
        pending.extend(model.graph.node[index].input)

    conv_indices = [
        index
        for index in reachable
        if model.graph.node[index].op_type == "Conv"
    ]
    last_conv = max(conv_indices) if conv_indices else -1
    excluded = []
    for index, node in enumerate(model.graph.node):
        if index <= last_conv or index not in reachable:
            continue
        if node.op_type in TAIL_DECODE_OPS and node.name:
            excluded.append(node.name)
    return excluded, [model.graph.node[index].op_type for index in sorted(reachable) if index > last_conv and model.graph.node[index].op_type in TAIL_DECODE_OPS]


def create_session(model_path):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def latency_summary(values):
    values = np.asarray(values, dtype=np.float64)
    return {
        "avg_ms": float(values.mean()),
        "p99_ms": float(np.percentile(values, 99)),
        "fps": float(1000.0 / values.mean()) if values.mean() > 0 else math.inf,
    }


def run_once(session, input_name, tensor):
    return session.run(None, {input_name: tensor})[0]


def box_iou(box_a, box_b):
    left = max(float(box_a[0]), float(box_b[0]))
    top = max(float(box_a[1]), float(box_b[1]))
    right = min(float(box_a[2]), float(box_b[2]))
    bottom = min(float(box_a[3]), float(box_b[3]))
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(
        0.0, float(box_a[3]) - float(box_a[1])
    )
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(
        0.0, float(box_b[3]) - float(box_b[1])
    )
    union = area_a + area_b - intersection
    return intersection / union if union > 0.0 else 0.0


def top_confidence_box(output, width, height, image_size):
    detections = decode_detections(output, image_size, width, height)
    if len(detections) == 0:
        return None
    return detections[int(np.argmax(detections[:, 4]))]


def alignment_metrics(fp_model, int8_model, samples, image_size):
    fp_session = create_session(fp_model)
    int8_session = create_session(int8_model)
    fp_name = fp_session.get_inputs()[0].name
    int8_name = int8_session.get_inputs()[0].name
    ious = []
    for frame, tensor in samples:
        height, width = frame.shape[:2]
        fp_box = top_confidence_box(
            run_once(fp_session, fp_name, tensor), width, height, image_size
        )
        int8_box = top_confidence_box(
            run_once(int8_session, int8_name, tensor), width, height, image_size
        )
        if fp_box is None and int8_box is None:
            ious.append(1.0)
        elif fp_box is None or int8_box is None:
            ious.append(0.0)
        else:
            ious.append(box_iou(fp_box, int8_box))
    return {
        "top_box_iou_avg": float(np.mean(ious)),
        "top_box_iou_p05": float(np.percentile(ious, 5)),
        "top_box_iou_min": float(np.min(ious)),
        "top_box_iou_samples": len(ious),
    }


def benchmark_latency(model_path, inputs, video_path, image_size):
    session = create_session(model_path)
    input_name = session.get_inputs()[0].name
    for tensor in inputs[:WARMUP_FRAMES]:
        run_once(session, input_name, tensor)
    pure_values = []
    for tensor in inputs[WARMUP_FRAMES:]:
        start = time.perf_counter_ns()
        run_once(session, input_name, tensor)
        pure_values.append((time.perf_counter_ns() - start) / 1_000_000.0)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open benchmark video: {video_path}")
    e2e_values = []
    try:
        for _ in range(WARMUP_FRAMES):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Video ended during latency warmup")
            run_once(session, input_name, prepare_frame(frame, image_size))
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            start = time.perf_counter_ns()
            run_once(session, input_name, prepare_frame(frame, image_size))
            e2e_values.append((time.perf_counter_ns() - start) / 1_000_000.0)
    finally:
        capture.release()
    if not pure_values or not e2e_values:
        raise RuntimeError("No latency samples were collected")
    pure = latency_summary(pure_values)
    e2e = latency_summary(e2e_values)
    return {
        "pure_avg_ms": pure["avg_ms"],
        "pure_p99_ms": pure["p99_ms"],
        "e2e_avg_ms": e2e["avg_ms"],
        "e2e_p99_ms": e2e["p99_ms"],
        "fps": e2e["fps"],
        "frames": len(e2e_values),
    }


def validation_available(data_path):
    if not Path(data_path).is_file():
        return False
    config = yaml.safe_load(Path(data_path).read_text(encoding="utf-8"))
    root = Path(config.get("path", "."))
    if not root.is_absolute():
        root = Path(data_path).parent / root
    val = Path(config.get("val", ""))
    image_dir = val if val.is_absolute() else root / val
    label_dir = Path(str(image_dir).replace("/images/", "/labels/").replace("\\images\\", "\\labels\\"))
    if not label_dir.is_dir():
        label_dir = image_dir.parent.parent / "labels" / image_dir.name
    return image_dir.is_dir() and label_dir.is_dir() and any(label_dir.glob("*.txt"))


def evaluate_map50(model_path, data_path, image_size, workers):
    if not validation_available(data_path):
        return None
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    metrics = model.val(
        data=str(data_path),
        imgsz=image_size,
        batch=1,
        device="cpu",
        workers=workers,
        plots=False,
        verbose=False,
    )
    return float(metrics.box.map50)


def upsert_benchmark_row(path, row):
    path = Path(path)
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
    rows = []
    if path.is_file():
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames or fieldnames
            rows = [item for item in reader if item.get("Model Variant") != row["Model Variant"]]
    rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_validation_row(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(
        description="Create and compare a static QDQ INT8 detector model."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--validation-output", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--calibration-frames", type=int, default=128)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"FP32 model does not exist: {args.model}")
    if not args.video.is_file():
        parser.error(f"Benchmark video does not exist: {args.video}")

    frames = collect_frames(args.source, args.calibration_frames)
    samples = [(frame, prepare_frame(frame, args.imgsz)) for frame in frames]
    input_name = ort.InferenceSession(
        str(args.model), providers=["CPUExecutionProvider"]
    ).get_inputs()[0].name
    reader = VideoCalibrationDataReader(frames, input_name, args.imgsz)
    nodes_to_exclude, tail_ops = find_tail_nodes(args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        args.output.unlink()
    print(f"calibration_frames={len(frames)}")
    print(f"nodes_to_exclude={len(nodes_to_exclude)}")
    print(f"excluded_tail_ops={','.join(tail_ops) or 'none'}")
    quantize_static(
        str(args.model),
        str(args.output),
        reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=nodes_to_exclude,
    )
    if not args.output.is_file():
        raise RuntimeError(f"Quantization did not produce: {args.output}")
    quantized_model = onnx.load(str(args.output))
    onnx.checker.check_model(quantized_model)

    alignment = alignment_metrics(args.model, args.output, samples, args.imgsz)
    fp32_latency = benchmark_latency(
        args.model, [tensor for _, tensor in samples], args.video, args.imgsz
    )
    int8_latency = benchmark_latency(
        args.output, [tensor for _, tensor in samples], args.video, args.imgsz
    )
    fp32_map50 = evaluate_map50(args.model, args.data, args.imgsz, args.workers)
    int8_map50 = evaluate_map50(args.output, args.data, args.imgsz, args.workers)

    def format_optional(value, digits=6):
        return "" if value is None else f"{value:.{digits}f}"

    validation = {
        "fp32_model": str(args.model.relative_to(PROJECT_ROOT)),
        "int8_model": str(args.output.relative_to(PROJECT_ROOT)),
        "calibration_frames": len(frames),
        "excluded_tail_nodes": len(nodes_to_exclude),
        "excluded_tail_ops": ",".join(tail_ops),
        "top_box_iou_avg": f"{alignment['top_box_iou_avg']:.6f}",
        "top_box_iou_p05": f"{alignment['top_box_iou_p05']:.6f}",
        "top_box_iou_min": f"{alignment['top_box_iou_min']:.6f}",
        "top_box_iou_samples": alignment["top_box_iou_samples"],
        "fp32_pure_avg_ms": f"{fp32_latency['pure_avg_ms']:.6f}",
        "fp32_pure_p99_ms": f"{fp32_latency['pure_p99_ms']:.6f}",
        "fp32_e2e_avg_ms": f"{fp32_latency['e2e_avg_ms']:.6f}",
        "fp32_e2e_p99_ms": f"{fp32_latency['e2e_p99_ms']:.6f}",
        "fp32_fps": f"{fp32_latency['fps']:.6f}",
        "int8_pure_avg_ms": f"{int8_latency['pure_avg_ms']:.6f}",
        "int8_pure_p99_ms": f"{int8_latency['pure_p99_ms']:.6f}",
        "int8_e2e_avg_ms": f"{int8_latency['e2e_avg_ms']:.6f}",
        "int8_e2e_p99_ms": f"{int8_latency['e2e_p99_ms']:.6f}",
        "int8_fps": f"{int8_latency['fps']:.6f}",
        "fp32_val_map50": format_optional(fp32_map50),
        "int8_val_map50": format_optional(int8_map50),
        "val_map50_delta": format_optional(
            None
            if fp32_map50 is None or int8_map50 is None
            else int8_map50 - fp32_map50
        ),
        "active_ep": "CPUExecutionProvider",
    }
    write_validation_row(args.validation_output, validation)

    upsert_benchmark_row(
        args.benchmark,
        {
            "Model Variant": "ONNX FP32",
            "Avg Latency ms": f"{fp32_latency['e2e_avg_ms']:.3f}",
            "P99 Latency ms": f"{fp32_latency['e2e_p99_ms']:.3f}",
            "FPS": f"{fp32_latency['fps']:.3f}",
            "Val mAP50": format_optional(fp32_map50),
            "Pure Avg Latency ms": f"{fp32_latency['pure_avg_ms']:.3f}",
            "Pure P99 Latency ms": f"{fp32_latency['pure_p99_ms']:.3f}",
            "End-to-End Avg Latency ms": f"{fp32_latency['e2e_avg_ms']:.3f}",
            "End-to-End P99 Latency ms": f"{fp32_latency['e2e_p99_ms']:.3f}",
            "Device": "cpu",
            "ONNX Runtime Provider": "CPUExecutionProvider",
            "Frames": str(fp32_latency["frames"]),
            "Warmup Frames": str(WARMUP_FRAMES),
        },
    )
    upsert_benchmark_row(
        args.benchmark,
        {
            "Model Variant": "ONNX Static QDQ INT8",
            "Avg Latency ms": f"{int8_latency['e2e_avg_ms']:.3f}",
            "P99 Latency ms": f"{int8_latency['e2e_p99_ms']:.3f}",
            "FPS": f"{int8_latency['fps']:.3f}",
            "Val mAP50": format_optional(int8_map50),
            "Pure Avg Latency ms": f"{int8_latency['pure_avg_ms']:.3f}",
            "Pure P99 Latency ms": f"{int8_latency['pure_p99_ms']:.3f}",
            "End-to-End Avg Latency ms": f"{int8_latency['e2e_avg_ms']:.3f}",
            "End-to-End P99 Latency ms": f"{int8_latency['e2e_p99_ms']:.3f}",
            "Device": "cpu",
            "ONNX Runtime Provider": "CPUExecutionProvider",
            "Frames": str(int8_latency["frames"]),
            "Warmup Frames": str(WARMUP_FRAMES),
        },
    )
    print(f"top_box_iou_avg={alignment['top_box_iou_avg']:.6f}")
    print(f"top_box_iou_p05={alignment['top_box_iou_p05']:.6f}")
    print(f"top_box_iou_min={alignment['top_box_iou_min']:.6f}")
    print(f"fp32_pure_avg_ms={fp32_latency['pure_avg_ms']:.3f}")
    print(f"int8_pure_avg_ms={int8_latency['pure_avg_ms']:.3f}")
    print(f"fp32_e2e_avg_ms={fp32_latency['e2e_avg_ms']:.3f}")
    print(f"int8_e2e_avg_ms={int8_latency['e2e_avg_ms']:.3f}")
    print(f"fp32_fps={fp32_latency['fps']:.3f}")
    print(f"int8_fps={int8_latency['fps']:.3f}")
    print(f"fp32_val_map50={format_optional(fp32_map50)}")
    print(f"int8_val_map50={format_optional(int8_map50)}")
    print(f"validation_csv={args.validation_output}")
    print(f"benchmark_csv={args.benchmark}")
    print(f"int8_model={args.output}")


if __name__ == "__main__":
    main()
