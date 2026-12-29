import argparse
import csv
import os
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.phi_masker import mask_phi
from engine.ring_buffer import OverwriteRingBuffer
from engine.tracker_analyzer import LOW_CONF, PolypTrackerAnalyzer


EOF = object()
DEFAULT_VIDEO = PROJECT_ROOT / "data/test_videos/102.mp4"
DEFAULT_MODEL = PROJECT_ROOT / "models/polyp_best.onnx"
CSV_FIELDNAMES: tuple[str, ...] = (
    "frame_index",
    "capture_ns",
    "infer_start_ns",
    "preprocess_done_ns",
    "infer_done_ns",
    "queue_wait_ms",
    "preprocess_ms",
    "infer_ms",
    "e2e_freshness_ms",
)
TRACK_FIELDNAMES: tuple[str, ...] = (
    "active_tracks",
    "confirmed_tracks",
    "primary_track_id",
    "norm_area_pct",
    "track_duration_sec",
    "id_switches",
    "primary_track_measured",
    "decode_ms",
    "track_ms",
)
FIELDNAMES = CSV_FIELDNAMES + TRACK_FIELDNAMES
NMS_IOU_THRESHOLD = 0.45
ROI_COLUMN_MIN = 12.0
ROI_MIN_WIDTH_RATIO = 0.2
HUD_WIDTH = 340
HUD_HEIGHT = 50


def prepare_frame(frame, image_size):
    # Mirrors tools/benchmark_onnx.py:prepare_frame so latency stays comparable.
    resized = cv2.resize(
        frame, (image_size, image_size), interpolation=cv2.INTER_LINEAR
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return np.ascontiguousarray(tensor)


def create_session(model_path, intra_threads):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = intra_threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def probe_video(video_path):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 25.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    return fps, width, height, reported_frames


def compute_roi_box(profile, width, height, threshold=ROI_COLUMN_MIN):
    """Stable ROI from per-column brightness profile; fallback to full frame."""
    widths = float(width)
    heights = float(height)
    fallback = (0.0, 0.0, widths, heights)
    values = np.asarray(profile, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or values.size != int(width):
        return fallback
    bright = np.flatnonzero(values >= float(threshold))
    if bright.size == 0:
        return fallback
    left = int(bright[0])
    right = int(bright[-1]) + 1
    if (right - left) < ROI_MIN_WIDTH_RATIO * widths:
        return fallback
    return (float(left), 0.0, float(right), heights)


def detect_roi_box(video_path, width, height, sample_count=24):
    """Sample frames and aggregate column brightness to detect black borders."""
    if width <= 0 or height <= 0:
        return (0.0, 0.0, float(max(width, 0)), float(max(height, 0)))
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")
    profile = np.zeros(int(width), dtype=np.float64)
    sampled = 0
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            positions = [0]
        else:
            positions = sorted(
                {
                    int(pos)
                    for pos in np.linspace(
                        0, max(total - 1, 0), num=min(sample_count, total) or 1
                    )
                }
            )
        for position in positions:
            if position > 0:
                capture.set(cv2.CAP_PROP_POS_FRAMES, position)
            ok, frame = capture.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            column = np.percentile(gray, 90, axis=0).astype(np.float64)
            if column.size != profile.size:
                continue
            np.maximum(profile, column, out=profile)
            sampled += 1
    finally:
        capture.release()
    if sampled == 0:
        return (0.0, 0.0, float(width), float(height))
    return compute_roi_box(profile, width, height)


def decode_detections(
    output,
    image_size,
    frame_width,
    frame_height,
    conf_threshold=LOW_CONF,
    iou_threshold=NMS_IOU_THRESHOLD,
):
    """Decode YOLO output into xyxy detections in source-frame pixels."""
    array = np.asarray(output, dtype=np.float32)
    if array.ndim == 3:
        array = array[0]
    if array.ndim != 2:
        raise ValueError(f"Unexpected detector output rank: {array.shape}")
    rows, cols = array.shape
    if cols < 5 and rows >= 5:
        array = array.T
    elif rows >= 5 and cols >= 5 and rows <= 8 and rows < cols:
        array = array.T
    if array.shape[1] < 5:
        raise ValueError(
            f"Detector output needs at least 5 values per box: {array.shape}"
        )

    boxes_xywh = array[:, :4]
    class_scores = array[:, 4:]
    if class_scores.shape[1] == 1:
        scores = class_scores[:, 0]
        labels = np.zeros(scores.shape[0], dtype=np.int64)
    else:
        labels = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(class_scores.shape[0]), labels]

    mask = scores >= float(conf_threshold)
    if not np.any(mask):
        return np.zeros((0, 5), dtype=np.float64)

    boxes_xywh = boxes_xywh[mask]
    scores = scores[mask]
    labels = labels[mask]

    scale_x = float(frame_width) / float(image_size)
    scale_y = float(frame_height) / float(image_size)
    x1 = (boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2.0) * scale_x
    y1 = (boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2.0) * scale_y
    x2 = (boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2.0) * scale_x
    y2 = (boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2.0) * scale_y
    x1 = np.clip(x1, 0.0, float(frame_width))
    y1 = np.clip(y1, 0.0, float(frame_height))
    x2 = np.clip(x2, 0.0, float(frame_width))
    y2 = np.clip(y2, 0.0, float(frame_height))
    valid = (x2 > x1) & (y2 > y1)
    if not np.any(valid):
        return np.zeros((0, 5), dtype=np.float64)
    boxes = np.column_stack([x1[valid], y1[valid], x2[valid], y2[valid]])
    scores = scores[valid]
    labels = labels[valid]

    order = np.argsort(-scores)
    keep = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[current, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[current, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[current, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[current, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0.0, None) * np.clip(yy2 - yy1, 0.0, None)
        area_current = (boxes[current, 2] - boxes[current, 0]) * (
            boxes[current, 3] - boxes[current, 1]
        )
        area_rest = (boxes[rest, 2] - boxes[rest, 0]) * (
            boxes[rest, 3] - boxes[rest, 1]
        )
        union = area_current + area_rest - inter
        iou = np.zeros_like(inter)
        nonzero = union > 0.0
        iou[nonzero] = inter[nonzero] / union[nonzero]
        same_class = labels[rest] == labels[current]
        order = rest[(~same_class) | (iou <= float(iou_threshold))]

    kept_boxes = boxes[keep]
    kept_scores = scores[keep]
    return np.column_stack([kept_boxes, kept_scores]).astype(np.float64)


def open_video_writer(save_video, fps, width, height):
    if save_video is None:
        return None
    path = Path(save_video)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (int(width), int(height)),
    )
    if not writer.isOpened():
        writer.release()
        raise RuntimeError(f"Unable to open video writer: {path}")
    return writer


def _dashed_segment(frame, start, end, color, thickness=1, dash=6, gap=4):
    x1, y1 = start
    x2, y2 = end
    dx = x2 - x1
    dy = y2 - y1
    length = float(np.hypot(dx, dy))
    if length <= 0:
        return
    step = dash + gap
    position = 0.0
    while position < length:
        stop = min(position + dash, length)
        a = (
            int(round(x1 + dx * position / length)),
            int(round(y1 + dy * position / length)),
        )
        b = (
            int(round(x1 + dx * stop / length)),
            int(round(y1 + dy * stop / length)),
        )
        cv2.line(frame, a, b, color, thickness, cv2.LINE_AA)
        position += step


def _dashed_rect(frame, x1, y1, x2, y2, color, thickness=1):
    _dashed_segment(frame, (x1, y1), (x2, y1), color, thickness)
    _dashed_segment(frame, (x2, y1), (x2, y2), color, thickness)
    _dashed_segment(frame, (x2, y2), (x1, y2), color, thickness)
    _dashed_segment(frame, (x1, y2), (x1, y1), color, thickness)


def draw_tracked_frame(frame, snapshot):
    """Return an annotated copy with trails, boxes, IDs and normalized area HUD."""
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    tracks = snapshot.get("tracks", ())
    primary_id = snapshot.get("primary_track_id")

    for track in tracks:
        trajectory = track.get("trajectory", ())
        if len(trajectory) < 2:
            continue
        is_primary = primary_id is not None and track.get("id") == primary_id
        base = (80, 235, 80) if is_primary else (255, 190, 70)
        segments = len(trajectory) - 1
        for index in range(1, len(trajectory)):
            fade = 0.15 + 0.75 * (index / segments)
            color = tuple(int(channel * fade) for channel in base)
            point_a = trajectory[index - 1]
            point_b = trajectory[index]
            a = (
                int(np.clip(round(point_a[0]), 0, width - 1)),
                int(np.clip(round(point_a[1]), 0, height - 1)),
            )
            b = (
                int(np.clip(round(point_b[0]), 0, width - 1)),
                int(np.clip(round(point_b[1]), 0, height - 1)),
            )
            cv2.line(canvas, a, b, color, 1, cv2.LINE_AA)

    for track in tracks:
        x1, y1, x2, y2 = (int(round(value)) for value in track["box"])
        x1 = int(np.clip(x1, 0, width - 1))
        y1 = int(np.clip(y1, 0, height - 1))
        x2 = int(np.clip(x2, 0, width - 1))
        y2 = int(np.clip(y2, 0, height - 1))
        observed = bool(track.get("observed"))
        low_conf = bool(track.get("low_conf"))
        is_primary = primary_id is not None and track.get("id") == primary_id
        if not observed:
            color = (180, 180, 180)
            tag = "PRED"
            _dashed_rect(canvas, x1, y1, x2, y2, color, 1)
        elif low_conf:
            color = (0, 175, 255)
            tag = "LOW"
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            if is_primary:
                cv2.rectangle(
                    canvas, (x1 + 1, y1 + 1), (x2 - 1, y2 - 1), color, 1, cv2.LINE_AA
                )
        else:
            color = (80, 240, 80) if is_primary else (255, 190, 70)
            tag = ""
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        label = f"ID {int(track['id']):02d}" + (f" {tag}" if tag else "")
        font_scale = 0.42
        thickness = 1
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
        )
        label_x = int(np.clip(x1, 2, max(2, width - text_w - 6)))
        label_y = y1 - text_h - baseline - 4
        if label_y < 2:
            label_y = min(height - baseline - 2, y1 + text_h + baseline + 4)
        cv2.rectangle(
            canvas,
            (label_x - 2, label_y - text_h - 2),
            (label_x + text_w + 4, label_y + baseline + 2),
            (20, 20, 20),
            -1,
        )
        cv2.putText(
            canvas,
            label,
            (label_x + 1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    panel_w = int(min(HUD_WIDTH, max(120, width - 16)))
    panel_h = int(min(HUD_HEIGHT, max(30, height - 16)))
    roi_box = snapshot.get("roi_box") or (0.0, 0.0, float(width), float(height))
    panel_x = int(max(4, min(width - panel_w - 4, int(roi_box[0]) + 8)))
    panel_y = 8
    region = canvas[panel_y : panel_y + panel_h, panel_x : panel_x + panel_w]
    overlay = region.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w - 1, panel_h - 1), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.65, region, 0.35, 0.0, region)

    frame_index = int(snapshot.get("frame_index", 0))
    area_value = snapshot.get("primary_norm_area_pct")
    if primary_id is not None and area_value is not None:
        area_text = f"{float(area_value):.2f}%"
        id_text = f"ID {int(primary_id):02d}"
    else:
        area_text = "--.--%"
        id_text = "ID --"
    if primary_id is None:
        status = "NO TARGET"
    elif not snapshot.get("primary_track_measured"):
        status = "PRED"
    elif snapshot.get("primary_low_conf"):
        status = "LOW"
    else:
        status = "MEASURED"
    line1 = f"{id_text} | AREA {area_text}"
    line2 = f"FRAME {frame_index:04d} | {status}"
    font_scale = 0.48
    thickness = 1
    cv2.putText(
        canvas,
        line1,
        (panel_x + 10, panel_y + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (245, 245, 245),
        thickness,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        line2,
        (panel_x + 10, panel_y + 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (215, 215, 215),
        thickness,
        cv2.LINE_AA,
    )
    return canvas


def decoder_worker(video_path, raw_buffer, mode, stop_event, state, phi_mask="auto"):
    capture = cv2.VideoCapture(str(video_path))
    frame_index = 0
    first_capture_ns = None
    last_capture_ns = None
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Unable to open video: {video_path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 25.0
        period_ns = int(1_000_000_000 / fps)
        next_deadline_ns = time.perf_counter_ns()
        while not stop_event.is_set():
            wait_s = (next_deadline_ns - time.perf_counter_ns()) / 1e9
            if wait_s > 0 and stop_event.wait(wait_s):
                break
            ok, frame = capture.read()
            if not ok:
                break
            capture_ns = time.perf_counter_ns()
            if first_capture_ns is None:
                first_capture_ns = capture_ns
            last_capture_ns = capture_ns
            mask_phi(frame, phi_mask)
            raw_buffer.put((frame_index, capture_ns, frame))
            frame_index += 1
            next_deadline_ns += period_ns
            now_ns = time.perf_counter_ns()
            if next_deadline_ns < now_ns:
                next_deadline_ns = now_ns
    except BaseException as exc:
        state.setdefault("error", exc)
        stop_event.set()
    finally:
        capture.release()
        state["captured"] = frame_index
        state["first_capture_ns"] = first_capture_ns
        state["last_capture_ns"] = last_capture_ns
        if mode == "ring":
            raw_buffer.close()
        else:
            raw_buffer.put(EOF)


def infer_worker(
    raw_buffer,
    result_buffer,
    session,
    input_name,
    image_size,
    mode,
    stop_event,
    state,
    tracker,
    frame_width,
    frame_height,
    keep_frames,
):
    try:
        while True:
            if mode == "ring":
                item = raw_buffer.get_latest(timeout=0.1)
                if item is None:
                    if raw_buffer.closed or stop_event.is_set():
                        break
                    continue
            else:
                item = raw_buffer.get()
                if item is EOF:
                    break
            frame_index, capture_ns, frame = item
            infer_start_ns = time.perf_counter_ns()
            tensor = prepare_frame(frame, image_size)
            preprocess_done_ns = time.perf_counter_ns()
            outputs = session.run(None, {input_name: tensor})
            infer_done_ns = time.perf_counter_ns()
            decode_start_ns = time.perf_counter_ns()
            detections = decode_detections(
                outputs[0], image_size, frame_width, frame_height
            )
            decode_done_ns = time.perf_counter_ns()
            snapshot = tracker.update(
                detections, frame_index, frame_width, frame_height
            )
            track_done_ns = time.perf_counter_ns()
            row = {
                "frame_index": frame_index,
                "capture_ns": capture_ns,
                "infer_start_ns": infer_start_ns,
                "preprocess_done_ns": preprocess_done_ns,
                "infer_done_ns": infer_done_ns,
                "queue_wait_ms": (infer_start_ns - capture_ns) / 1_000_000,
                "preprocess_ms": (preprocess_done_ns - infer_start_ns) / 1_000_000,
                "infer_ms": (infer_done_ns - preprocess_done_ns) / 1_000_000,
                "e2e_freshness_ms": (infer_done_ns - capture_ns) / 1_000_000,
                "active_tracks": snapshot["active_tracks"],
                "confirmed_tracks": snapshot["confirmed_tracks"],
                "primary_track_id": snapshot["primary_track_id"],
                "norm_area_pct": snapshot["primary_norm_area_pct"],
                "track_duration_sec": snapshot["primary_track_duration_sec"],
                "id_switches": snapshot["id_switches"],
                "primary_track_measured": snapshot["primary_track_measured"],
                "decode_ms": (decode_done_ns - decode_start_ns) / 1_000_000,
                "track_ms": (track_done_ns - decode_done_ns) / 1_000_000,
                "snapshot": snapshot,
            }
            if keep_frames:
                row["frame"] = frame.copy()
            result_buffer.put(row)
    except BaseException as exc:
        state.setdefault("error", exc)
        stop_event.set()
    finally:
        result_buffer.put(EOF)


def result_worker(
    result_buffer,
    stop_event,
    state,
    save_video=None,
    fps=25.0,
    width=0,
    height=0,
):
    rows = []
    writer = None
    preview_frames = 0
    try:
        writer = open_video_writer(save_video, fps, width, height)
        while True:
            try:
                item = result_buffer.get(timeout=0.2)
            except queue.Empty:
                if stop_event.is_set():
                    break
                continue
            if item is EOF:
                break
            preview_frame = item.pop("frame", None)
            if writer is not None:
                if preview_frame is None:
                    raise RuntimeError("Preview frame missing for video export")
                writer.write(draw_tracked_frame(preview_frame, item["snapshot"]))
                preview_frames += 1
            rows.append(item)
    except BaseException as exc:
        state.setdefault("error", exc)
        stop_event.set()
    finally:
        if writer is not None:
            writer.release()
        state["rows"] = rows
        state["preview_frames_written"] = preview_frames


def format_metrics_row(row):
    return {
        "frame_index": row["frame_index"],
        "capture_ns": row["capture_ns"],
        "infer_start_ns": row["infer_start_ns"],
        "preprocess_done_ns": row["preprocess_done_ns"],
        "infer_done_ns": row["infer_done_ns"],
        "queue_wait_ms": f"{row['queue_wait_ms']:.3f}",
        "preprocess_ms": f"{row['preprocess_ms']:.3f}",
        "infer_ms": f"{row['infer_ms']:.3f}",
        "e2e_freshness_ms": f"{row['e2e_freshness_ms']:.3f}",
        "active_tracks": row["active_tracks"],
        "confirmed_tracks": row["confirmed_tracks"],
        "primary_track_id": ""
        if row["primary_track_id"] is None
        else row["primary_track_id"],
        "norm_area_pct": ""
        if row["norm_area_pct"] is None
        else f"{row['norm_area_pct']:.3f}",
        "track_duration_sec": ""
        if row["track_duration_sec"] is None
        else f"{row['track_duration_sec']:.3f}",
        "id_switches": row["id_switches"],
        "primary_track_measured": int(bool(row["primary_track_measured"])),
        "decode_ms": f"{row['decode_ms']:.3f}",
        "track_ms": f"{row['track_ms']:.3f}",
    }


def write_metrics(metrics_path, rows):
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with metrics_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow(format_metrics_row(row))


def run_pipeline(args):
    video_path = args.video
    model_path = args.model
    metrics_path = args.metrics
    save_video = args.save_video
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    cpu_count = os.cpu_count() or 4
    intra_threads = args.intra_threads or max(1, cpu_count - 2)

    session = create_session(model_path, intra_threads)
    input_meta = session.get_inputs()[0]
    input_name = input_meta.name
    input_shape = input_meta.shape
    image_size = input_shape[2] if isinstance(input_shape[2], int) else 416

    fps, width, height, reported_frames = probe_video(video_path)
    roi_box = detect_roi_box(video_path, width, height)
    tracker = PolypTrackerAnalyzer(roi_box=roi_box, fps=fps)

    dummy = np.zeros((1, 3, image_size, image_size), dtype=np.float32)
    for _ in range(args.warmup):
        session.run(None, {input_name: dummy})

    if args.mode == "ring":
        raw_buffer = OverwriteRingBuffer(capacity=args.capacity)
    else:
        raw_buffer = queue.Queue()
    result_buffer = queue.Queue()
    stop_event = threading.Event()
    state = {}

    print(
        f"mode={args.mode} video={video_path} fps={fps:.3f} "
        f"reported_frames={reported_frames} size={width}x{height} "
        f"roi_box={roi_box} "
        f"model={model_path} input={input_name} shape={input_shape} "
        f"cpu_count={cpu_count} intra_op_num_threads={intra_threads} "
        f"warmup={args.warmup} "
        f"capacity={args.capacity if args.mode == 'ring' else 'unbounded'} "
        f"save_video={save_video if save_video is not None else 'off'}"
    )

    threads = [
        threading.Thread(
            target=result_worker,
            args=(result_buffer, stop_event, state),
            kwargs={
                "save_video": save_video,
                "fps": fps,
                "width": width,
                "height": height,
            },
            name="result-consumer",
            daemon=True,
        ),
        threading.Thread(
            target=infer_worker,
            args=(
                raw_buffer,
                result_buffer,
                session,
                input_name,
                image_size,
                args.mode,
                stop_event,
                state,
                tracker,
                width,
                height,
                save_video is not None,
            ),
            name="infer-worker",
            daemon=True,
        ),
        threading.Thread(
            target=decoder_worker,
            args=(video_path, raw_buffer, args.mode, stop_event, state, getattr(args, "phi_mask", "auto")),
            name="decoder",
            daemon=True,
        ),
    ]
    started_ns = time.perf_counter_ns()
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=args.join_timeout)
        if thread.is_alive():
            stop_event.set()
            if args.mode == "ring":
                raw_buffer.close()
            else:
                raw_buffer.put(EOF)
            thread.join(timeout=5.0)
            raise RuntimeError(
                f"Thread did not finish within {args.join_timeout}s: {thread.name}"
            )
    finished_ns = time.perf_counter_ns()

    error = state.get("error")
    if error is not None:
        raise error

    rows = state.get("rows", [])
    captured = state.get("captured", 0)
    first_capture_ns = state.get("first_capture_ns")
    if not rows or first_capture_ns is None:
        raise RuntimeError("Pipeline finished without inference results")

    e2e = np.asarray([row["e2e_freshness_ms"] for row in rows], dtype=np.float64)
    infer = np.asarray([row["infer_ms"] for row in rows], dtype=np.float64)
    preprocess = np.asarray([row["preprocess_ms"] for row in rows], dtype=np.float64)
    decode = np.asarray([row["decode_ms"] for row in rows], dtype=np.float64)
    track = np.asarray([row["track_ms"] for row in rows], dtype=np.float64)
    overwritten = raw_buffer.overwritten_count if args.mode == "ring" else 0
    last_done_ns = max(row["infer_done_ns"] for row in rows)
    span_s = (last_done_ns - first_capture_ns) / 1e9
    effective_fps = len(rows) / span_s if span_s > 0 else float("inf")

    write_metrics(metrics_path, rows)

    confirmed_total = max(row["confirmed_tracks"] for row in rows)
    id_switches_total = rows[-1]["id_switches"]
    measured_area_rows = [
        row
        for row in rows
        if row["primary_track_id"] is not None
        and row["primary_track_measured"]
        and row["norm_area_pct"] is not None
    ]
    present_area_rows = [
        row
        for row in rows
        if row["primary_track_id"] is not None and row["norm_area_pct"] is not None
    ]
    low_conf_frames = sum(
        1
        for row in rows
        if row["snapshot"].get("primary_track_id") is not None
        and row["snapshot"].get("primary_low_conf")
    )
    predicted_frames = sum(
        1
        for row in rows
        if row["snapshot"].get("primary_track_id") is not None
        and not row["snapshot"].get("primary_track_measured")
    )

    print(
        "| Mode | Captured | Inferred | Overwritten | Avg E2E ms | "
        "P99 E2E ms | Max E2E ms | Effective FPS |"
    )
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(
        f"| {args.mode} | {captured} | {len(rows)} | {overwritten} | "
        f"{float(e2e.mean()):.3f} | {float(np.percentile(e2e, 99)):.3f} | "
        f"{float(e2e.max()):.3f} | {effective_fps:.3f} |"
    )
    print(f"Avg infer ms: {float(infer.mean()):.3f}")
    print(f"Avg preprocess ms: {float(preprocess.mean()):.3f}")
    print(f"Avg decode ms: {float(decode.mean()):.3f}")
    print(f"Avg track ms: {float(track.mean()):.3f}")
    dropped_rate = overwritten / captured if captured else 0.0
    print(f"Stale frames dropped rate: {dropped_rate:.4f}")
    print(
        "Effective FPS denominator: last infer_done_ns - first capture_ns = "
        f"{span_s:.3f} s"
    )
    print(f"Pipeline wall time: {(finished_ns - started_ns) / 1e9:.3f} s")
    print(
        f"Tracking: confirmed_tracks={confirmed_total} "
        f"id_switches={id_switches_total} "
        f"low_conf_frames={low_conf_frames} predicted_frames={predicted_frames}"
    )
    if measured_area_rows:
        min_row = min(measured_area_rows, key=lambda row: row["norm_area_pct"])
        max_row = max(measured_area_rows, key=lambda row: row["norm_area_pct"])
        print(
            "Primary norm area pct (measured): "
            f"min={min_row['norm_area_pct']:.3f}% at frame {min_row['frame_index']} "
            f"max={max_row['norm_area_pct']:.3f}% at frame {max_row['frame_index']}"
        )
    if present_area_rows:
        min_row = min(present_area_rows, key=lambda row: row["norm_area_pct"])
        max_row = max(present_area_rows, key=lambda row: row["norm_area_pct"])
        print(
            "Primary norm area pct (all present, incl. held): "
            f"min={min_row['norm_area_pct']:.3f}% at frame {min_row['frame_index']} "
            f"max={max_row['norm_area_pct']:.3f}% at frame {max_row['frame_index']}"
        )
    if save_video is not None:
        print(
            f"Preview video: {save_video} "
            f"frames={state.get('preview_frames_written', 0)}"
        )
    print(f"metrics csv: {metrics_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Run the 3-stage overwrite ring buffer inference pipeline."
    )
    parser.add_argument("--phi-mask", choices=("auto", "corners", "off"), default="auto")
    parser.add_argument("--mode", choices=("ring", "queue"), default="ring")
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--metrics", type=Path, default=None)
    parser.add_argument("--capacity", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--intra-threads", type=int, default=None)
    parser.add_argument("--join-timeout", type=float, default=120.0)
    parser.add_argument(
        "--save-video",
        type=Path,
        default=None,
        help="Optional preview output path; off by default to keep latency timing clean.",
    )
    args = parser.parse_args()
    if args.metrics is None:
        args.metrics = PROJECT_ROOT / f"experiments/pipeline_{args.mode}_metrics.csv"
    run_pipeline(args)


if __name__ == "__main__":
    main()
