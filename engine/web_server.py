"""FastAPI side-by-side comparison console for baseline FIFO and optimized ring buffer."""

import asyncio
import base64
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import cv2
import onnxruntime as ort
import uvicorn

cv2.setNumThreads(1)
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.pipeline import (
    DEFAULT_MODEL,
    decode_detections,
    detect_roi_box,
    prepare_frame,
    probe_video,
)
from engine.ring_buffer import OverwriteRingBuffer
from engine.tracker_analyzer import PolypTrackerAnalyzer

WEB_DIR = PROJECT_ROOT / "web"
DEFAULT_VIDEO_DIR = PROJECT_ROOT / "data/test_videos"
HOST = "0.0.0.0"
PORT = 2001
TARGET_FPS = 25.0
RING_CAPACITY = 4
JPEG_QUALITY = 72
JOIN_TIMEOUT_SEC = 8.0


def _create_inference_session(model_path, intra_threads, allow_spinning=True):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.intra_op_num_threads = max(1, int(intra_threads))
    options.inter_op_num_threads = 1
    if not allow_spinning:
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def _natural_key(name):
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", name)
    ]


def list_test_videos(video_dir):
    directory = Path(video_dir)
    if not directory.is_dir():
        return []
    names = [
        path.name
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() == ".mp4"
    ]
    return sorted(names, key=_natural_key)


def _jpeg_base64(frame):
    ok, encoded = cv2.imencode(
        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def _clamp_int(value):
    return int(max(0, value))


def _dashed_line(canvas, start, end, color, thickness=1, dash=7, gap=5):
    x1, y1 = start
    x2, y2 = end
    dx = float(x2 - x1)
    dy = float(y2 - y1)
    length = (dx * dx + dy * dy) ** 0.5
    if length <= 0.0:
        return
    pos = 0.0
    step = float(dash + gap)
    while pos < length:
        stop = min(pos + dash, length)
        a = (int(round(x1 + dx * pos / length)), int(round(y1 + dy * pos / length)))
        b = (int(round(x1 + dx * stop / length)), int(round(y1 + dy * stop / length)))
        cv2.line(canvas, a, b, color, thickness, cv2.LINE_AA)
        pos += step


def _dashed_rect(canvas, box, color, thickness=1):
    x1, y1, x2, y2 = box
    _dashed_line(canvas, (x1, y1), (x2, y1), color, thickness)
    _dashed_line(canvas, (x2, y1), (x2, y2), color, thickness)
    _dashed_line(canvas, (x2, y2), (x1, y2), color, thickness)
    _dashed_line(canvas, (x1, y2), (x1, y1), color, thickness)


def _draw_label(canvas, text, x, y, color, width, height):
    font_scale = 0.44
    thickness = 1
    (text_w, text_h), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
    )
    label_x = int(min(max(2, x), max(2, width - text_w - 8)))
    label_y = y - text_h - baseline - 5
    if label_y < text_h + 6:
        label_y = min(height - baseline - 2, y + text_h + baseline + 7)
    top = max(0, label_y - text_h - 4)
    bottom = min(height - 1, label_y + baseline + 4)
    left = max(0, label_x - 4)
    right = min(width - 1, label_x + text_w + 6)
    cv2.rectangle(canvas, (left, top), (right, bottom), (18, 22, 26), -1)
    cv2.rectangle(canvas, (left, top), (right, bottom), color, 1)
    cv2.putText(
        canvas,
        text,
        (label_x, label_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_baseline_frame(frame, detections):
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    color = (70, 70, 230)
    for detection in detections:
        x1 = int(max(0, min(width - 1, round(float(detection[0])))))
        y1 = int(max(0, min(height - 1, round(float(detection[1])))))
        x2 = int(max(0, min(width - 1, round(float(detection[2])))))
        y2 = int(max(0, min(height - 1, round(float(detection[3])))))
        if x2 <= x1 or y2 <= y1:
            continue
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        _draw_label(
            canvas,
            f"DET {float(detection[4]):.2f}",
            x1,
            y1,
            color,
            width,
            height,
        )
    return canvas


def draw_optimized_frame(frame, snapshot):
    canvas = frame.copy()
    height, width = canvas.shape[:2]
    primary_id = snapshot.get("primary_track_id")
    tracks = snapshot.get("tracks", ())

    for track in tracks:
        points = track.get("trajectory", ())
        if len(points) < 2:
            continue
        is_primary = primary_id is not None and track.get("id") == primary_id
        base = (110, 235, 80) if is_primary else (120, 200, 90)
        segment_count = len(points) - 1
        for index in range(1, len(points)):
            fade = 0.12 + 0.8 * (index / segment_count)
            color = tuple(int(channel * fade) for channel in base)
            a = (
                int(max(0, min(width - 1, round(float(points[index - 1][0]))))),
                int(max(0, min(height - 1, round(float(points[index - 1][1]))))),
            )
            b = (
                int(max(0, min(width - 1, round(float(points[index][0]))))),
                int(max(0, min(height - 1, round(float(points[index][1]))))),
            )
            cv2.line(canvas, a, b, color, 1, cv2.LINE_AA)

    for track in tracks:
        box = track.get("box")
        if not box:
            continue
        x1 = int(max(0, min(width - 1, round(float(box[0])))))
        y1 = int(max(0, min(height - 1, round(float(box[1])))))
        x2 = int(max(0, min(width - 1, round(float(box[2])))))
        y2 = int(max(0, min(height - 1, round(float(box[3])))))
        if x2 <= x1 or y2 <= y1:
            continue
        is_primary = primary_id is not None and track.get("id") == primary_id
        observed = bool(track.get("observed"))
        low_conf = bool(track.get("low_conf"))
        if not observed:
            color = (150, 160, 170)
            tag = " PRED"
            _dashed_rect(canvas, (x1, y1, x2, y2), color, 1)
        elif low_conf:
            color = (40, 185, 240)
            tag = " LOW"
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        else:
            color = (110, 235, 80) if is_primary else (120, 200, 90)
            tag = ""
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        _draw_label(
            canvas,
            f"ID {int(track['id']):02d}{tag}",
            x1,
            y1,
            color,
            width,
            height,
        )
    return canvas


class _RunContext:
    def __init__(self, fps, capacity):
        self.condition = threading.Condition()
        self.stop_requested = False
        self.paused = False
        self.capture_done = False
        self.left_done = False
        self.right_done = False
        self.state = "idle"
        self.error = None
        self.collector_steps = 0
        self.left_permits = 0
        self.right_permits = 0
        self.left_queue = queue.Queue()
        self.ring = OverwriteRingBuffer(capacity)
        self.latest = {"left": None, "right": None}
        self.version = 0
        self.captured = 0
        self.video_name = None
        self.video_path = None
        self.total_frames = 0
        self.width = 0
        self.height = 0
        self.source_fps = float(fps)


class CompareEngine:
    def __init__(
        self,
        video_dir=DEFAULT_VIDEO_DIR,
        model_path=DEFAULT_MODEL,
        fps=TARGET_FPS,
        capacity=RING_CAPACITY,
        left_threads=None,
        right_threads=None,
    ):
        self.video_dir = Path(video_dir)
        self.model_path = Path(model_path)
        self.fps = float(fps)
        self.capacity = int(capacity)
        cpu = os.cpu_count() or 4
        budget = max(2, min(5, cpu - 3))
        if right_threads is None:
            right_threads = max(1, budget - 1)
        if left_threads is None:
            left_threads = max(1, budget - int(right_threads))
        self.left_threads = int(max(1, left_threads))
        self.right_threads = int(max(1, right_threads))
        self._lock = threading.RLock()
        self._threads = []
        self._ctx = _RunContext(self.fps, self.capacity)

    def _new_context(self, video_name=None, video_path=None, state="idle"):
        ctx = _RunContext(self.fps, self.capacity)
        ctx.video_name = video_name
        ctx.video_path = video_path
        ctx.state = state
        return ctx

    def list_videos(self):
        return list_test_videos(self.video_dir)

    def start(self, video_name):
        video_name = str(video_name or "").strip()
        videos = self.list_videos()
        if video_name not in videos:
            raise ValueError(f"video not available: {video_name}")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"model not found: {self.model_path}")
        self.stop()
        ctx = self._new_context(
            video_name=video_name,
            video_path=self.video_dir / video_name,
            state="starting",
        )
        with self._lock:
            self._ctx = ctx
            self._threads = []
            worker = threading.Thread(
                target=self._bootstrap,
                args=(ctx,),
                name="compare-bootstrap",
                daemon=True,
            )
            self._threads.append(worker)
        worker.start()
        return ctx.state

    def pause(self):
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            if ctx.state != "running":
                raise RuntimeError(f"cannot pause in state {ctx.state}")
            ctx.paused = True
            ctx.state = "paused"
            ctx.condition.notify_all()
            return ctx.state

    def resume(self):
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            if ctx.state != "paused":
                raise RuntimeError(f"cannot resume in state {ctx.state}")
            ctx.paused = False
            ctx.state = "running"
            ctx.condition.notify_all()
            return ctx.state

    def step(self):
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            if ctx.state != "paused":
                raise RuntimeError("pause before stepping")
            if ctx.capture_done:
                if not ctx.left_done:
                    ctx.left_permits += 1
                if not ctx.right_done:
                    ctx.right_permits += 1
            else:
                ctx.collector_steps += 1
            ctx.condition.notify_all()
            return ctx.state

    def reset(self):
        self.stop()
        with self._lock:
            self._ctx = self._new_context(state="idle")
        return "idle"

    def stop(self):
        with self._lock:
            ctx = self._ctx
            current = threading.current_thread()
        if ctx is not None:
            with ctx.condition:
                ctx.stop_requested = True
                ctx.condition.notify_all()
            try:
                ctx.ring.close()
            except Exception:
                pass
            try:
                ctx.left_queue.put_nowait(None)
            except Exception:
                pass
        deadline = time.monotonic() + JOIN_TIMEOUT_SEC
        while time.monotonic() < deadline:
            with self._lock:
                threads = [
                    thread
                    for thread in self._threads
                    if thread.is_alive() and thread is not current
                ]
            if not threads:
                break
            for thread in threads:
                thread.join(timeout=0.2)
        with self._lock:
            self._threads = [
                thread
                for thread in self._threads
                if thread.is_alive() and thread is not current
            ]

    def get_snapshot(self):
        with self._lock:
            ctx = self._ctx
        with ctx.condition:
            left = dict(ctx.latest["left"]) if ctx.latest["left"] is not None else None
            right = (
                dict(ctx.latest["right"]) if ctx.latest["right"] is not None else None
            )
            if left is not None:
                left["backlog_frames"] = int(ctx.left_queue.qsize())
            if right is not None:
                right["dropped_frames"] = int(ctx.ring.overwritten_count)
            return {
                "state": ctx.state,
                "error": ctx.error,
                "video": ctx.video_name,
                "total_frames": int(ctx.total_frames),
                "captured_frames": int(ctx.captured),
                "width": int(ctx.width),
                "height": int(ctx.height),
                "target_fps": self.fps,
                "version": int(ctx.version),
                "left": left,
                "right": right,
            }

    def _bootstrap(self, ctx):
        left_session = None
        right_session = None
        try:
            if not self.model_path.is_file():
                raise FileNotFoundError(f"model not found: {self.model_path}")
            fps, width, height, total_frames = probe_video(ctx.video_path)
            roi_box = detect_roi_box(ctx.video_path, width, height)
            left_session = _create_inference_session(self.model_path, self.left_threads)
            right_session = _create_inference_session(
                self.model_path, self.right_threads, allow_spinning=False
            )
            left_input = left_session.get_inputs()[0].name
            right_input_meta = right_session.get_inputs()[0]
            right_input = right_input_meta.name
            shape = right_input_meta.shape
            image_size = int(shape[2]) if len(shape) > 2 else 416
            dummy = np.zeros((1, 3, image_size, image_size), dtype=np.float32)
            for _ in range(2):
                left_session.run(None, {left_input: dummy})
                right_session.run(None, {right_input: dummy})
            with ctx.condition:
                if ctx.stop_requested:
                    return
                ctx.width = int(width)
                ctx.height = int(height)
                ctx.total_frames = int(total_frames)
                ctx.source_fps = float(fps)
                ctx.state = "running"
                ctx.condition.notify_all()
            left_worker = threading.Thread(
                target=self._left_worker,
                args=(ctx, left_session, left_input, image_size),
                name="compare-left",
                daemon=True,
            )
            right_worker = threading.Thread(
                target=self._right_worker,
                args=(ctx, right_session, right_input, image_size, roi_box),
                name="compare-right",
                daemon=True,
            )
            with self._lock:
                self._threads.extend([left_worker, right_worker])
            if ctx.stop_requested:
                return
            left_worker.start()
            right_worker.start()
            self._capture_loop(ctx, ctx.video_path)
        except BaseException as exc:
            self._fail_context(ctx, exc)
        finally:
            if ctx.stop_requested:
                pass

    def _fail_context(self, ctx, exc):
        with ctx.condition:
            if ctx.state == "error":
                return
            ctx.error = f"{type(exc).__name__}: {exc}"
            ctx.state = "error"
            ctx.stop_requested = True
            try:
                ctx.ring.close()
            except Exception:
                pass
            try:
                ctx.left_queue.put_nowait(None)
            except Exception:
                pass
            ctx.condition.notify_all()

    def _maybe_finish_locked(self, ctx):
        if ctx.state in ("error", "idle", "starting"):
            return
        if ctx.capture_done and ctx.left_done and ctx.right_done:
            ctx.state = "finished"

    def _publish(self, ctx, side, payload):
        with ctx.condition:
            if ctx.stop_requested:
                return
            ctx.latest[side] = payload
            ctx.version += 1
            ctx.condition.notify_all()

    def _capture_loop(self, ctx, video_path):
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Unable to open video: {video_path}")
        interval = 1.0 / self.fps
        next_deadline = time.perf_counter()
        frame_index = 0
        try:
            while True:
                stepped = False
                with ctx.condition:
                    while not ctx.stop_requested:
                        if not ctx.paused:
                            break
                        if ctx.collector_steps > 0:
                            ctx.collector_steps -= 1
                            stepped = True
                            break
                        ctx.condition.wait(timeout=0.05)
                    if ctx.stop_requested:
                        break
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                capture_ns = time.perf_counter_ns()
                item = {
                    "frame_index": frame_index,
                    "capture_ns": capture_ns,
                    "frame": frame,
                }
                with ctx.condition:
                    if ctx.stop_requested:
                        break
                    ctx.left_queue.put(item)
                    ctx.ring.put(item)
                    ctx.captured = frame_index + 1
                    if stepped:
                        ctx.left_permits += 1
                        ctx.right_permits += 1
                        ctx.condition.notify_all()
                frame_index += 1
                if not stepped:
                    next_deadline += interval
                    now = time.perf_counter()
                    delay = next_deadline - now
                    if delay > 0:
                        with ctx.condition:
                            if not ctx.stop_requested:
                                ctx.condition.wait(timeout=delay)
                    elif delay < -0.5:
                        next_deadline = time.perf_counter()
        finally:
            capture.release()
            with ctx.condition:
                ctx.capture_done = True
                try:
                    ctx.left_queue.put_nowait(None)
                except Exception:
                    pass
                self._maybe_finish_locked(ctx)
                ctx.condition.notify_all()

    def _left_worker(self, ctx, session, input_name, image_size):
        try:
            while True:
                permitted = False
                with ctx.condition:
                    while not ctx.stop_requested:
                        if not ctx.paused:
                            break
                        if ctx.left_permits > 0 and not ctx.left_queue.empty():
                            ctx.left_permits -= 1
                            permitted = True
                            break
                        ctx.condition.wait(timeout=0.05)
                    if ctx.stop_requested:
                        break
                try:
                    item = ctx.left_queue.get(timeout=0.2)
                except queue.Empty:
                    if permitted:
                        with ctx.condition:
                            ctx.left_permits += 1
                    continue
                if item is None:
                    break
                if ctx.stop_requested:
                    break
                frame = item["frame"]
                capture_ns = item["capture_ns"]
                frame_index = int(item["frame_index"])
                infer_start_ns = time.perf_counter_ns()
                tensor = prepare_frame(frame, image_size)
                outputs = session.run(None, {input_name: tensor})
                infer_done_ns = time.perf_counter_ns()
                detections = decode_detections(
                    outputs[0], image_size, ctx.width, ctx.height
                )
                canvas = draw_baseline_frame(frame, detections)
                payload = {
                    "frame_index": frame_index,
                    "e2e_latency_ms": round(
                        (infer_done_ns - capture_ns) / 1_000_000.0, 3
                    ),
                    "infer_ms": round(
                        (infer_done_ns - infer_start_ns) / 1_000_000.0, 3
                    ),
                    "backlog_frames": int(ctx.left_queue.qsize()),
                    "detections": int(len(detections)),
                    "jpeg_base64": _jpeg_base64(canvas),
                }
                self._publish(ctx, "left", payload)
        except BaseException as exc:
            self._fail_context(ctx, exc)
        finally:
            with ctx.condition:
                ctx.left_done = True
                self._maybe_finish_locked(ctx)
                ctx.condition.notify_all()

    def _right_worker(self, ctx, session, input_name, image_size, roi_box):
        tracker = PolypTrackerAnalyzer(roi_box=roi_box, fps=self.fps)
        try:
            while True:
                permitted = False
                with ctx.condition:
                    while not ctx.stop_requested:
                        if not ctx.paused:
                            break
                        if ctx.right_permits > 0 and ctx.ring.count > 0:
                            ctx.right_permits -= 1
                            permitted = True
                            break
                        ctx.condition.wait(timeout=0.05)
                    if ctx.stop_requested:
                        break
                    capture_done = ctx.capture_done
                item = ctx.ring.get_latest(timeout=0.05)
                if item is None:
                    if permitted:
                        with ctx.condition:
                            ctx.right_permits += 1
                    if capture_done and ctx.ring.count == 0:
                        break
                    continue
                if ctx.stop_requested:
                    break
                frame = item["frame"]
                capture_ns = item["capture_ns"]
                frame_index = int(item["frame_index"])
                infer_start_ns = time.perf_counter_ns()
                tensor = prepare_frame(frame, image_size)
                outputs = session.run(None, {input_name: tensor})
                infer_done_ns = time.perf_counter_ns()
                detections = decode_detections(
                    outputs[0], image_size, ctx.width, ctx.height
                )
                snapshot = tracker.update(
                    detections, frame_index, ctx.width, ctx.height
                )
                canvas = draw_optimized_frame(frame, snapshot)
                area = snapshot.get("primary_norm_area_pct")
                dwell = snapshot.get("primary_track_duration_sec")
                payload = {
                    "frame_index": frame_index,
                    "e2e_latency_ms": round(
                        (infer_done_ns - capture_ns) / 1_000_000.0, 3
                    ),
                    "infer_ms": round(
                        (infer_done_ns - infer_start_ns) / 1_000_000.0, 3
                    ),
                    "dropped_frames": int(ctx.ring.overwritten_count),
                    "primary_track_id": snapshot.get("primary_track_id"),
                    "norm_area_pct": float(area) if area is not None else None,
                    "dwell_sec": float(dwell) if dwell is not None else None,
                    "primary_track_measured": bool(
                        snapshot.get("primary_track_measured")
                    ),
                    "primary_low_conf": bool(snapshot.get("primary_low_conf")),
                    "active_tracks": int(snapshot.get("active_tracks", 0)),
                    "confirmed_tracks": int(snapshot.get("confirmed_tracks", 0)),
                    "id_switches": int(snapshot.get("id_switches", 0)),
                    "jpeg_base64": _jpeg_base64(canvas),
                }
                self._publish(ctx, "right", payload)
        except BaseException as exc:
            self._fail_context(ctx, exc)
        finally:
            with ctx.condition:
                ctx.right_done = True
                self._maybe_finish_locked(ctx)
                ctx.condition.notify_all()


async def _handle_command(websocket, engine, message):
    if not isinstance(message, dict):
        await websocket.send_json({"type": "error", "message": "invalid message"})
        return
    message_type = message.get("type")
    try:
        if message_type == "start":
            video = str(message.get("video", ""))
            engine.start(video)
            await websocket.send_json(
                {
                    "type": "ack",
                    "action": "start",
                    "state": "starting",
                    "video": video,
                }
            )
        elif message_type == "pause":
            state = engine.pause()
            await websocket.send_json(
                {"type": "ack", "action": "pause", "state": state}
            )
        elif message_type == "resume":
            state = engine.resume()
            await websocket.send_json(
                {"type": "ack", "action": "resume", "state": state}
            )
        elif message_type == "step":
            state = engine.step()
            await websocket.send_json({"type": "ack", "action": "step", "state": state})
        elif message_type == "reset":
            state = engine.reset()
            await websocket.send_json(
                {"type": "ack", "action": "reset", "state": state}
            )
        else:
            await websocket.send_json(
                {
                    "type": "error",
                    "message": f"unknown message type: {message_type}",
                }
            )
    except Exception as exc:
        await websocket.send_json(
            {
                "type": "error",
                "action": message_type,
                "message": str(exc),
            }
        )


def create_app(
    video_dir=None,
    model_path=None,
    engine_factory=None,
    web_dir=None,
):
    resolved_video_dir = Path(video_dir) if video_dir is not None else DEFAULT_VIDEO_DIR
    resolved_model_path = Path(model_path) if model_path is not None else DEFAULT_MODEL
    resolved_web_dir = Path(web_dir) if web_dir is not None else WEB_DIR

    if engine_factory is None:

        def build_engine():
            return CompareEngine(
                video_dir=resolved_video_dir,
                model_path=resolved_model_path,
            )

        engine_factory = build_engine

    app = FastAPI(title="Endoscope Real-Time Lesion Tracking Console")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.video_dir = resolved_video_dir
    app.state.model_path = resolved_model_path

    @app.get("/api/videos")
    def api_videos():
        return {"videos": list_test_videos(resolved_video_dir)}

    @app.websocket("/ws/compare")
    async def ws_compare(websocket: WebSocket):
        await websocket.accept()
        engine = engine_factory()
        receiver = asyncio.create_task(websocket.receive_json())
        last_version = -1
        last_state = None
        last_error = None
        try:
            await websocket.send_json(
                {
                    "type": "hello",
                    "state": "idle",
                    "fps": TARGET_FPS,
                    "ws_port": PORT,
                }
            )
            while True:
                done, _ = await asyncio.wait({receiver}, timeout=0.02)
                if receiver in done:
                    try:
                        message = receiver.result()
                    except WebSocketDisconnect:
                        break
                    if isinstance(message, dict) and message.get("type") in (
                        "start",
                        "reset",
                    ):
                        last_version = -1
                        last_state = None
                    await _handle_command(websocket, engine, message)
                    receiver = asyncio.create_task(websocket.receive_json())
                snapshot = engine.get_snapshot()
                state = snapshot.get("state", "idle")
                error = snapshot.get("error")
                if state != last_state or error != last_error:
                    await websocket.send_json(
                        {
                            "type": "status",
                            "state": state,
                            "error": error,
                            "video": snapshot.get("video"),
                            "total_frames": snapshot.get("total_frames", 0),
                            "captured_frames": snapshot.get("captured_frames", 0),
                            "width": snapshot.get("width", 0),
                            "height": snapshot.get("height", 0),
                            "target_fps": snapshot.get("target_fps", TARGET_FPS),
                        }
                    )
                    last_state = state
                    last_error = error
                left = snapshot.get("left")
                right = snapshot.get("right")
                if (
                    snapshot.get("version", -1) != last_version
                    and left is not None
                    and right is not None
                ):
                    await websocket.send_json(
                        {
                            "type": "frame",
                            "state": state,
                            "video": snapshot.get("video"),
                            "total_frames": snapshot.get("total_frames", 0),
                            "captured_frames": snapshot.get("captured_frames", 0),
                            "left": left,
                            "right": right,
                        }
                    )
                    last_version = snapshot.get("version", -1)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            try:
                await websocket.send_json(
                    {"type": "error", "message": f"{type(exc).__name__}: {exc}"}
                )
            except Exception:
                pass
        finally:
            receiver.cancel()
            try:
                await receiver
            except BaseException:
                pass
            engine.stop()

    if resolved_web_dir.is_dir():
        app.mount(
            "/",
            StaticFiles(directory=str(resolved_web_dir), html=True),
            name="web",
        )
    return app


app = create_app()


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
