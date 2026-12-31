import re
import tempfile
import unittest
from pathlib import Path
from threading import Event
from unittest.mock import Mock

from fastapi.testclient import TestClient

from engine.web_server import CompareEngine, create_app, list_test_videos


class FakeEngine:
    """Protocol-only stand-in so interface tests never load an ONNX model."""

    def __init__(self):
        self.state = "idle"
        self.video = None
        self.version = 0
        self.left = None
        self.right = None
        self.steps = 0
        self.stopped = 0
        self.requested_engine = None
        self.optical_modality = "auto"

    def _bump(self):
        self.version += 1

    def start(self, video, right_engine="cpp", model_precision=None,
              optical_modality="auto"):
        if video != "102.mp4":
            raise ValueError(f"video not available: {video}")
        self.video = video
        self.requested_engine = right_engine
        self.optical_modality = optical_modality
        self.state = "running"
        self.left = {
            "frame_index": 0,
            "e2e_latency_ms": 128.4,
            "infer_ms": 61.2,
            "backlog_frames": 0,
            "detections": 1,
            "jpeg_base64": "",
        }
        self.right = {
            "frame_index": 0,
            "e2e_latency_ms": 92.1,
            "infer_ms": 45.3,
            "decode_ms": 1.0,
            "quality_ms": 0.8,
            "preprocess_ms": 2.5,
            "tracker_ms": 0.4,
            "tracks": [],
            "dropped_frames": 0,
            "primary_track_id": None,
            "norm_area_pct": None,
            "dwell_sec": None,
            "primary_track_measured": False,
            "primary_low_conf": False,
            "active_tracks": 0,
            "confirmed_tracks": 0,
            "id_switches": 0,
            "optical_modality": 1 if optical_modality == "nbi" else 0,
            "nice_type": 2,
            "nice_confidence": 0.81,
            "jpeg_encode_ms": 1.25,
            "jpeg_base64": "",
        }
        self._bump()
        return "starting"

    def configure_modality(self, optical_modality):
        if optical_modality not in {"auto", "wli", "nbi"}:
            raise ValueError("invalid optical modality")
        self.optical_modality = optical_modality
        if self.right is not None:
            self.right["optical_modality"] = 1 if optical_modality == "nbi" else 0
        self._bump()
        return optical_modality

    def export_perfetto_trace(self):
        return '{"traceEvents":[{"name":"fake","ph":"X"}],"displayTimeUnit":"ms"}'

    def pause(self):
        if self.state != "running":
            raise RuntimeError("not running")
        self.state = "paused"
        self._bump()
        return self.state

    def resume(self):
        if self.state != "paused":
            raise RuntimeError("not paused")
        self.state = "running"
        self._bump()
        return self.state

    def step(self):
        if self.state != "paused":
            raise RuntimeError("not paused")
        if self.left is None or self.right is None:
            raise RuntimeError("no frame available")
        self.steps += 1
        self.left["frame_index"] += 1
        self.right["frame_index"] += 1
        self._bump()
        return self.state

    def reset(self):
        self.state = "idle"
        self.video = None
        self.optical_modality = "auto"
        self.left = None
        self.right = None
        self._bump()
        return self.state

    def stop(self):
        self.stopped += 1

    def get_snapshot(self):
        return {
            "state": self.state,
            "requested_engine": self.requested_engine,
            "optical_modality_mode": self.optical_modality,
            "active_engine": self.requested_engine if self.video else None,
            "error": None,
            "video": self.video,
            "total_frames": 242 if self.video else 0,
            "captured_frames": 1 if self.video else 0,
            "width": 560 if self.video else 0,
            "height": 480 if self.video else 0,
            "target_fps": 25.0,
            "version": self.version,
            "left": dict(self.left) if self.left is not None else None,
            "right": dict(self.right) if self.right is not None else None,
        }


def _receive_until(websocket, predicate, limit=60):
    for _ in range(limit):
        message = websocket.receive_json()
        if predicate(message):
            return message
    raise AssertionError("expected websocket message was not received")


class VideoListTests(unittest.TestCase):
    def test_lists_only_mp4_files_in_natural_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for name in ("103.mp4", "101.MP4", "102.mp4"):
                (folder / name).write_bytes(b"stub")
            (folder / "notes.txt").write_text("ignored", encoding="utf-8")
            (folder / "nested").mkdir()
            (folder / "nested" / "999.mp4").write_bytes(b"stub")

            app = create_app(video_dir=folder, engine_factory=FakeEngine)
            with TestClient(app) as client:
                response = client.get("/api/videos")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                response.json(), {"videos": ["101.MP4", "102.mp4", "103.mp4"]}
            )

    def test_missing_or_empty_directory_returns_empty_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "missing"
            app = create_app(video_dir=folder, engine_factory=FakeEngine)
            with TestClient(app) as client:
                response = client.get("/api/videos")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), {"videos": []})
            self.assertEqual(list_test_videos(folder), [])

    def test_contour_controls_and_export(self):
        with TestClient(create_app(engine_factory=FakeEngine)) as client:
            page = client.get("/").text
            js = client.get("/app.js").text
        self.assertIn('id="contourToggle" type="checkbox" checked', page)
        self.assertIn("Polyp Contour", page)
        for label in ("Mask Area / Circularity", "Load Governor", "Stage 2 runs", "BBox overestimate"):
            self.assertIn(label, page)
            self.assertIn(label, js[js.index("function exportSummary"):])
        self.assertIn("overlay.mask_track_id === overlay.primary_track_id", js)
        self.assertIn('"FULL", "BALANCED", "DEGRADED"', js)

    def test_trace_and_modality_controls_are_wired(self):
        with TestClient(create_app(engine_factory=FakeEngine)) as client:
            page = client.get("/").text
            js = client.get("/app.js").text
        self.assertIn('id="traceExportBtn"', page)
        self.assertIn('id="modalitySelect"', page)
        self.assertIn("/api/trace/perfetto", js)
        self.assertIn('endoscope_perfetto_trace.json', js)
        self.assertIn('type: "modality"', js)
        for field in ("optical_modality", "nice_type", "nice_confidence", "jpeg_encode_ms"):
            self.assertIn(field, js)
        self.assertIn("Optical routing and JPEG", js)

    def test_radar_and_summary_bindings(self):
        with TestClient(create_app(engine_factory=FakeEngine)) as client:
            page = client.get("/").text
            js = client.get("/app.js").text
        for name in ("mucosalRadar", "coverageSuperior", "coverageInferior", "coverageLeft",
                     "coverageRight", "blindSpotStatus", "blindSpotReadout", "radarHudVal"):
            self.assertIn(f'id="{name}"', page)
            self.assertIn(f'getElementById("{name}")', js)
        self.assertIn("updateScanEventsForRadar(right, latest.right)", js)
        summary = js[js.index("function exportSummary"):]
        for text in ("Mucosal Coverage Radar", "item.coverage", "item.blindSpotMask"):
            self.assertIn(text, summary)

    def test_static_shell_is_served_from_root(self):
        app = create_app(engine_factory=FakeEngine)
        with TestClient(app) as client:
            response = client.get("/")
            script = client.get("/app.js")
            styles = client.get("/style.css")

        self.assertEqual(response.status_code, 200)
        self.assertIn("Endoscope Real-Time Lesion Tracking Console", response.text)
        self.assertEqual(script.status_code, 200)
        self.assertEqual(styles.status_code, 200)
        self.assertIn("Scan Speed QC", response.text)
        self.assertIn("Re-ID Recoveries", response.text)
        self.assertNotIn("https://", response.text)
        self.assertNotIn("http://", response.text)
        ids = re.findall(r'\bid="([^"]+)"', response.text)
        self.assertEqual(len(ids), len(set(ids)), "duplicate DOM ID")
        self.assertTrue({"glareRatio", "artifactSuppressedFrames", "fecRecoveredPackets",
                         "currentTargetBitrateKbps", "fusedFrontendActive", "grayPlaneReusedFrames",
                         "blurSuppressedFrames"} <= set(ids))
        # Live shell bindings exclude the self-contained exported report script.
        live_bindings = script.text.split("  const dom = {", 1)[1].split("\n  };", 1)[0]
        bindings = set(re.findall(r'getElementById\("([^"]+)"\)', live_bindings))
        self.assertTrue({"eventCount", "legendMaskVal", "switchesVal"} <= bindings)
        self.assertEqual(bindings.difference(ids), set(), "missing workstation DOM ID")


class CompareWebSocketTests(unittest.TestCase):
    def _build_client(self, tmp):
        folder = Path(tmp)
        (folder / "102.mp4").write_bytes(b"stub")
        app = create_app(video_dir=folder, engine_factory=FakeEngine)
        return TestClient(app)

    def test_perfetto_trace_endpoint_returns_downloadable_json(self):
        app = create_app(engine_factory=FakeEngine)
        app.state.active_engine = FakeEngine()
        with TestClient(app) as client:
            response = client.get("/api/trace/perfetto")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["traceEvents"][0]["name"], "fake")
        self.assertIn("endoscope_perfetto_trace.json", response.headers["content-disposition"])

    def test_modality_start_and_runtime_switch_are_forwarded(self):
        with tempfile.TemporaryDirectory() as tmp, self._build_client(tmp) as client:
            with client.websocket_connect("/ws/compare") as ws:
                ws.receive_json()
                ws.send_json({
                    "type": "start",
                    "video": "102.mp4",
                    "optical_modality": "nbi",
                })
                _receive_until(ws, lambda message: message.get("action") == "start")
                status = _receive_until(
                    ws,
                    lambda message: message.get("type") == "status"
                    and message.get("optical_modality_mode") == "nbi",
                )
                self.assertEqual(status["optical_modality_mode"], "nbi")
                frame = _receive_until(ws, lambda message: message.get("type") == "frame")
                self.assertEqual(frame["right"]["optical_modality"], 1)

                ws.send_json({"type": "modality", "optical_modality": "wli"})
                ack = _receive_until(ws, lambda message: message.get("action") == "modality")
                self.assertEqual(ack["optical_modality"], "wli")
                status = _receive_until(
                    ws,
                    lambda message: message.get("type") == "status"
                    and message.get("optical_modality_mode") == "wli",
                )
                self.assertEqual(status["optical_modality_mode"], "wli")
                frame = _receive_until(ws, lambda message: message.get("type") == "frame")
                self.assertEqual(frame["right"]["optical_modality"], 0)

    def test_rtfr_contour_and_load_forwarded_without_repacking(self):
        import json
        import struct

        telemetry = {"stage2_runs": 9, "governor_level": 1, "primary_track_id": 3,
                     "mask_track_id": 3, "mask_frame_index": 21, "mask_area_pct": 1.7,
                     "mask_eq_diameter_pct": 2.3, "circularity": 0.74,
                     "bbox_overestimation_pct": 31.2, "contour": [[0.2, 0.4], [0.5, 0.6], [0.6, 0.1]]}
        header = json.dumps({"frame_index": 22, "telemetry": telemetry, "payload_bytes": 4,
                             "tracks": [], "flow_vectors": []}).encode()
        packet = struct.pack("<4sI", b"RTFR", len(header)) + header + b"\xff\xd8\xff\xd9"
        engine = CompareEngine()
        packets = iter([memoryview(packet)])
        native = Mock(packet_ended=False)
        native.poll_latest_packet.side_effect = lambda: next(packets, None)
        engine._ctx.native_engine = native
        engine._ctx.active_engine = "cpp"
        engine._ctx.state = "running"
        with TestClient(create_app(engine_factory=lambda: engine)) as client:
            with client.websocket_connect("/ws/compare") as ws:
                _receive_until(ws, lambda msg: msg["type"] == "status")
                self.assertEqual(ws.receive_bytes(), packet)

    def test_binary_packet_and_precision_switch(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "polyp_best.onnx"
            model.touch()
            model.with_name("polyp_best_int8_qdq.onnx").touch()
            engine = CompareEngine(model_path=model)
            native = Mock(active_ep="CPUExecutionProvider", ep_device_label="CPU:AVX2", packet_ended=False)
            destroyed = Event()
            native.destroy.side_effect = destroyed.set
            packet = memoryview(b"RTFR\x02\0\0\0{}\xff\xd8\xff\xd9")
            packets = iter([packet])
            native.poll_latest_packet.side_effect = lambda: next(packets, None)
            ctx = engine._ctx
            ctx.native_engine = native
            ctx.active_engine = "cpp"
            ctx.state = "running"
            with TestClient(create_app(engine_factory=lambda: engine)) as client:
                with client.websocket_connect("/ws/compare") as ws:
                    status = _receive_until(ws, lambda m: m["type"] == "status")
                    self.assertEqual(status["model_precision"], "int8_qdq")
                    self.assertEqual(ws.receive_bytes(), packet)
                    ws.send_json({"type": "config", "model_precision": "fp32"})
                    ack = ws.receive_json()
                    self.assertEqual(ack["action"], "config")
                    self.assertEqual(ack["model_precision"], "fp32")
                    switched = ws.receive_json()
                    self.assertEqual(switched["model_precision"], "fp32")
                    self.assertEqual(switched["ep_device_label"], "CPU:AVX2")
                    native.pause.assert_called_once()
                    native.set_model.assert_called_once_with(model)
                    native.resume.assert_called_once()
                    # TestClient cancels the ASGI task on context exit. Let disconnect
                    # reach the worker thread that releases the native handle first.
                    ws.close()
                    self.assertTrue(destroyed.wait(timeout=5), "native teardown timed out")
            native.destroy.assert_called_once()

    def test_model_selection_without_int8(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "polyp_best.onnx"
            model.touch()
            engine = CompareEngine(model_path=model)
            self.assertEqual(engine.get_snapshot()["available_models"], ["fp32"])
            self.assertEqual(engine.configure("int8_qdq"), "fp32")
            with self.assertRaises(ValueError):
                engine.configure("fp16")

    def test_switch_right_engine_on_same_connection(self):
        with tempfile.TemporaryDirectory() as tmp, self._build_client(tmp) as client:
            with client.websocket_connect("/ws/compare") as ws:
                for mode in ("cpp", "python"):
                    ws.send_json(
                        {"type": "start", "video": "102.mp4", "right_engine": mode}
                    )
                    ack = _receive_until(ws, lambda m: m.get("action") == "start")
                    self.assertEqual(ack["requested_engine"], mode)
                    frame = _receive_until(ws, lambda m: m["type"] == "frame")
                    self.assertEqual(frame["active_engine"], mode)
                    self.assertEqual(frame["requested_engine"], mode)
                    self.assertEqual(frame["left"]["backlog_frames"], 0)
                    self.assertEqual(frame["right"]["tracker_ms"], 0.4)
                    self.assertEqual(frame["right"]["tracks"], [])
                    ws.send_json({"type": "reset"})
                    _receive_until(ws, lambda m: m.get("action") == "reset")

    def test_start_streams_frame_and_reset_returns_to_idle(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self._build_client(tmp) as client:
                with client.websocket_connect("/ws/compare") as websocket:
                    hello = websocket.receive_json()
                    self.assertEqual(hello["type"], "hello")

                    websocket.send_json({"type": "start", "video": "102.mp4"})
                    ack = _receive_until(
                        websocket,
                        lambda message: (
                            message.get("type") == "ack"
                            and message.get("action") == "start"
                        ),
                    )
                    self.assertEqual(ack["state"], "starting")
                    self.assertEqual(ack["video"], "102.mp4")
                    self.assertEqual(ack["requested_engine"], "cpp")

                    status = _receive_until(
                        websocket,
                        lambda message: (
                            message.get("type") == "status"
                            and message.get("state") == "running"
                        ),
                    )
                    self.assertEqual(status["total_frames"], 242)

                    frame = _receive_until(
                        websocket, lambda message: message.get("type") == "frame"
                    )
                    self.assertEqual(frame["state"], "running")
                    self.assertEqual(frame["left"]["e2e_latency_ms"], 128.4)
                    self.assertEqual(frame["left"]["backlog_frames"], 0)
                    self.assertEqual(frame["right"]["e2e_latency_ms"], 92.1)
                    self.assertEqual(frame["right"]["dropped_frames"], 0)
                    self.assertIn("primary_track_id", frame["right"])
                    self.assertIn("norm_area_pct", frame["right"])
                    self.assertIn("dwell_sec", frame["right"])
                    self.assertIn("jpeg_base64", frame["left"])
                    self.assertIn("jpeg_base64", frame["right"])

                    websocket.send_json({"type": "reset"})
                    reset_ack = _receive_until(
                        websocket,
                        lambda message: (
                            message.get("type") == "ack"
                            and message.get("action") == "reset"
                        ),
                    )
                    self.assertEqual(reset_ack["state"], "idle")
                    idle = _receive_until(
                        websocket,
                        lambda message: (
                            message.get("type") == "status"
                            and message.get("state") == "idle"
                        ),
                    )
                    self.assertEqual(idle["video"], None)

    def test_pause_step_and_resume_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self._build_client(tmp) as client:
                with client.websocket_connect("/ws/compare") as websocket:
                    websocket.receive_json()
                    websocket.send_json({"type": "start", "video": "102.mp4"})
                    _receive_until(
                        websocket,
                        lambda message: message.get("action") == "start",
                    )

                    websocket.send_json({"type": "pause"})
                    paused = _receive_until(
                        websocket,
                        lambda message: (
                            message.get("type") == "ack"
                            and message.get("action") == "pause"
                        ),
                    )
                    self.assertEqual(paused["state"], "paused")

                    websocket.send_json({"type": "step"})
                    stepped = _receive_until(
                        websocket,
                        lambda message: (
                            message.get("type") == "ack"
                            and message.get("action") == "step"
                        ),
                    )
                    self.assertEqual(stepped["state"], "paused")

                    websocket.send_json({"type": "resume"})
                    resumed = _receive_until(
                        websocket,
                        lambda message: (
                            message.get("type") == "ack"
                            and message.get("action") == "resume"
                        ),
                    )
                    self.assertEqual(resumed["state"], "running")

    def test_invalid_video_and_unknown_command_return_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self._build_client(tmp) as client:
                with client.websocket_connect("/ws/compare") as websocket:
                    websocket.receive_json()
                    websocket.send_json({"type": "start", "video": "../secret.mp4"})
                    error = _receive_until(
                        websocket,
                        lambda message: message.get("type") == "error",
                    )
                    self.assertEqual(error["action"], "start")

                    websocket.send_json({"type": "rewind"})
                    unknown = _receive_until(
                        websocket,
                        lambda message: (
                            message.get("type") == "error"
                            and "unknown message type" in message.get("message", "")
                        ),
                    )
                    self.assertIn("rewind", unknown["message"])

                    websocket.send_json({"type": "reset"})
                    reset_ack = _receive_until(
                        websocket,
                        lambda message: (
                            message.get("type") == "ack"
                            and message.get("action") == "reset"
                        ),
                    )
                    self.assertEqual(reset_ack["state"], "idle")


if __name__ == "__main__":
    unittest.main()
