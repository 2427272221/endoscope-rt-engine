import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from engine.web_server import create_app, list_test_videos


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

    def _bump(self):
        self.version += 1

    def start(self, video):
        if video != "102.mp4":
            raise ValueError(f"video not available: {video}")
        self.video = video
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
            "dropped_frames": 0,
            "primary_track_id": None,
            "norm_area_pct": None,
            "dwell_sec": None,
            "primary_track_measured": False,
            "primary_low_conf": False,
            "active_tracks": 0,
            "confirmed_tracks": 0,
            "id_switches": 0,
            "jpeg_base64": "",
        }
        self._bump()
        return "starting"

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
        self.steps += 1
        self.left["frame_index"] += 1
        self.right["frame_index"] += 1
        self._bump()
        return self.state

    def reset(self):
        self.state = "idle"
        self.video = None
        self.left = None
        self.right = None
        self._bump()
        return self.state

    def stop(self):
        self.stopped += 1

    def get_snapshot(self):
        return {
            "state": self.state,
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
        self.assertNotIn("https://", response.text)
        self.assertNotIn("http://", response.text)


class CompareWebSocketTests(unittest.TestCase):
    def _build_client(self, tmp):
        folder = Path(tmp)
        (folder / "102.mp4").write_bytes(b"stub")
        app = create_app(video_dir=folder, engine_factory=FakeEngine)
        return TestClient(app)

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
