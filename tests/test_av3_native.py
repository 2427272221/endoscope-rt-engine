"""Native websocket mute validation and same-frame P10 transport telemetry."""
import json
import tempfile
import unittest
from pathlib import Path

from websockets.sync.client import connect

from experiments.benchmark_av1 import CLI, child, free_port, wait_http
from experiments.eval_segmentation import fixture_detector

ROOT = Path(__file__).resolve().parents[1]


class AV3NativeControlTests(unittest.TestCase):
    def test_prestart_mute_boolean_validation_and_live_telemetry(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model = directory / "detector.onnx"
            fixture_detector(model)
            port = free_port()
            command = [CLI, "--serve", "--port", port, "--model", model,
                       "--stream-codec", "mjpeg", "--audio-source", "synthetic"]
            with child(command) as process:
                wait_http(f"http://127.0.0.1:{port}/api/videos", process)
                with connect(f"ws://127.0.0.1:{port}/ws/compare", compression=None,
                             close_timeout=2) as ws:
                    def receive(kind):
                        for _ in range(100):
                            message = ws.recv(timeout=10)
                            if isinstance(message, bytes):
                                if kind == "packet":
                                    n = int.from_bytes(message[4:8], "little")
                                    return json.loads(message[8:8+n])
                                continue
                            data = json.loads(message)
                            if data["type"] == kind:
                                return data
                            self.assertNotEqual(data["type"], "error", data)
                        self.fail(f"Missing {kind}")

                    receive("hello")
                    self.assertEqual(receive("status")["state"], "idle")
                    ws.send(json.dumps({"action": "audio_mute", "muted": True}))
                    self.assertTrue(receive("ack")["audio_muted"])
                    self.assertTrue(receive("status")["audio_muted"])
                    for invalid in ("true", 2):
                        ws.send(json.dumps({"action": "audio_mute", "muted": invalid}))
                        self.assertEqual(receive("error")["action"], "audio_mute")
                    ws.send(json.dumps({"action": "start", "video": "102.mp4",
                                        "model_precision": "fp32", "stream_codec": "mjpeg"}))
                    self.assertTrue(receive("ack")["audio_muted"])
                    receive("status")
                    packet = receive("packet")
                    telemetry = packet["telemetry"]
                    self.assertEqual(telemetry["audio_backend_label"], "synthetic")
                    self.assertEqual(telemetry["audio_sample_rate"], 48000)
                    self.assertTrue(telemetry["audio_muted"])
                    self.assertEqual(telemetry["av_sync_state"], 1)
                    self.assertLessEqual(abs(telemetry["av_sync_offset_ms"]), 20)
                    self.assertAlmostEqual(telemetry["av_sync_offset_ms"],
                        (packet["pts_us"] - telemetry["audio_pts_us"]) / 1000, places=6)
                    self.assertIn("events", packet)
                    ws.send(json.dumps({"action": "audio_mute", "muted": False}))
                    self.assertFalse(receive("ack")["audio_muted"])
                    self.assertFalse(receive("status")["audio_muted"])
                    for _ in range(20):
                        telemetry = receive("packet")["telemetry"]
                        if not telemetry["audio_muted"]:
                            break
                    self.assertFalse(telemetry["audio_muted"])
                    ws.send('{"action":"reset"}')
                    self.assertEqual(receive("ack")["state"], "idle")
                    self.assertFalse(receive("status")["audio_muted"])


if __name__ == "__main__":
    unittest.main()
