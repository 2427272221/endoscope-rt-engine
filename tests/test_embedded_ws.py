import json
import socket
import struct
import subprocess
import time
import unittest
from http.client import HTTPConnection
from pathlib import Path

from websockets.sync.client import connect


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "cpp_engine/build/rt_engine_cli.exe"


@unittest.skipUnless(CLI.is_file() and (ROOT / "data/test_videos/102.mp4").is_file()
                     and (ROOT / "models/polyp_best.onnx").is_file(), "Build CLI and provide local assets")
class NativeStreamTests(unittest.TestCase):
    def test_http_and_controls_during_rtfr_stream(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = subprocess.Popen([CLI, "--serve", "--port", str(port), "--web-dir", "web",
                                   "--stream-codec", "mjpeg"], cwd=ROOT)
        self.addCleanup(server.wait, 10)
        self.addCleanup(server.terminate)

        def fetch(path, patch=None, expected=200):
            http = HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                if patch is None:
                    http.request("GET", path)
                else:
                    http.request("POST", path, json.dumps(patch), {"Content-Type": "application/json"})
                response = http.getresponse()
                self.assertEqual(response.status, expected)
                return response.read()
            finally:
                http.close()

        deadline = time.monotonic() + 10
        while True:
            try:
                self.assertIn("102.mp4", json.loads(fetch("/api/videos"))["videos"])
                break
            except ConnectionRefusedError:
                if server.poll() is not None or time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)

        with connect(f"ws://127.0.0.1:{port}/ws/compare", compression=None, close_timeout=2) as ws:
            def receive(kind):
                for _ in range(20):
                    data = ws.recv(timeout=15)
                    if isinstance(data, bytes):
                        magic, n = struct.unpack_from("<4sI", data)
                        self.assertEqual(magic, b"RTFR")
                        header = json.loads(data[8:8+n])
                        self.assertEqual(header["payload_bytes"], len(data) - n - 8)
                        self.assertEqual(data[8+n:10+n], b"\xff\xd8")
                        self.assertEqual(data[-2:], b"\xff\xd9")
                        if kind == "packet":
                            return header
                    else:
                        message = json.loads(data)
                        self.assertNotEqual(message["type"], "error", message)
                        if message["type"] == kind:
                            return message
                self.fail(f"missing {kind}")

            self.assertTrue(receive("hello")["right_only"])
            self.assertEqual(receive("status")["state"], "idle")
            ws.send(['{"type":"start",', '"video":"102.mp4"}'])
            self.assertEqual(receive("status")["total_frames"], 242)
            frame = receive("packet")
            self.assertEqual(len(frame["telemetry"]["quadrant_coverage"]), 4)
            self.assertIn("blind_spot_mask", frame["telemetry"])
            self.assertIn(b'id="mucosalRadar"', fetch("/"))
            self.assertIn(b"updateMucosalRadar", fetch("/app.js"))
            self.assertIn(b"#mucosalRadar", fetch("/style.css"))
            self.assertTrue(json.loads(fetch("/api/trace/perfetto"))["traceEvents"])
            self.assertTrue(ws.ping().wait(5))
            for action in ("pause", "config", "modality", "step"):
                ws.send(json.dumps({"type": action, "model_precision": "fp32", "optical_modality": "nbi"}))
                self.assertEqual(receive("ack")["action"], action)
                status = receive("status")
                self.assertEqual(status["state"], "paused")
            self.assertEqual(status["model_precision"], "fp32")
            stepped = receive("packet")
            self.assertGreater(stepped["frame_index"], frame["frame_index"])
            self.assertEqual(stepped["telemetry"]["optical_modality"], 1)
            self.assertEqual((stepped["schema_version"], stepped["privacy_mask_mode"], stepped["hud_style_mode"]),
                             (25, 0, 0))
            fetch("/api/config", {"privacy_mode": "off", "hud_style": "invalid"}, 422)
            self.assertEqual(json.loads(fetch("/api/health"))["privacy_mask_mode"], 0)
            for patch, privacy, hud in (({"privacy_mode": "frosted", "hud_style": "classic"}, 1, 1),
                                        ({"privacy_mode": "solid"}, 2, 1),
                                        ({"hud_style": "precision", "privacy_mode": "off"}, 3, 0),
                                        ({"privacy_mode": "vignette"}, 0, 0)):
                health = json.loads(fetch("/api/config", patch))["health"]
                self.assertEqual((health["privacy_mask_mode"], health["hud_style_mode"]), (privacy, hud))
                ws.send('{"type":"step"}')
                self.assertEqual(receive("ack")["action"], "step")
                self.assertEqual(receive("status")["state"], "paused")
                previous = stepped["frame_index"]
                stepped = receive("packet")
                self.assertEqual(stepped["frame_index"], previous + 1)
                self.assertEqual((stepped["privacy_mask_mode"], stepped["hud_style_mode"]), (privacy, hud))
                self.assertEqual(stepped["privacy_masked_ratio"] > 0, privacy != 3)
            ws.send('{"type":"resume"}')
            self.assertEqual(receive("status")["state"], "running")
            self.assertGreater(receive("packet")["frame_index"], stepped["frame_index"])
            ws.send('{"type":"reset"}')
            self.assertEqual(receive("status")["state"], "idle")
