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
                                   "--watchdog-timeout-ms", "1000", "--igtl-port", "auto",
                                   "--stream-codec", "mjpeg", "--hud-trail", "off", "--hud-radar", "on"], cwd=ROOT)
        self.addCleanup(server.wait, 10)
        self.addCleanup(server.terminate)

        def fetch(path, patch=None, expected=200):
            http = HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                if patch is None:
                    http.request("GET", path)
                else:
                    body = patch if isinstance(patch, bytes) else json.dumps(patch)
                    http.request("POST", path, body, {"Content-Type": "application/json"})
                response = http.getresponse()
                self.assertEqual(response.status, expected)
                return response.read()
            finally:
                http.close()

        def check_hud(data, trail, radar):
            self.assertEqual(data["schema_version"], 38)
            self.assertIs(type(data["uncovered_quadrant_mask"]), int)
            self.assertIn(data["uncovered_quadrant_mask"], range(16))
            for key in ("sweep_depth_mm", "sweep_arc_length_px"):
                self.assertGreaterEqual(data[key], 0, key)
            self.assertIs(type(data["frame_infer_skipped"]), bool)
            for key in ("kalman_cov_rx", "kalman_cov_ry", "last_frame_infer_ms", "last_frame_track_ms"):
                self.assertGreaterEqual(data[key], 0, key)
            self.assertLessEqual(abs(data["kalman_cov_angle_rad"]), 3.142)
            for key in ("hud_trail_active", "hud_radar_active", "active_track_trail_len"):
                self.assertIs(type(data[key]), int)
            self.assertEqual((data["hud_trail_active"], data["hud_radar_active"]), (trail, radar))
            self.assertIn(data["active_track_trail_len"], range(17) if trail else (0,))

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
            events = json.loads(fetch("/api/trace/chrome"))["traceEvents"]
            self.assertTrue({"Decode", "Infer", "Encode"} <= {e["name"] for e in events})
            self.assertTrue(all(e["pid"] > 0 and e["tid"] > 0 and e["ts"] > 0 for e in events))
            self.assertEqual(frame["hotpath_alloc_count"], 0)
            self.assertGreater(frame["peak_working_set_mb"], 0)
            self.assertTrue(ws.ping().wait(5))
            for action in ("pause", "config", "modality", "step"):
                ws.send(json.dumps({"type": action, "model_precision": "fp32", "optical_modality": "nbi"}))
                self.assertEqual(receive("ack")["action"], action)
                status = receive("status")
                self.assertEqual(status["state"], "paused")
            self.assertEqual(status["model_precision"], "fp32")
            stepped = receive("packet")
            self.assertGreater(stepped["frame_index"], frame["frame_index"])
            self.assertFalse(stepped["bypass_active"])
            self.assertEqual(stepped["telemetry"]["optical_modality"], 1)
            check_hud(stepped, 0, 1)
            self.assertEqual((stepped["privacy_mask_mode"], stepped["hud_style_mode"]), (0, 0))
            fetch("/api/config", {"privacy_mode": "off", "hud_style": "invalid"}, 422)
            for field in ("hud_trail", "hud_radar"):
                for value in (None, 0, 1, -1, 1.0, "0", "true", "OFF", " on", "off\0", [], {}):
                    fetch("/api/config", {"privacy_mode": "off", field: value}, 422)
            for patch in (b'{"hud_trail":true,"hud_trail":"off"}', b'{"hud_radar":"on","hud_radar":false}',
                          {"hud_trail": True, "hud_radar": 1}, {"hud_radar_active": False}):
                fetch("/api/config", patch, 422)
            for invalid in ({"optics_enabled": "on"}, {"optics_strength": -1}, {"optics_strength": 1.01}):
                fetch("/api/config", invalid, 422)
            applied = json.loads(fetch("/api/config", {"optics_enabled": True, "optics_strength": 0.6}))
            self.assertIs(applied["health"]["optics_enabled"], True)
            self.assertEqual(applied["health"]["optics_strength"], 0.6)
            health = json.loads(fetch("/api/health"))
            check_hud(health, 0, 1)
            self.assertGreater(health["igtl_port"], 0)
            self.assertEqual(health["igtl_port"], stepped["igtl_port"])
            self.assertEqual(health["igtl_connected_clients"], 0)
            for key in ("workflow_phase", "effective_withdrawal_sec"):
                self.assertEqual(health[key], stepped[key])
            doc = json.loads(fetch("/api/photodoc"))
            self.assertEqual(doc["autodoc_captured_count"], len(doc["photos"]))
            self.assertTrue(doc["photos"][0]["thumbnail_png_base64"].startswith("iVBORw0KGgo"))
            reset = json.loads(fetch("/api/photodoc/reset", {}))
            self.assertEqual(reset["photos"], [])
            self.assertEqual(reset["timeline"], doc["timeline"])
            self.assertEqual(health["privacy_mask_mode"], 0)
            updates = (({"hud_radar": False}, 0, 0, 0, 0),
                       ({"privacy_mode": "frosted", "hud_style": "classic", "hud_trail": True, "hud_radar": "on"}, 1, 1, 1, 1),
                       ({"privacy_mode": "solid", "hud_radar": "off"}, 2, 1, 1, 0),
                       ({"hud_style": "precision", "privacy_mode": "off", "hud_trail": "off"}, 3, 0, 0, 0),
                       ({"privacy_mode": "vignette", "hud_trail": "on", "hud_radar": True}, 0, 0, 1, 1))
            for patch, privacy, hud, trail, radar in updates:
                response = json.loads(fetch("/api/config", patch))
                self.assertEqual(response["updated"], patch)
                health = response["health"]
                check_hud(health, trail, radar)
                self.assertEqual((health["privacy_mask_mode"], health["hud_style_mode"]), (privacy, hud))
                ws.send('{"type":"step"}')
                self.assertEqual(receive("ack")["action"], "step")
                self.assertEqual(receive("status")["state"], "paused")
                previous = stepped["frame_index"]
                stepped = receive("packet")
                self.assertEqual(stepped["frame_index"], previous + 1)
                check_hud(stepped, trail, radar)
                self.assertIs(stepped["optics_enabled"], True)
                self.assertGreater(stepped["optics_comp_ms"], 0)
                health = json.loads(fetch("/api/health"))
                check_hud(health, trail, radar)
                self.assertEqual(stepped["active_track_trail_len"], health["active_track_trail_len"])
                for key in ("kalman_cov_rx", "kalman_cov_ry", "kalman_cov_angle_rad",
                            "last_frame_infer_ms", "last_frame_track_ms", "frame_infer_skipped",
                            "sweep_depth_mm", "sweep_arc_length_px", "uncovered_quadrant_mask",
                            "sweep_dx_px", "sweep_dy_px", "lumen_center_x", "lumen_center_y",
                            "lumen_confidence", "optics_comp_ms"):
                    self.assertEqual(stepped[key], health[key], key)
                self.assertEqual((stepped["privacy_mask_mode"], stepped["hud_style_mode"]), (privacy, hud))
                self.assertEqual(stepped["privacy_masked_ratio"] > 0, privacy != 3)
            ws.send('{"type":"resume"}')
            self.assertEqual(receive("status")["state"], "running")
            self.assertGreater(receive("packet")["frame_index"], stepped["frame_index"])
            ws.send('{"type":"reset"}')
            self.assertEqual(receive("status")["state"], "idle")
