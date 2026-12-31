"""P21 prefix preservation, detector cadence and HTTP control on both gateways."""
import ctypes
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

from fastapi.testclient import TestClient
import httpx
from websockets.sync.client import connect

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, HEALTH_SCHEMA_VERSION, create_app
from experiments.benchmark_av1 import CLI, VIDEO, child, free_port, wait_http
from experiments.benchmark_av4 import unpack_packet
from experiments.eval_segmentation import fixture_detector
from test_av1 import video_fixture
from test_av12_p19 import P19Library


class P21BridgeTests(unittest.TestCase):
    def test_p20_prefix_and_full_width_p21_tail(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP21), 2296)
        self.assertTrue(issubclass(bridge.RtTelemetryP21, bridge.RtTelemetryP20))
        raw = bytearray(2296)
        struct.pack_into("<Q", raw, 2232, 2**42 + 1)
        struct.pack_into("<QQii", raw, 2272, 2**44 + 2, 2**46 + 3, 1, 0)
        data = bridge.RtTelemetryP21.from_buffer(raw)
        self.assertEqual(data.av13_dict()["total_cases_count"], 2**42 + 1)
        self.assertEqual(data.av14_dict(), {
            "infer_skipped_frames": 2**44 + 2, "track_feature_reused_frames": 2**46 + 3,
            "yuv_direct_preprocess_active": True, "detect_interval": "auto",
        })
        struct.pack_into("<ii", raw, 2288, 0, 3)
        self.assertIs(data.av14_dict()["yuv_direct_preprocess_active"], False)
        self.assertEqual(data.av14_dict()["detect_interval"], 3)

    def test_legacy_dll_reports_null_and_rejects_mixed_updates_before_writes(self):
        fixture = P19Library()
        for value in ("auto", "2", 3):
            with self.subTest(value=value), self.assertRaises(bridge.CppCoreUnsupportedError):
                fixture.create(detect_interval=value)
        gateway = CompareEngine()
        app = create_app(engine_factory=lambda: gateway)
        app.state.active_engine = gateway
        with fixture.create(detect_interval="1") as core, TestClient(app) as client:
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            self.assertFalse(core.supports_detect_interval)
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                core.av14_telemetry()
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                core.av15_telemetry()
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                core.set_detect_interval(1)
            for backend in ("python", "cpp"):
                gateway._ctx.active_engine = backend
                gateway._ctx.native_engine = core if backend == "cpp" else None
                health = client.get("/api/health").json()
                self.assertEqual(health["schema_version"], HEALTH_SCHEMA_VERSION)
                for field in (*bridge.AV14_FIELDS, *bridge.AV15_FIELDS, "frames_processed"):
                    self.assertIsNone(health[field])
            gateway._ctx.state = "running"
            prior = dict(fixture.runtime)
            reply = client.post("/api/config", json={"conf_threshold": 0.75, "detect_interval": "auto",
                                                     "enhance_vascular": "on"})
            self.assertEqual(reply.status_code, 501, reply.text)
            self.assertEqual(fixture.runtime, prior)
            self.assertEqual(fixture.enhancement_mode, b"auto")

    def test_strict_detector_json_validation_precedes_session_check(self):
        with TestClient(create_app()) as client:
            for value in ("auto", 1, 2, 3, "1", "2", "3"):
                with self.subTest(value=value):
                    reply = client.post("/api/config", json={"detect_interval": value})
                    self.assertEqual(reply.status_code, 409, reply.text)
            for value in (None, True, False, 0, -1, 4, 1.0, "", "0", "02", " 2", "AUTO", [], {}):
                with self.subTest(value=value):
                    reply = client.post("/api/config", json={"detect_interval": value, "burn_osd": True})
                    self.assertEqual(reply.status_code, 422, reply.text)
                    for factory in (CompareEngine, create_app):
                        with self.assertRaises(ValueError):
                            factory(detect_interval=value)
            reply = client.post("/api/config", content=b'{"detect_interval":"auto","detect_interval":1}')
            self.assertEqual(reply.status_code, 422, reply.text)


@unittest.skipUnless(os.name == "nt" and bridge.DEFAULT_DLL_PATH.is_file(), "Built Windows native DLL required")
class P21NativeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.model = self.directory / "detector.onnx"
        self.store = self.directory / "cases.jsonl"
        fixture_detector(self.model)

    def test_live_config_view_packet_health_and_legacy_poll_bounds(self):
        class Guarded(ctypes.Structure):
            _fields_ = [("prefix", bridge.RtTelemetryP20), ("canary", ctypes.c_ubyte * 24)]

        gateway = CompareEngine(detect_interval=2)
        app = create_app(case_store=self.store)
        video = video_fixture(self.directory, 9)
        with bridge.CppCoreEngine.create(self.model, 160, 120, ep="cpu", threads=1, gpu_preprocess="cpu",
                detect_interval="2", async_media=False, audio_source="off", case_store=self.store) as core, \
                TestClient(app) as client:
            core.start(video)
            gateway._ctx.native_engine = core
            gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
            app.state.active_engine = gateway
            self.assertEqual(core.step(), bridge.RT_RC_OK)
            old, frame = Guarded(), bridge.RtFrameView()
            old.canary[:] = [0xA5] * 24
            rc = core._lib.rt_engine_poll_latest_view_p20(core._handle, ctypes.byref(old.prefix),
                None, 0, None, None, 0, None, ctypes.byref(frame))
            self.assertEqual(rc, bridge.RT_RC_NEW_FRAME)
            self.assertEqual(old.prefix.frame_index, 0)
            self.assertEqual(bytes(old.canary), b"\xa5" * 24)
            self.assertEqual(core.health()["detect_interval"], 2)
            rejected = client.post("/api/config", json={"detect_interval": 3, "abr_min_kbps": 100000})
            self.assertEqual(rejected.status_code, 422, rejected.text)
            self.assertEqual(core.health()["detect_interval"], 2)
            for index, (value, normalized) in enumerate((("3", 3), ("auto", "auto"), (1, 1)), 1):
                reply = client.post("/api/config", json={"detect_interval": value, "conf_threshold": 0.375})
                self.assertEqual(reply.status_code, 200, reply.text)
                self.assertEqual(reply.json()["updated"]["detect_interval"], value)
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                self.assertEqual(core.poll_latest_view().frame_index, index)
                view = core.av14_telemetry()
                self.assertEqual(view["detect_interval"], normalized)
                packet = unpack_packet(core.poll_latest_packet())[0]
                health = client.get("/api/health").json()
                self.assertEqual(health["schema_version"], HEALTH_SCHEMA_VERSION)
                self.assertEqual(health["active_conf_threshold"], 0.375)
                for snapshot in (packet, health):
                    self.assertEqual(snapshot["frames_processed"], index + 1)
                    self.assertEqual({key: snapshot[key] for key in bridge.AV14_FIELDS}, view)

    @unittest.skipUnless(CLI.is_file() and VIDEO.is_file(), "Embedded server and MP4 required")
    def test_embedded_server_applies_interval_to_paused_session(self):
        port = free_port()
        origin = f"http://127.0.0.1:{port}"
        command = [CLI, "--serve", "--port", port, "--model", self.model, "--case-store", self.store,
                   "--detect-interval", 2, "--ort-spin", 1, "--audio-source", "off", "--stream-codec", "mjpeg", "--ep", "cpu"]
        with child(command) as process, httpx.Client(base_url=origin, trust_env=False) as client:
            idle = json.loads(wait_http(origin + "/api/health", process))
            self.assertEqual((idle["schema_version"], idle["detect_interval"]), (HEALTH_SCHEMA_VERSION, 2))
            self.assertIs(idle["ort_spinning_enabled"], True)
            with connect(f"ws://127.0.0.1:{port}/ws/compare", compression=None, close_timeout=2) as ws:
                def command_ack(action, **options):
                    ws.send(json.dumps({"action": action, **options}))
                    for _ in range(50):
                        response = ws.recv(timeout=5)
                        if isinstance(response, bytes):
                            continue
                        data = json.loads(response)
                        self.assertNotEqual(data["type"], "error", data)
                        if data["type"] == "ack" and data["action"] == action:
                            return data
                    self.fail(f"No acknowledgment for {action}")

                command_ack("start", video=VIDEO.name, model_precision="fp32")
                self.assertEqual(command_ack("pause")["state"], "paused")
                for value, expected in (("auto", "auto"), ("3", 3), (1, 1)):
                    reply = client.post("/api/config", json={"detect_interval": value, "enhance_vascular": "off"})
                    self.assertEqual(reply.status_code, 200, reply.text)
                    self.assertEqual(reply.json()["updated"]["detect_interval"], value)
                    command_ack("step")
                    health = client.get("/api/health").json()
                    self.assertEqual(health["detect_interval"], expected)
                    self.assertIs(health["ort_spinning_enabled"], True)
                    self.assertGreater(health["frames_processed"], 0)


if __name__ == "__main__":
    unittest.main()
