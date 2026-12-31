"""AV15 telemetry layout, bounded legacy polls, and native frame/health parity."""
import ctypes
import math
import os
from pathlib import Path
import struct
import tempfile
import unittest

from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av4 import unpack_packet
from experiments.eval_segmentation import fixture_detector
from test_av1 import video_fixture


class P22BridgeTests(unittest.TestCase):
    def test_p21_prefix_and_full_width_tail(self):
        self.assertTrue(issubclass(bridge.RtTelemetryP22, bridge.RtTelemetryP21))
        sizes = (768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768, 1800, 1824, 2032, 2272, 2296, 2328)
        for version, size in enumerate(sizes, 8):
            self.assertEqual(ctypes.sizeof(getattr(bridge, f'RtTelemetryP{version}')), size, version)
        for name, offset in (("queue_wait_p50_ms", 2296), ("queue_wait_p95_ms", 2304),
                             ("extrapolation_aborted_frames", 2312), ("ort_spinning_enabled", 2320)):
            self.assertEqual(getattr(bridge.RtTelemetryP22, name).offset, offset, name)
        raw = bytearray(2328)
        struct.pack_into("<d", raw, 2032 + 20 * 8, 42.75)
        struct.pack_into("<i", raw, 2292, 3)
        struct.pack_into("<ddQi", raw, 2296, 0.125, 1.875, 2**63 + 7, 1)
        data = bridge.RtTelemetryP22.from_buffer(raw)
        self.assertEqual(data.av13_dict()["latency_ms"]["e2e"]["p99"], 42.75)
        self.assertEqual(data.av14_dict()["detect_interval"], 3)
        self.assertEqual(data.av15_dict(), {
            "queue_wait_p50_ms": 0.125, "queue_wait_p95_ms": 1.875,
            "extrapolation_aborted_frames": 2**63 + 7, "ort_spinning_enabled": True,
        })
        self.assertIs(data.av15_dict()["ort_spinning_enabled"], True)
        struct.pack_into("<i", raw, 2320, 0)
        self.assertIs(data.av15_dict()["ort_spinning_enabled"], False)

    def test_idle_gateway_does_not_invent_queue_or_thread_measurements(self):
        with TestClient(create_app()) as client:
            health = client.get("/api/health").json()
            self.assertEqual(health["schema_version"], 22)
            for key in ("queue_wait_p50_ms", "queue_wait_p95_ms", "extrapolation_aborted_frames",
                        "ort_spinning_enabled"):
                self.assertIsNone(health[key])


@unittest.skipUnless(os.name == "nt" and bridge.DEFAULT_DLL_PATH.is_file(), "Built Windows native DLL required")
class P22NativeTests(unittest.TestCase):
    def test_p21_canary_p22_view_packet_and_native_gateway_health(self):
        class Guarded(ctypes.Structure):
            _fields_ = [("prefix", bridge.RtTelemetryP21), ("guard", ctypes.c_ubyte * 32)]

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model = directory / "detector.onnx"
            store = directory / "cases.jsonl"
            fixture_detector(model)
            video = video_fixture(directory, 6)
            gateway = CompareEngine(case_store=store)
            app = create_app(case_store=store)
            with bridge.CppCoreEngine.create(model, 160, 120, ep="cpu", threads=1, gpu_preprocess="cpu",
                    async_media=False, audio_source="off", case_store=store) as core, TestClient(app) as client:
                self.assertIs(type(core.telemetry()), bridge.RtTelemetryP22)
                core.start(video)
                gateway._ctx.native_engine = core
                gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
                app.state.active_engine = gateway
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                old, frame = Guarded(), bridge.RtFrameView()
                old.guard[:] = [0xA5] * 32
                rc = core._lib.rt_engine_poll_latest_view_p21(core._handle, ctypes.byref(old.prefix),
                    None, 0, None, None, 0, None, ctypes.byref(frame))
                self.assertEqual(rc, bridge.RT_RC_NEW_FRAME)
                self.assertEqual(old.prefix.frame_index, 0)
                self.assertEqual(old.prefix.detect_interval, 1)
                self.assertEqual(bytes(old.guard), b"\xa5" * 32)
                for index in range(1, 4):
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    self.assertEqual(core.poll_latest_view().frame_index, index)
                    view = core.av15_telemetry()
                    self.assertTrue(0 <= view["queue_wait_p50_ms"] <= view["queue_wait_p95_ms"])
                    self.assertTrue(math.isfinite(view["queue_wait_p95_ms"]))
                    self.assertEqual(view["extrapolation_aborted_frames"], 0)
                    self.assertIs(view["ort_spinning_enabled"], False)
                    packet = unpack_packet(core.poll_latest_packet())[0]
                    native = core.health()
                    health = client.get("/api/health").json()
                    self.assertEqual(native["schema_version"], 22)
                    self.assertEqual(health["schema_version"], 22)
                    for snapshot in (packet, native, health):
                        self.assertEqual(snapshot["frames_processed"], index + 1)
                        self.assertIs(snapshot["ort_spinning_enabled"], False)
                        self.assertEqual(snapshot["extrapolation_aborted_frames"], 0)
                        for key in ("queue_wait_p50_ms", "queue_wait_p95_ms"):
                            self.assertAlmostEqual(snapshot[key], view[key], places=5)


if __name__ == "__main__":
    unittest.main()
