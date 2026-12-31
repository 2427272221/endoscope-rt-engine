"""AV-16 append-only telemetry, legacy negotiation and frame/health parity."""
import ctypes
import os
from pathlib import Path
import struct
import tempfile
import unittest

import cv2
from fastapi.testclient import TestClient
import numpy as np

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av4 import unpack_packet
from experiments.eval_segmentation import fixture_detector
from test_av12_p19 import P19Library


class P23BridgeTests(unittest.TestCase):
    def test_abi_sizes_and_independent_legacy_float_and_p23_double(self):
        sizes = (768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768, 1800, 1824, 2032, 2272, 2296, 2328, 2360)
        for version, size in enumerate(sizes, 8):
            view = getattr(bridge, f"RtTelemetryP{version}")
            self.assertEqual(ctypes.sizeof(view), size, version)
            self.assertEqual(view.glare_ratio.offset, 124 if version < 23 else 2328, version)
        self.assertTrue(issubclass(bridge.RtTelemetryP23, bridge.RtTelemetryP22))
        raw = bytearray(2360)
        struct.pack_into("<f", raw, 124, 0.125)
        struct.pack_into("<Q", raw, 2312, 2**41 + 5)
        struct.pack_into("<dQQi", raw, 2328, 1 / 7, 2**63 + 1, 2**62 + 3, 3840)
        old, new = bridge.RtTelemetryP22.from_buffer(raw), bridge.RtTelemetryP23.from_buffer(raw)
        self.assertEqual(old.glare_ratio, 0.125)
        self.assertEqual(new.av15_dict()["extrapolation_aborted_frames"], 2**41 + 5)
        self.assertEqual(new.av16_dict(), {
            "glare_ratio": 1 / 7, "artifact_suppressed_frames": 2**63 + 1,
            "fec_recovered_packets": 2**62 + 3, "current_target_bitrate_kbps": 3840,
        })

    def test_p22_fallback_preserves_legacy_measurements_and_rejects_explicit_options(self):
        fixture = P19Library()
        poll19 = fixture.lib.rt_engine_poll_latest_view_p19
        tail = fixture.lib.rt_engine_poll_latest_view.argtypes[2:]

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(bridge.RtTelemetryP22), *tail)
        def poll22(handle, telemetry, *args):
            rc = poll19(handle, ctypes.cast(telemetry, ctypes.POINTER(bridge.RtTelemetryP19)), *args)
            telemetry.contents.glare_ratio = 0.25
            telemetry.contents.queue_wait_p95_ms = 5.75
            return rc

        fixture.lib.rt_engine_poll_latest_view_p22 = poll22
        fixture.bound._bind()
        gateway = CompareEngine()
        app = create_app()
        with fixture.create() as core, TestClient(app) as client:
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP22)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            self.assertEqual(core.telemetry().glare_ratio, 0.25)
            self.assertEqual(core.av15_telemetry()["queue_wait_p95_ms"], 5.75)
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                core.av16_telemetry()
            for backend in (None, "python", "cpp"):
                gateway._ctx.active_engine = backend
                gateway._ctx.native_engine = core if backend == "cpp" else None
                app.state.active_engine = gateway if backend else None
                snapshot = client.get("/api/health").json()
                self.assertEqual(snapshot["schema_version"], 23)
                for name in bridge.AV16_FIELDS:
                    self.assertIsNone(snapshot[name])
        for options in ({"kalman_track": 0}, {"fec_group": 4}):
            with self.subTest(options=options), self.assertRaises(bridge.CppCoreUnsupportedError):
                fixture.create(**options)

    def test_invalid_prestart_options_rejected_before_ctypes_conversion(self):
        fixture = P19Library()
        for factory in (create_app, CompareEngine, fixture.create):
            for option, values in (("kalman_track", (-1, 2, 0.0, "1", None, 2**32)),
                                   ("fec_group", (-1, 1, 33, 2**32 + 4, False, "4", 4.0, None))):
                for value in values:
                    with self.subTest(option=option, value=value), self.assertRaises(ValueError):
                        factory(**{option: value})


@unittest.skipUnless(os.name == "nt" and bridge.DEFAULT_DLL_PATH.is_file(), "Built Windows native DLL required")
class P23NativeTests(unittest.TestCase):
    def test_p22_canary_and_glare_suppression_match_view_packet_and_health(self):
        class Guarded(ctypes.Structure):
            _fields_ = [("prefix", bridge.RtTelemetryP22), ("guard", ctypes.c_ubyte * 32)]

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model, video, store = directory / "detector.onnx", directory / "glare.avi", directory / "cases.jsonl"
            fixture_detector(model)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 25, (160, 120))
            self.assertTrue(writer.isOpened())
            try:
                frame = np.zeros((120, 160, 3), dtype=np.uint8)
                frame[20:100, 20:140] = 255
                for _ in range(3):
                    writer.write(frame)
            finally:
                writer.release()
            app = create_app(case_store=store)
            gateway = CompareEngine(case_store=store)
            with bridge.CppCoreEngine.create(model, 160, 120, ep="cpu", threads=1, gpu_preprocess="cpu",
                    async_media=False, audio_source="off", stream_codec="mjpeg", phi_mask="off", case_store=store,
                    kalman_track=0, fec_group=4) as core, TestClient(app) as client:
                self.assertIs(type(core.telemetry()), bridge.RtTelemetryP23)
                for group in (2, 32, 0):
                    self.assertEqual(core.configure_p23(1, group), bridge.RT_RC_OK)
                core.start(video)
                with self.assertRaises(bridge.CppCoreStateError):
                    core.configure_p23(0, 4)
                gateway._ctx.native_engine = core
                gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
                app.state.active_engine = gateway
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                old, view = Guarded(), bridge.RtFrameView()
                old.guard[:] = [0xA5] * 32
                rc = core._lib.rt_engine_poll_latest_view_p22(core._handle, ctypes.byref(old.prefix),
                    None, 0, None, None, 0, None, ctypes.byref(view))
                self.assertEqual(rc, bridge.RT_RC_NEW_FRAME)
                self.assertEqual(old.prefix.frame_index, 0)
                self.assertEqual(bytes(old.guard), b"\xa5" * 32)
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                self.assertEqual(core.poll_latest_view().frame_index, 1)
                expected = {"glare_ratio": 0.5, "artifact_suppressed_frames": 2,
                            "fec_recovered_packets": 0, "current_target_bitrate_kbps": 0}
                self.assertEqual(core.av16_telemetry(), expected)
                packet = unpack_packet(core.poll_latest_packet())[0]
                self.assertEqual(packet["telemetry"]["glare_ratio"], expected["glare_ratio"])
                self.assertEqual({name: packet[name] for name in expected}, expected)
                for health in (core.health(), client.get("/api/health").json()):
                    self.assertEqual(health["schema_version"], 23)
                    self.assertEqual({name: health[name] for name in expected}, expected)


if __name__ == "__main__":
    unittest.main()
