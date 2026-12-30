"""P16 production ABI, encoder parameter sets and gateway observations."""
import ctypes
import os
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av4 import unpack_packet
from experiments.eval_segmentation import fixture_detector
from test_av8_surface import P15Library


class Av9CompatibilityTests(unittest.TestCase):
    def test_legacy_dll_defaults_work_but_explicit_av9_is_not_silently_ignored(self):
        fixture = P15Library()
        with fixture.create() as core:
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP15)
            for action in (core.configure_av9, core.av9_telemetry):
                with self.assertRaises(bridge.CppCoreUnsupportedError):
                    action()
        for values in ({"rtsp_timeout_sec": 1}, {"shm_sink": "Local\\av9"}):
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                fixture.create(**values)

    def test_invalid_configuration_rejected_at_all_python_entrypoints(self):
        for values in ({"rtsp_timeout_sec": 0}, {"rtsp_timeout_sec": 86401},
                       {"rtsp_timeout_sec": True}, {"rtsp_timeout_sec": 1.5},
                       {"shm_sink": None}, {"shm_sink": "bad\0name"}):
            for factory in (CompareEngine, create_app):
                with self.subTest(factory=factory.__name__, values=values), self.assertRaises(ValueError):
                    factory(**values)

    def test_legacy_gateway_does_not_invent_p16_measurements(self):
        fixture = P15Library()
        with fixture.create() as core:
            engine = CompareEngine()
            engine._ctx.native_engine = core
            engine._ctx.active_engine, engine._ctx.state = "cpp", "running"
            app = create_app(engine_factory=lambda: engine)
            app.state.active_engine = engine
            with TestClient(app) as client:
                health = client.get("/api/health").json()
                self.assertTrue(health["available"])
                for name, _ in bridge.RtTelemetryP16._fields_:
                    self.assertIsNone(health[name], name)


@unittest.skipUnless(bridge.DEFAULT_DLL_PATH.is_file() and os.name == "nt", "Built Windows native DLL required")
class Av9NativeTests(unittest.TestCase):
    def test_p16_parameter_sets_shared_output_and_p15_canary(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP15), 1720)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP16), 1768)
        self.assertEqual(bridge.RtTelemetryP16.avc_codec_string.offset, 1720)
        self.assertEqual(bridge.RtTelemetryP16.rtsp_sessions_reaped.offset, 1736)
        self.assertEqual(bridge.RtTelemetryP16.shm_frames_published.offset, 1760)

        class LegacyBuffer(ctypes.Structure):
            _fields_ = [("telemetry", bridge.RtTelemetryP15), ("guard", ctypes.c_ubyte * 32)]

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model, video = directory / "fixture.onnx", directory / "fixture.avi"
            fixture_detector(model)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 80))
            self.assertTrue(writer.isOpened())
            try:
                for shade in (40, 55, 70):
                    writer.write(np.full((80, 96, 3), shade, dtype=np.uint8))
            finally:
                writer.release()
            name = "Local\\ENSC_AV9_NATIVE_" + str(os.getpid())
            with bridge.CppCoreEngine(model, 96, 80, ep="cpu", threads=1,
                                       stream_codec="h264", audio_source="off", async_media=False,
                                       shm_sink=name, rtsp_timeout_sec=1) as core:
                self.assertIsInstance(core.telemetry(), bridge.RtTelemetryP16)
                for timeout in (1, 86400, 15):
                    core.configure_av9(timeout, name)
                core.start(video)
                with self.assertRaises(bridge.CppCoreStateError):
                    core.configure_av9()
                for index in range(3):
                    core.request_keyframe()
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    raw = core.poll_latest_packet()
                    header, video_bytes, _ = unpack_packet(raw)
                    self.assertEqual(bytes(raw[:4]), b"RTAV")
                    self.assertTrue(header["is_keyframe"])
                    # Annex-B delimiters may have three or four bytes.
                    import re
                    nals = [nal for nal in re.split(b"\x00\x00(?:\x00)?\x01", bytes(video_bytes)) if nal]
                    types = [nal[0] & 31 for nal in nals]
                    self.assertEqual(types[:2], [7, 8])
                    self.assertLess(types.index(6), types.index(5))
                    codec = "avc1." + nals[0][1:4].hex()
                    self.assertEqual(header["avc_codec_string"], codec)
                    self.assertEqual(header["telemetry"]["shm_frames_published"], index + 1)
                    health = core.health()
                    self.assertEqual(health["avc_codec_string"], codec)
                    self.assertEqual(health["shm_frames_published"], index + 1)
                    if index == 0:
                        legacy = LegacyBuffer()
                        legacy.guard[:] = [0xa5] * 32
                        view = bridge.RtFrameView()
                        rc = core._lib.rt_engine_poll_latest_view_p15(
                            core._handle, ctypes.byref(legacy.telemetry), None, 0, None,
                            None, 0, None, ctypes.byref(view))
                        self.assertEqual(rc, bridge.RT_RC_NEW_FRAME)
                        self.assertEqual(bytes(legacy.guard), b"\xa5" * 32)
                    else:
                        self.assertEqual(core.poll_latest_view().frame_index, index)
                        self.assertEqual(core.av9_telemetry()["shm_frames_published"], index + 1)
                core.stop()
                self.assertEqual(core.health()["shm_frames_published"], 3)
                self.assertEqual(core.health()["rtp_retransmitted_packets"], 0)


if __name__ == "__main__":
    unittest.main()
