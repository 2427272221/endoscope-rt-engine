"""P18 ABI negotiation, legacy buffer bounds and real paired media output."""
import ctypes
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from engine import cpp_bridge as bridge
from engine.web_server import HEALTH_SCHEMA_VERSION
from experiments.eval_segmentation import fixture_detector
from test_av10_p17 import P17Library


class P18BridgeTests(unittest.TestCase):
    def test_layout_validation_and_legacy_negotiation(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP17), 1800)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP18), 1824)
        for name, offset in (("srtp_active", 1800), ("hls_variant_count", 1804),
                             ("srtp_protected_packets", 1808), ("srtp_auth_failures", 1816)):
            self.assertEqual(getattr(bridge.RtTelemetryP18, name).offset, offset)
        fixture = P17Library()
        with fixture.create() as core:
            self.assertIsInstance(core.telemetry(), bridge.RtTelemetryP17)
            for action in (core.av11_telemetry, lambda: core.configure_srtp("")):
                with self.assertRaises(bridge.CppCoreUnsupportedError):
                    action()
        for key in (None, True, "x", "00" * 29, "00" * 31, "g" * 60, "a" * 39, "a" * 41, "a" * 39 + "=", "\0" * 40):
            with self.subTest(length=len(key) if isinstance(key, str) else None), self.assertRaises(ValueError):
                bridge._validate_srtp_key(key)
        for key in ("00" * 30, "A" * 40, "inline:" + "A" * 40):
            bridge._validate_srtp_key(key)

    def test_native_p18_secure_counts_and_unchanged_p17_canary(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model, video = directory / "fixture.onnx", directory / "fixture.avi"
            fixture_detector(model)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (96, 80))
            self.assertTrue(writer.isOpened())
            try:
                for index in range(8):
                    writer.write(np.full((80, 96, 3), (index * 17) % 255, np.uint8))
            finally:
                writer.release()
            # Public fixed test material; not a real endpoint credential.
            key = "00" * 30
            with bridge.CppCoreEngine(model, 96, 80, ep="cpu", threads=1, stream_codec="h264",
                                      audio_source="off", async_media=False,
                                      rtp_dst="127.0.0.1:59088", srtp_key=key) as core:
                self.assertIsInstance(core.telemetry(), bridge.RtTelemetryP18)
                core.start(video)
                for index in range(8):
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    packet = bytes(core.poll_latest_packet())
                    header = json.loads(packet[8:8 + int.from_bytes(packet[4:8], "little")])
                    self.assertTrue(header["srtp_active"])
                    self.assertGreater(header["srtp_protected_packets"], 0)
                    self.assertEqual(header["hls_variant_count"], 2)
                    if index == 0:
                        class Guarded(ctypes.Structure):
                            _fields_ = [("telemetry", bridge.RtTelemetryP17), ("guard", ctypes.c_ubyte * 32)]
                        old, view = Guarded(), bridge.RtFrameView()
                        old.guard[:] = [0xA5] * 32
                        rc = core._lib.rt_engine_poll_latest_view_p17(core._handle, ctypes.byref(old.telemetry),
                            None, 0, None, None, 0, None, ctypes.byref(view))
                        self.assertEqual(rc, bridge.RT_RC_NEW_FRAME)
                        self.assertEqual(bytes(old.guard), b"\xa5" * 32)
                    else:
                        core.poll_latest_view()
                    with self.assertRaises(bridge.CppCoreStateError):
                        core.configure_srtp("")
                core.stop()
                health = core.health()
                self.assertEqual(health["schema_version"], HEALTH_SCHEMA_VERSION)
                self.assertEqual(health["hls_variant_count"], 2)
                self.assertGreater(health["srtp_protected_packets"], 0)
                self.assertEqual(health["srtp_auth_failures"], 0)
                master = core.get_hls_resource("master.m3u8").decode()
                for variant in ("high", "low"):
                    self.assertIn(variant + "/stream.m3u8", master)
                    self.assertIn(b"#EXT-X-ENDLIST", core.get_hls_resource(variant + "/stream.m3u8"))
                self.assertEqual(core.get_hls_resource("init.mp4"), core.get_hls_resource("high/init.mp4"))
                for name in ("high/../init.mp4", "low/high/init.mp4", "high/master.m3u8", "../master.m3u8"):
                    with self.assertRaises(ValueError):
                        core.get_hls_resource(name)


if __name__ == "__main__":
    unittest.main()
