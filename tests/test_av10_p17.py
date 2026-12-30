"""P17 ABI negotiation, output-only enhancement and real in-memory HLS."""
import ctypes
import os
from pathlib import Path
import re
import tempfile
import unittest

import cv2
import numpy as np

from engine import cpp_bridge as bridge
from experiments.benchmark_av4 import unpack_packet
from experiments.eval_segmentation import fixture_detector
from test_av8_surface import P15Library


P17_VALUES = {"hls_active_segments": 6, "hls_sequence": 2**40 + 9,
              "vascular_enhance_active": True, "cold_start_first_frame_ms": 7.25}


class P17Library(P15Library):
    def __init__(self):
        super().__init__()
        self.enhancement_mode = b"auto"
        self.resources = {b"stream.m3u8": b"#EXTM3U\n", b"init.mp4": b"init-bytes"}
        self.resource_storage = ctypes.create_string_buffer(256)
        previous_poll = self.lib.rt_engine_poll_latest_view_p15

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(bridge.RtTelemetryP17),
                          *self.lib.rt_engine_poll_latest_view.argtypes[2:])
        def poll(handle, telemetry, *args):
            rc = previous_poll(handle, ctypes.cast(telemetry, ctypes.POINTER(bridge.RtTelemetryP15)), *args)
            for name, value in P17_VALUES.items():
                setattr(telemetry.contents, name, value)
            return rc

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p)
        def configure(handle, timeout, mapping):
            return bridge.RT_RC_OK

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_char_p)
        def enhance(handle, mode):
            self.enhancement_mode = mode
            return bridge.RT_RC_OK

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_char_p,
                          ctypes.POINTER(bridge.RtPacketView))
        def resource(handle, name, pointer):
            if name not in self.resources:
                return bridge.RT_RC_ERR_ARGUMENT if name.startswith(b"seg_") else bridge.RT_RC_ERR_STATE
            data = self.resources[name]
            self.resource_storage.value = data
            pointer.contents.data = ctypes.cast(self.resource_storage, ctypes.POINTER(ctypes.c_uint8))
            pointer.contents.size_bytes = len(data)
            return bridge.RT_RC_OK

        self.lib.rt_engine_poll_latest_view_p17 = poll
        self.lib.rt_engine_configure_p16 = configure
        self.lib.rt_engine_set_vascular_enhancement = enhance
        self.lib.rt_engine_get_hls_resource = resource
        self.bound._bind()


class P17BridgeTests(unittest.TestCase):
    def test_p17_layout_full_width_metrics_and_copied_resources(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP16), 1768)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP17), 1800)
        self.assertEqual(ctypes.sizeof(bridge.RtRuntimeConfig), 24)
        for name, offset in (("hls_active_segments", 1768), ("hls_sequence", 1776),
                             ("vascular_enhance_active", 1784), ("cold_start_first_frame_ms", 1792)):
            self.assertEqual(getattr(bridge.RtTelemetryP17, name).offset, offset)
        fixture = P17Library()
        with fixture.create(enhance_vascular="on") as core:
            self.assertTrue(core.supports_vascular_enhancement)
            self.assertEqual(fixture.enhancement_mode, b"on")
            core.poll_latest_view()
            self.assertEqual(core.av10_telemetry(), P17_VALUES)
            first = core.get_hls_resource("stream.m3u8")
            self.assertEqual(core.get_hls_resource("init.mp4"), b"init-bytes")
            self.assertEqual(first, b"#EXTM3U\n")
            fixture.running = True
            core.set_vascular_enhancement("off")
            self.assertEqual(fixture.enhancement_mode, b"off")
            for mode in (None, True, 1, "", "AUTO", "on\0", "yes"):
                with self.subTest(mode=mode), self.assertRaises(ValueError):
                    core.set_vascular_enhancement(mode)
            self.assertEqual(fixture.enhancement_mode, b"off")
            for name in (None, "../init.mp4", "/init.mp4", "seg_.m4s", "seg_-1.m4s", "seg_١.m4s",
                         "seg_1.m4s?x", "stream.m3u8\0"):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    core.get_hls_resource(name)
            with self.assertRaises(bridge.CppCoreArgumentError):
                core.get_hls_resource("seg_12.m4s")
            del fixture.resources[b"init.mp4"]
            with self.assertRaises(bridge.CppCoreStateError):
                core.get_hls_resource("init.mp4")

    def test_legacy_defaults_preserve_poll_and_explicit_enhancement_is_unsupported(self):
        fixture = P15Library()
        with fixture.create() as core:
            self.assertFalse(core.supports_vascular_enhancement)
            self.assertIsInstance(core.telemetry(), bridge.RtTelemetryP15)
            self.assertNotIsInstance(core.telemetry(), bridge.RtTelemetryP17)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            for action in (core.av10_telemetry, lambda: core.set_vascular_enhancement("auto"),
                           lambda: core.get_hls_resource("stream.m3u8")):
                with self.assertRaises(bridge.CppCoreUnsupportedError):
                    action()
        for mode in ("on", "off"):
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                fixture.create(enhance_vascular=mode)


@unittest.skipUnless(bridge.DEFAULT_DLL_PATH.is_file() and os.name == "nt", "Built Windows native DLL required")
class P17NativeTests(unittest.TestCase):
    def test_native_old_poll_canaries_hot_output_and_hls_with_aac_only(self):
        legacy_polls = [("", bridge.RtTelemetry), ("_ex", bridge.RtTelemetryEx),
                        ("_p2", bridge.RtTelemetryP2), ("_p6", bridge.RtTelemetryP6),
                        ("_p12", bridge.RtTelemetryP12), ("_p15", bridge.RtTelemetryP15),
                        ("_p16", bridge.RtTelemetryP16)]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model, video = directory / "fixture.onnx", directory / "fixture.avi"
            fixture_detector(model)
            frame = np.empty((80, 96, 3), np.uint8)
            for x in range(frame.shape[1]):
                frame[:, x] = [115 + (12 if (x // 4) % 2 else -12),
                               145 + (12 if (x // 4) % 2 else -12), 55]
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 80))
            self.assertTrue(writer.isOpened())
            try:
                for _ in range(12):
                    writer.write(frame)
            finally:
                writer.release()
            with bridge.CppCoreEngine(model, 96, 80, ep="cpu", threads=1,
                                      render_annotations=False, phi_mask="off",
                                      stream_codec="h264", audio_source="synthetic",
                                      async_media=False) as core:
                self.assertIsInstance(core.telemetry(), bridge.RtTelemetryP17)
                with self.assertRaises(bridge.CppCoreStateError):
                    core.get_hls_resource("stream.m3u8")
                core.start(video)
                core.set_optical_modality("nbi")
                cold_start = None
                raw_first = None
                for index in range(12):
                    mode = "off" if index % 2 else "auto"
                    core.set_vascular_enhancement(mode)
                    core.request_keyframe()
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    packet = core.poll_latest_packet()
                    self.assertEqual(bytes(packet[:4]), b"RTAV")
                    header, payload, _ = unpack_packet(packet)
                    expected = mode == "auto"
                    self.assertEqual(header["vascular_enhance_active"], expected)
                    self.assertEqual(header["telemetry"]["vascular_enhance_active"], expected)
                    self.assertGreater(header["cold_start_first_frame_ms"], 0)
                    if cold_start is None:
                        cold_start = header["cold_start_first_frame_ms"]
                    self.assertEqual(header["cold_start_first_frame_ms"], cold_start)
                    if index < len(legacy_polls):
                        suffix, telemetry_type = legacy_polls[index]

                        class Guarded(ctypes.Structure):
                            _fields_ = [("telemetry", telemetry_type), ("guard", ctypes.c_uint8 * 32)]

                        old, view = Guarded(), bridge.RtFrameView()
                        old.guard[:] = [0xA5] * 32
                        function = getattr(core._lib, "rt_engine_poll_latest_view" + suffix)
                        rc = function(core._handle, ctypes.byref(old.telemetry), None, 0, None,
                                      None, 0, None, ctypes.byref(view))
                        self.assertEqual(rc, bridge.RT_RC_NEW_FRAME)
                        self.assertEqual(bytes(old.guard), b"\xa5" * 32)
                        raw = ctypes.string_at(view.data, view.size_bytes)
                    else:
                        borrowed = core.poll_latest_view()
                        raw = bytes(borrowed.readonly_bytes())
                        self.assertEqual(core.av10_telemetry()["vascular_enhance_active"], expected)
                    if raw_first is None:
                        raw_first = raw
                    self.assertEqual(raw, raw_first, "hot enhancement must never mutate diagnostic BGR")
                self.assertEqual(core.step(), bridge.RT_RC_ENDED)
                core.stop()
                playlist = core.get_hls_resource("stream.m3u8").decode("ascii")
                self.assertIn("#EXT-X-ENDLIST", playlist)
                names = re.findall(r"^seg_\d+\.m4s$", playlist, re.MULTILINE)
                self.assertGreaterEqual(len(names), 1)
                self.assertLessEqual(len(names), 6)
                initialization = core.get_hls_resource("init.mp4")
                self.assertIn(b"avc1", initialization)
                self.assertIn(b"mp4a", initialization,
                              "H264 HLS must enable AAC without RTSP or clips")
                segment = core.get_hls_resource(names[-1])
                self.assertIn(b"moof", segment)
                self.assertIn(b"mdat", segment)
                health = core.health()
                self.assertEqual(health["hls_active_segments"], len(names))
                self.assertEqual(health["cold_start_first_frame_ms"], cold_start)
                with self.assertRaises(bridge.CppCoreArgumentError):
                    core.get_hls_resource("seg_999999999999.m4s")


if __name__ == "__main__":
    unittest.main()
