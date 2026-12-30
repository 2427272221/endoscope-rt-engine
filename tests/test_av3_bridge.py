"""AV-3 ctypes layout, feature negotiation and native audio controls."""
import ctypes
import json
import struct
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from engine import cpp_bridge as bridge


class CtypesLibrary:
    """Exercise real ctypes call conversions without requiring a device or build."""
    def __init__(self, version=10):
        self.calls = []
        self.running = False
        self.muted = False
        self.pixels = (ctypes.c_uint8 * 6)(1, 2, 3, 4, 5, 6)
        self.lib = SimpleNamespace()
        required = (
            "create destroy last_error start pause resume step stop poll_latest_packet "
            "set_model active_ep set_jpeg_quality"
        ).split()
        for name in required:
            setattr(self.lib, "rt_engine_" + name, Mock(return_value=0))
        self.lib.rt_engine_create.return_value = 17
        self.lib.rt_engine_last_error.return_value = b"native stopped-only audio configuration"
        self.lib.rt_engine_active_ep.return_value = b"CPUExecutionProvider"
        telemetry_type = {1: bridge.RtTelemetry, 9: bridge.RtTelemetryP9, 10: bridge.RtTelemetryP10}[version]
        signature = ctypes.CFUNCTYPE(
            ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(telemetry_type),
            ctypes.POINTER(bridge.RtTrackInfo), ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(bridge.RtFlowVec), ctypes.c_int32, ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(bridge.RtFrameView),
        )

        def publish(handle, telemetry, tracks, track_capacity, track_count,
                    flows, flow_capacity, flow_count, view):
            self.calls.append(("poll", handle))
            telemetry.contents.frame_index = 7
            if version >= 9:
                telemetry.contents.stream_codec_label = b"libx264"
            if version == 10:
                audio = telemetry.contents
                audio.audio_backend_label = b"synthetic"
                audio.av_sync_offset_ms = -12.5
                audio.av_sync_state = 1
                audio.audio_rms_dbfs = -120
                audio.acoustic_alerts_played = 3
                audio.voice_markers_count = 2
                audio.audio_sample_rate = 48000
                audio.audio_muted = self.muted
                audio.voice_activity_active = 1
                audio.audio_pts_us = 280000
                audio.av_sync_corrections = 4
                audio.cue_response_latency_ms = 8.25
            track_count[0] = flow_count[0] = 0
            view[0] = bridge.RtFrameView(self.pixels, 6, 6)
            return bridge.RT_RC_NEW_FRAME

        # The v1 entry point is mandatory even when the richer ABI is present.
        self.lib.rt_engine_poll_latest_view = Mock(return_value=0)
        suffix = "" if version == 1 else f"_p{version}"
        setattr(self.lib, "rt_engine_poll_latest_view" + suffix, signature(publish))
        if version >= 9:
            self.lib.rt_engine_set_stream_codec = Mock(return_value=0)
            self.lib.rt_engine_request_keyframe = Mock(return_value=0)
        if version == 10:
            @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32)
            def configure(handle, source, muted):
                self.calls.append(("configure", handle, source, muted))
                if self.running:
                    return bridge.RT_RC_ERR_STATE
                self.muted = bool(muted)
                return 0

            @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32)
            def mute(handle, muted):
                self.calls.append(("mute", handle, muted))
                self.muted = bool(muted)
                return 0

            self.lib.rt_engine_configure_audio = configure
            self.lib.rt_engine_set_audio_muted = mute
        bound = object.__new__(bridge._CoreLibrary)
        bound.lib = self.lib
        bound._bind()
        self.bound = bound

    def create(self, **options):
        with patch.object(bridge, "_get_library", return_value=self.bound):
            return bridge.CppCoreEngine.create("fixture.onnx", 2, 1, **options)


class Av3BridgeTests(unittest.TestCase):
    def test_exact_p10_layout_extends_p9_without_padding_guess(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP9), 832)
        expected = {
            "audio_backend_label": 832, "av_sync_offset_ms": 864, "av_sync_state": 872,
            "audio_rms_dbfs": 876, "acoustic_alerts_played": 880, "voice_markers_count": 888,
            "audio_sample_rate": 896, "audio_muted": 900, "voice_activity_active": 904,
            "audio_reserved": 908, "audio_pts_us": 912, "av_sync_corrections": 920,
            "cue_response_latency_ms": 928,
        }
        for field, offset in expected.items():
            self.assertEqual(getattr(bridge.RtTelemetryP10, field).offset, offset, field)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP10), 928 + ctypes.sizeof(ctypes.c_double))

    def test_ctypes_p10_poll_mute_and_stopped_only_errors(self):
        fixture = CtypesLibrary()
        with fixture.create(audio_source="synthetic", audio_mute=True) as core:
            self.assertEqual(fixture.calls, [("configure", 17, b"synthetic", 1)])
            self.assertIs(fixture.lib.rt_engine_poll_latest_view_p10.argtypes[1]._type_, bridge.RtTelemetryP10)
            view = core.poll_latest_view()
            self.assertEqual(bytes(view.readonly_bytes()), bytes([1, 2, 3, 4, 5, 6]))
            self.assertEqual(view.frame_index, 7)
            self.assertEqual(core.audio_telemetry(), {
                "audio_backend_label": "synthetic", "av_sync_offset_ms": -12.5,
                "av_sync_state": 1, "audio_rms_dbfs": -120.0,
                "acoustic_alerts_played": 3, "voice_markers_count": 2,
                "audio_sample_rate": 48000, "audio_muted": True,
                "voice_activity_active": True, "audio_pts_us": 280000,
                "av_sync_corrections": 4, "cue_response_latency_ms": 8.25,
            })
            core.set_audio_muted(False)
            core.poll_latest_view()
            self.assertFalse(core.audio_telemetry()["audio_muted"])
            self.assertEqual(core.stream_telemetry()["stream_codec_label"], "libx264")
            fixture.running = True
            with self.assertRaisesRegex(bridge.CppCoreError, "stopped-only"):
                core.configure_audio("off")
            for value in (0, 1, "false", None):
                with self.assertRaises(ValueError):
                    core.set_audio_muted(value)
            with self.assertRaises(ValueError):
                core.configure_audio("microphone")

    def test_default_auto_and_legacy_negotiation_are_additive(self):
        fixture = CtypesLibrary()
        with fixture.create():
            self.assertEqual(fixture.calls[0], ("configure", 17, b"auto", 0))
        for version, telemetry in ((1, bridge.RtTelemetry), (9, bridge.RtTelemetryP9)):
            with self.subTest(version=version):
                legacy = CtypesLibrary(version)
                with legacy.create() as core:
                    self.assertIs(type(core.telemetry()), telemetry)
                    self.assertEqual(core.poll_latest_view().frame_index, 7)
                    with self.assertRaisesRegex(bridge.CppCoreError, "P10"):
                        core.set_audio_muted(True)
                    with self.assertRaisesRegex(bridge.CppCoreError, "P10"):
                        core.audio_telemetry()
                with self.assertRaisesRegex(bridge.CppCoreError, "P10"):
                    legacy.create(audio_source="synthetic")
                with self.assertRaisesRegex(bridge.CppCoreError, "P10"):
                    legacy.create(audio_mute=True)


@unittest.skipUnless(bridge.DEFAULT_DLL_PATH.exists(), "Build P10 rt_core for native acceptance")
class Av3NativeBridgeTests(unittest.TestCase):
    def test_native_poll_packet_mute_and_off_backends(self):
        if not hasattr(bridge._get_library().lib, "rt_engine_poll_latest_view_p10"):
            self.skipTest("P10 native ABI not built")
        import cv2
        import numpy as np
        from experiments.eval_segmentation import fixture_detector

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model = directory / "fixture.onnx"
            fixture_detector(model)
            source = directory / "clip.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
            if not writer.isOpened():
                self.skipTest("Local MJPEG fixture encoder unavailable")
            try:
                for _ in range(3):
                    writer.write(np.full((48, 64, 3), 80, dtype=np.uint8))
            finally:
                writer.release()
            for backend in ("synthetic", "off"):
                with self.subTest(backend=backend), bridge.CppCoreEngine(
                    model, 64, 48, audio_source=backend, audio_mute=True, stream_codec="mjpeg"
                ) as core:
                    core.start(source)
                    with self.assertRaises(bridge.CppCoreError):
                        core.configure_audio("off")
                    core.resume()
                    deadline = time.monotonic() + 3
                    snapshot = packet_header = None
                    while time.monotonic() < deadline:
                        if core.poll_latest_view() is not None:
                            snapshot = core.audio_telemetry()
                        packet = core.poll_latest_packet()
                        if packet is not None:
                            size = struct.unpack_from("<I", packet, 4)[0]
                            packet_header = json.loads(bytes(packet[8:8 + size]))
                        if snapshot is not None and packet_header is not None:
                            break
                        time.sleep(.002)
                    self.assertIsNotNone(snapshot)
                    self.assertIsNotNone(packet_header)
                    self.assertEqual(snapshot["audio_backend_label"], backend)
                    self.assertTrue(snapshot["audio_muted"])
                    self.assertEqual(packet_header["telemetry"]["audio_backend_label"], backend)
                    self.assertEqual(packet_header["telemetry"]["audio_sample_rate"],
                                     48000 if backend == "synthetic" else 0)
                    core.set_audio_muted(False)
                    core.stop()
