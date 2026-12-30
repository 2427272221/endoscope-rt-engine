"""P12 ABI negotiation, configuration and borrowed native health JSON."""
import ctypes
import json
import unittest
from pathlib import Path
from unittest.mock import Mock

from engine import cpp_bridge as bridge
from test_av3_bridge import CtypesLibrary


class P12Library(CtypesLibrary):
    def __init__(self, version=12):
        super().__init__(10)
        self.state = "idle"
        self.health_buffer = ctypes.create_string_buffer(4096)
        self.lib.rt_engine_configure_p11 = Mock(return_value=0)
        self.lib.rt_engine_export_dicom_sc = Mock(return_value=0)
        telemetry_type = bridge.RtTelemetryP12 if version == 12 else bridge.RtTelemetryP11
        signature = ctypes.CFUNCTYPE(
            ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(telemetry_type),
            *self.lib.rt_engine_poll_latest_view.argtypes[2:],
        )

        def publish(handle, telemetry, tracks, track_capacity, track_count,
                    flows, flow_capacity, flow_count, view):
            data = telemetry.contents
            data.frame_index = 21
            data.clock_domain = 1
            data.osd_enabled = 1
            if version == 12:
                data.working_set_mb = 137.5
                data.rtp_packets_sent = 42
                data.rtp_bytes_sent = 4096
                data.rtp_packets_dropped = 2
                data.rtp_send_errors = 1
                data.vad_noise_suppressed = 8
                data.bandpass_rms_dbfs = -36.5
                data.zero_crossing_rate = 0.125
                data.pip_enabled = 1
                data.worker_busy = 1
                data.worker_queue_depth = 2
                data.worker_queue_high_water = 4
                data.audio_capture_depth = 3
                data.audio_capture_high_water = 5
                data.audio_cue_depth = 1
                data.audio_cue_high_water = 6
                data.audio_marker_depth = 0
                data.audio_marker_high_water = 7
                data.stream_encode_ms = 2.75
            track_count[0] = flow_count[0] = 0
            view[0] = bridge.RtFrameView(self.pixels, 6, 6)
            return bridge.RT_RC_NEW_FRAME

        setattr(self.lib, f"rt_engine_poll_latest_view_p{version}", signature(publish))
        if version == 12:
            @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
                              ctypes.c_char_p, ctypes.c_char_p)
            def configure(handle, pip_zoom, destination, sdp):
                self.calls.append(("p12", handle, pip_zoom, destination, sdp))
                return bridge.RT_RC_ERR_STATE if self.running else 0

            @ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
            def health(handle):
                self.calls.append(("health", handle))
                self.health_buffer.value = json.dumps({
                    "schema_version": 12, "state": self.state, "healthy": self.state != "error",
                    "working_set_mb": 137.5, "queues": {"worker": {"current": 2, "high_water": 4}},
                    "rtp": {"packets_sent": 42, "bytes_sent": 4096, "packets_dropped": 2, "send_errors": 1},
                    "vad": {"bandpass_rms_dbfs": -36.5, "zero_crossing_rate": 0.125, "noise_suppressed": 8},
                    "pip_enabled": True,
                }).encode()
                return ctypes.addressof(self.health_buffer)

            self.lib.rt_engine_configure_p12 = configure
            self.lib.rt_engine_get_health_json = health
        self.bound._bind()


class Av5BridgeTests(unittest.TestCase):
    def test_exact_p12_prefix_and_ordered_field_offsets(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP11), 952)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP12), 1080)
        expected = [
            ("working_set_mb", ctypes.c_double, 952),
            ("rtp_bytes_sent", ctypes.c_uint64, 960),
            ("rtp_packets_dropped", ctypes.c_uint64, 968),
            ("rtp_send_errors", ctypes.c_uint64, 976),
            ("vad_noise_suppressed", ctypes.c_uint64, 984),
            ("bandpass_rms_dbfs", ctypes.c_float, 992),
            ("zero_crossing_rate", ctypes.c_float, 996),
            ("pip_enabled", ctypes.c_int32, 1000),
            ("worker_busy", ctypes.c_int32, 1004),
            ("worker_queue_depth", ctypes.c_uint64, 1008),
            ("worker_queue_high_water", ctypes.c_uint64, 1016),
            ("audio_capture_depth", ctypes.c_uint64, 1024),
            ("audio_capture_high_water", ctypes.c_uint64, 1032),
            ("audio_cue_depth", ctypes.c_uint64, 1040),
            ("audio_cue_high_water", ctypes.c_uint64, 1048),
            ("audio_marker_depth", ctypes.c_uint64, 1056),
            ("audio_marker_high_water", ctypes.c_uint64, 1064),
            ("stream_encode_ms", ctypes.c_double, 1072),
        ]
        self.assertEqual(bridge.RtTelemetryP12._fields_, [(name, kind) for name, kind, _ in expected])
        for name, _, offset in expected:
            self.assertEqual(getattr(bridge.RtTelemetryP12, name).offset, offset, name)
        parent = bridge.RtTelemetryP11
        seen = set()
        while parent is not ctypes.Structure:
            for name, _ in parent._fields_:
                # Legacy ctypes subclasses shadow e.g. nice_type; compare the
                # nearest exported descriptor, not an older hidden name.
                if name not in seen:
                    self.assertEqual(getattr(bridge.RtTelemetryP12, name).offset, getattr(parent, name).offset)
                    seen.add(name)
            parent = parent.__bases__[0]

    def test_p12_ctypes_poll_config_snapshot_and_stopped_only_error(self):
        fixture = P12Library()
        with fixture.create(pip_zoom=False, rtp_dst="127.0.0.1:5004", sdp_out=Path("local.sdp")) as core:
            self.assertIn(("p12", 17, 0, b"127.0.0.1:5004", b"local.sdp"), fixture.calls)
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP12)
            self.assertIs(fixture.lib.rt_engine_poll_latest_view_p12.argtypes[1]._type_, bridge.RtTelemetryP12)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            snapshot = core.av5_telemetry()
            self.assertEqual(snapshot, {
                "working_set_mb": 137.5, "rtp_packets_sent": 42, "rtp_bytes_sent": 4096,
                "rtp_packets_dropped": 2, "rtp_send_errors": 1, "vad_noise_suppressed": 8,
                "bandpass_rms_dbfs": -36.5, "zero_crossing_rate": 0.125,
                "pip_enabled": True, "worker_busy": True,
                "worker_queue_depth": 2, "worker_queue_high_water": 4,
                "audio_capture_depth": 3, "audio_capture_high_water": 5,
                "audio_cue_depth": 1, "audio_cue_high_water": 6,
                "audio_marker_depth": 0, "audio_marker_high_water": 7, "stream_encode_ms": 2.75,
            })
            core.configure_p12()
            self.assertEqual(fixture.calls[-1], ("p12", 17, -1, b"", b""))
            core.configure_p12(True, "[::1]:5004")
            self.assertEqual(fixture.calls[-1][2], 1)
            fixture.running = True
            with self.assertRaisesRegex(bridge.CppCoreError, "stopped-only"):
                core.configure_p12(False)

    def test_live_health_is_copied_before_borrowed_buffer_changes(self):
        fixture = P12Library()
        with fixture.create() as core:
            first = core.health()
            fixture.state = "running"
            second = core.health()
            fixture.health_buffer.value = b"{}"
            self.assertEqual(first["state"], "idle")
            self.assertEqual(second["state"], "running")
            self.assertEqual(second["rtp"]["bytes_sent"], 4096)
            self.assertIs(fixture.lib.rt_engine_get_health_json.restype, ctypes.c_char_p)
        with self.assertRaisesRegex(bridge.CppCoreError, "destroyed"):
            core.health()

    def test_legacy_fallback_rejects_explicit_p12_features(self):
        for fixture, telemetry in ((P12Library(11), bridge.RtTelemetryP11),
                                   (CtypesLibrary(10), bridge.RtTelemetryP10),
                                   (CtypesLibrary(1), bridge.RtTelemetry)):
            with self.subTest(telemetry=telemetry.__name__):
                with fixture.create() as core:
                    self.assertIs(type(core.telemetry()), telemetry)
                    self.assertIsNotNone(core.poll_latest_view())
                    for action in (core.health, core.av5_telemetry, lambda: core.configure_p12(True)):
                        with self.assertRaisesRegex(bridge.CppCoreError, "P12"):
                            action()
                for options in ({"pip_zoom": False}, {"rtp_dst": "localhost:5004"}):
                    with self.assertRaisesRegex(bridge.CppCoreError, "P12"):
                        fixture.create(**options)

    def test_configuration_rejects_invalid_values_before_native_config(self):
        fixture = P12Library()
        with fixture.create() as core:
            before = len(fixture.calls)
            invalid = [
                {"pip_zoom": value} for value in (-1, 0, 1, "on", "off")
            ] + [{"rtp_dst": value} for value in (
                None, 42, "localhost", ":5004", "localhost:0", "localhost:65536",
                "localhost:-1", "localhost:1.5", "rtp://localhost:5004", "local host:5004",
                "::1:5004", "[broken]:5004", "localhost:５００４", "localhost:5004\x00",
            )] + [{"sdp_out": "local.sdp"}, {"rtp_dst": "localhost:5004", "sdp_out": "bad\x00.sdp"}]
            for options in invalid:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    core.configure_p12(**options)
            self.assertEqual(len(fixture.calls), before)


if __name__ == "__main__":
    unittest.main()
