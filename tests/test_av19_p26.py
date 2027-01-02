"""AV19 HUD controls and AV20 frame telemetry: append-only ABI and legacy negotiation."""
import ctypes
import os
from pathlib import Path
import struct
import tempfile
import unittest

from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, HEALTH_SCHEMA_VERSION, create_app
from experiments.benchmark_av4 import unpack_packet
from experiments.eval_segmentation import fixture_detector
from test_av1 import video_fixture
from test_av12_p19 import P19Library


FIELDS = ("hud_trail_active", "hud_radar_active", "active_track_trail_len")


class P26BridgeTests(unittest.TestCase):
    def test_p26_preserves_p25_and_decodes_signed_tail_before_padding(self):
        self.assertTrue(issubclass(bridge.RtTelemetryP26, bridge.RtTelemetryP25))
        raw = bytearray(b"\xa5" * 2416)
        struct.pack_into("<Qiidiii", raw, 2376, 2**63 + 19, 2, 1, 1 / 7, 0, 1, 16)
        view = bridge.RtTelemetryP26.from_buffer(raw)
        self.assertEqual(view.av17_dict()["blur_suppressed_frames"], 2**63 + 19)
        self.assertEqual(view.av18_dict(), {"privacy_mask_mode": 2, "hud_style_mode": 1, "privacy_masked_ratio": 1 / 7})
        self.assertEqual(view.av19_dict(), dict(zip(FIELDS, (0, 1, 16))))
        self.assertEqual(bridge.RtTelemetryP26._fields_, [(key, ctypes.c_int32) for key in FIELDS])

    def test_p27_decodes_full_precision_axes_and_timings_after_p26_padding(self):
        self.assertTrue(issubclass(bridge.RtTelemetryP27, bridge.RtTelemetryP26))
        offsets = {"kalman_cov_rx": 2416, "kalman_cov_ry": 2424, "last_frame_infer_ms": 2432,
                   "last_frame_track_ms": 2440, "kalman_cov_angle_rad": 2448, "frame_infer_skipped": 2452}
        for name, offset in offsets.items():
            self.assertEqual(getattr(bridge.RtTelemetryP27, name).offset, offset, name)
        raw = bytearray(b"\xa5" * 2456)
        values = (12 + 1 / 3, 4 + 1 / 7, 0.0, 1 / 11, -0.375, True)
        struct.pack_into("<iii4xddddfi", raw, 2400, 1, 0, 13, *values)
        view = bridge.RtTelemetryP27.from_buffer(raw)
        self.assertEqual(view.av19_dict(), dict(zip(FIELDS, (1, 0, 13))))
        self.assertEqual(view.av20_dict(), dict(zip(offsets, values)))
        self.assertIs(view.av20_dict()["frame_infer_skipped"], True)

    def test_p26_dll_retains_hud_configuration_without_claiming_p27_measurements(self):
        fixture = P19Library()
        poll19 = fixture.lib.rt_engine_poll_latest_view_p19
        tail = fixture.lib.rt_engine_poll_latest_view.argtypes[2:]
        modes = [1, 1]

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(bridge.RtTelemetryP26), *tail)
        def poll26(handle, telemetry, *args):
            rc = poll19(handle, ctypes.cast(telemetry, ctypes.POINTER(bridge.RtTelemetryP19)), *args)
            telemetry.contents.hud_trail_active, telemetry.contents.hud_radar_active = modes
            return rc

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32)
        def configure26(handle, trail, radar):
            if trail >= 0:
                modes[0] = trail
            if radar >= 0:
                modes[1] = radar
            return bridge.RT_RC_OK

        fixture.lib.rt_engine_poll_latest_view_p26 = poll26
        fixture.lib.rt_engine_configure_p26 = configure26
        fixture.bound._bind()
        with fixture.create(hud_radar=False) as core:
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP26)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            self.assertEqual(core.av19_telemetry(), dict(zip(FIELDS, (1, 0, 0))))
            core.configure_p26(hud_trail=False)
            core.poll_latest_view()
            self.assertEqual(core.av19_telemetry(), dict(zip(FIELDS, (0, 0, 0))))
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                core.av20_telemetry()
            gateway = CompareEngine()
            gateway._ctx.native_engine = core
            health = gateway.health()
            for key in bridge.AV20_FIELDS + bridge.AV34_FIELDS:
                self.assertIsNone(health[key], key)

    def test_strict_validation_before_session_check_and_null_idle_health(self):
        fixture = P19Library()
        with TestClient(create_app()) as client:
            health = client.get("/api/health").json()
            self.assertEqual(health["schema_version"], HEALTH_SCHEMA_VERSION)
            for key in FIELDS + bridge.AV20_FIELDS:
                self.assertIsNone(health[key])
                self.assertEqual(client.post("/api/config", json={key: True}).status_code, 422)
            for key in ("hud_trail", "hud_radar", "safety_first"):
                for valid in (True, False, "on", "off"):
                    self.assertEqual(client.post("/api/config", json={key: valid}).status_code, 409)
                for value in (None, 0, 1, -1, 1.0, "1", "true", "OFF", " on", "off\0", "", [], {}):
                    with self.subTest(key=key, value=value):
                        patch = {key: value}
                        self.assertEqual(client.post("/api/config", json=patch).status_code, 422)
                        for factory in (fixture.create, CompareEngine, create_app):
                            with self.assertRaises(ValueError):
                                factory(**patch)
                duplicate = f'{{"{key}":false,"{key}":"on"}}'
                self.assertEqual(client.post("/api/config", content=duplicate).status_code, 422)

    def test_p25_dll_retains_visual_modes_but_rejects_mixed_overlay_patches_atomically(self):
        fixture = P19Library()
        poll19 = fixture.lib.rt_engine_poll_latest_view_p19
        tail = fixture.lib.rt_engine_poll_latest_view.argtypes[2:]
        modes = [0, 0]

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(bridge.RtTelemetryP25), *tail)
        def poll25(handle, telemetry, *args):
            rc = poll19(handle, ctypes.cast(telemetry, ctypes.POINTER(bridge.RtTelemetryP19)), *args)
            telemetry.contents.privacy_mask_mode, telemetry.contents.hud_style_mode = modes
            return rc

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32)
        def configure25(handle, privacy, hud):
            if privacy >= 0:
                modes[0] = privacy
            if hud >= 0:
                modes[1] = hud
            return bridge.RT_RC_OK

        fixture.lib.rt_engine_poll_latest_view_p25 = poll25
        fixture.lib.rt_engine_configure_p25 = configure25
        fixture.bound._bind()
        for options in ({"hud_trail": "off"}, {"hud_radar": False}, {"safety_first": False}):
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                fixture.create(**options)
        with fixture.create(hud_style="classic") as core, TestClient(create_app()) as client:
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP25)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            self.assertEqual(core.av18_telemetry()["hud_style_mode"], 1)
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                core.av19_telemetry()
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                core.configure_p26(hud_trail=True)
            gateway = CompareEngine()
            gateway._ctx.native_engine = core
            gateway._ctx.active_engine, gateway._ctx.state = "cpp", "running"
            client.app.state.active_engine = gateway
            before = dict(fixture.runtime)
            for key in ("hud_trail", "hud_radar", "safety_first"):
                patch = {key: "on", "privacy_mode": "off", "conf_threshold": 0.75}
                self.assertEqual(client.post("/api/config", json=patch).status_code, 501)
                self.assertEqual(fixture.runtime, before)
                self.assertEqual(modes, [0, 1])
            health = client.get("/api/health").json()
            self.assertEqual(health["schema_version"], HEALTH_SCHEMA_VERSION)
            for key in FIELDS + bridge.AV20_FIELDS:
                self.assertIsNone(health[key], key)


@unittest.skipUnless(os.name == "nt" and bridge.DEFAULT_DLL_PATH.is_file(), "Built Windows native DLL required")
class P26NativeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        directory = Path(temp.name)
        self.model, self.store = directory / "detector.onnx", directory / "cases.jsonl"
        fixture_detector(self.model)
        self.video = video_fixture(directory, 34)

    def engine(self, **options):
        return bridge.CppCoreEngine.create(self.model, 160, 120, ep="cpu", threads=1, gpu_preprocess="cpu",
            render_annotations=False, async_media=False, audio_source="off", stream_codec="mjpeg",
            phi_mask="off", case_store=self.store, **options)

    def test_p8_through_p41_poll_sentinels_and_prestart_overrides(self):
        with self.engine(privacy_mode="solid", hud_style="classic", hud_trail="off", hud_radar=True) as core:
            core.start(self.video)
            for version in range(8, 42):
                with self.subTest(version=version):
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    view_type = getattr(bridge, f"RtTelemetryP{version}")
                    poll = getattr(core._lib, f"rt_engine_poll_latest_view_p{version}")
                    # Guard even the largest view against a write past its tail.
                    raw = bytearray(b"\xa5" * (ctypes.sizeof(bridge.RtTelemetryP41) + 32))
                    view, frame = view_type.from_buffer(raw), bridge.RtFrameView()
                    result = poll(core._handle, ctypes.byref(view), None, 0, None, None, 0, None, ctypes.byref(frame))
                    self.assertEqual(result, bridge.RT_RC_NEW_FRAME)
                    self.assertEqual(view.frame_index, version - 8)
                    end = ctypes.sizeof(view_type)
                    self.assertEqual(raw[end:], b"\xa5" * (len(raw) - end))
                    if version >= 25:
                        self.assertEqual((view.privacy_mask_mode, view.hud_style_mode), (2, 1))
                    if version >= 26:
                        self.assertEqual(view.av19_dict(), dict(zip(FIELDS, (0, 1, 0))))
                    if version >= 27:
                        self.assertEqual(view.last_frame_infer_ms, view.last_infer_ms)
                        self.assertEqual(view.last_frame_track_ms, view.last_tracker_ms)

    def test_live_toggles_match_frame_packet_and_health_without_truncating_tracks(self):
        gateway = CompareEngine(case_store=self.store)
        with self.engine(burn_osd=True) as core, TestClient(create_app(case_store=self.store)) as client:
            core.start(self.video)
            gateway._ctx.native_engine = core
            gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
            client.app.state.active_engine = gateway
            self.assertIsInstance(core.telemetry(), bridge.RtTelemetryP27)
            for args in ((-2, 0), (0, 2)):
                self.assertEqual(core._lib.rt_engine_configure_p26(core._handle, *args), bridge.RT_RC_ERR_ARGUMENT)
            for patch in ({"hud_trail": False, "hud_radar": 0}, {"hud_trail": "off", "hud_style": "invalid"},
                          {"hud_radar": False, "abr_min_kbps": 100000}):
                self.assertEqual(client.post("/api/config", json=patch).status_code, 422)
            # Fill the bounded overlay history while preserving the longer tracker trail.
            for _ in range(22):
                self.assertEqual(core.step(), bridge.RT_RC_OK)
            updates = (({}, 1, 1), ({"hud_trail": False, "privacy_mode": "off"}, 0, 1),
                       ({"hud_radar": "off"}, 0, 0), ({"hud_trail": "on"}, 1, 0),
                       ({"hud_trail": "off", "hud_radar": True}, 0, 1), ({"hud_trail": True}, 1, 1))
            for index, (patch, trail, radar) in enumerate(updates, 21):
                if patch:
                    response = client.post("/api/config", json=patch)
                    self.assertEqual(response.status_code, 200, response.text)
                    payload = response.json()
                    self.assertEqual(payload["updated"], patch)
                    health = payload["health"]
                    self.assertEqual((health["hud_trail_active"], health["hud_radar_active"]), (trail, radar))
                    if not trail:
                        self.assertEqual(health["active_track_trail_len"], 0)
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                self.assertEqual(core.poll_latest_view().frame_index, index)
                primary = next(track for track in core.tracks() if track.id == core.telemetry().primary_track_id)
                self.assertGreater(primary.trail_count, 16)
                expected = core.av19_telemetry()
                self.assertEqual((expected["hud_trail_active"], expected["hud_radar_active"]), (trail, radar))
                length = expected["active_track_trail_len"]
                self.assertIn(length, range(1, 17) if trail else (0,))
                if not patch:
                    self.assertEqual(length, 16)
                packet = unpack_packet(gateway.get_snapshot()["packet"])[0]
                frame = core.av20_telemetry()
                self.assertAlmostEqual(frame["last_frame_infer_ms"], packet["telemetry"]["infer_ms"], delta=0.00051)
                self.assertAlmostEqual(frame["last_frame_track_ms"], packet["telemetry"]["tracker_ms"], delta=0.00051)
                for snapshot in (packet, core.health(), client.get("/api/health").json()):
                    self.assertEqual(snapshot["schema_version"], HEALTH_SCHEMA_VERSION)
                    self.assertIs(snapshot["frame_infer_skipped"], frame["frame_infer_skipped"])
                    for key, value in frame.items():
                        self.assertAlmostEqual(snapshot[key], value, places=5, msg=key)
                    for key, value in expected.items():
                        self.assertIs(type(snapshot[key]), int)
                        self.assertEqual(snapshot[key], value, key)


if __name__ == "__main__":
    unittest.main()
