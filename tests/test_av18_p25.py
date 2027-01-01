"""AV18 output modes: append-only telemetry, live updates and legacy negotiation."""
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
from engine.web_server import CompareEngine, HEALTH_SCHEMA_VERSION, create_app
from experiments.benchmark_av4 import unpack_packet
from experiments.eval_segmentation import fixture_detector
from test_av1 import video_fixture
from test_av12_p19 import P19Library


class P25BridgeTests(unittest.TestCase):
    def test_p8_to_p30_native_layout_and_prefix(self):
        sizes = (768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768,
                 1800, 1824, 2032, 2272, 2296, 2328, 2360, 2384, 2400, 2416, 2456, 2488, 2528, 2560)
        first_fields = ("demuxer_backend", "stream_codec_label", "audio_backend_label", "clock_domain",
                        "working_set_mb", "osd_simd_active", "rtsp_active_sessions", "rtsp_tcp_sessions",
                        "avc_codec_string", "hls_active_segments", "srtp_active", "srtcp_protected_packets",
                        "latency_ms", "infer_skipped_frames", "queue_wait_p50_ms", "glare_ratio",
                        "fused_frontend_active", "privacy_mask_mode", "hud_trail_active", "kalman_cov_rx",
                        "sweep_depth_mm", "hotpath_alloc_count", "clinical_interlock_active")
        previous = 648
        for version, (size, first) in enumerate(zip(sizes, first_fields, strict=True), 8):
            view = getattr(bridge, f"RtTelemetryP{version}")
            self.assertEqual(ctypes.sizeof(view), size, version)
            self.assertEqual(getattr(view, first).offset, previous, first)
            self.assertEqual(view.glare_ratio.offset, 124 if version < 23 else 2328, version)
            previous = size
        self.assertTrue(issubclass(bridge.RtTelemetryP25, bridge.RtTelemetryP24))
        raw = bytearray(2400)
        struct.pack_into("<Qiid", raw, 2376, 2**63 + 7, 2, 1, 1 / 7)
        view = bridge.RtTelemetryP25.from_buffer(raw)
        self.assertEqual(view.av17_dict()["blur_suppressed_frames"], 2**63 + 7)
        self.assertEqual(view.av18_dict(), {"privacy_mask_mode": 2, "hud_style_mode": 1,
                                            "privacy_masked_ratio": 1 / 7})

    def test_p24_fallback_does_not_claim_modes_or_apply_partial_updates(self):
        fixture = P19Library()
        poll19 = fixture.lib.rt_engine_poll_latest_view_p19
        tail = fixture.lib.rt_engine_poll_latest_view.argtypes[2:]

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(bridge.RtTelemetryP24), *tail)
        def poll24(handle, telemetry, *args):
            rc = poll19(handle, ctypes.cast(telemetry, ctypes.POINTER(bridge.RtTelemetryP19)), *args)
            telemetry.contents.blur_suppressed_frames = 7
            return rc

        fixture.lib.rt_engine_poll_latest_view_p24 = poll24
        fixture.bound._bind()
        for options in ({"privacy_mode": "frosted"}, {"hud_style": "classic"}):
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                fixture.create(**options)
        gateway = CompareEngine()
        with fixture.create() as core, TestClient(create_app()) as client:
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP24)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            self.assertEqual(core.av17_telemetry()["blur_suppressed_frames"], 7)
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                core.av18_telemetry()
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                core.configure_p25(hud_style="precision")
            gateway._ctx.native_engine = core
            gateway._ctx.active_engine, gateway._ctx.state = "cpp", "running"
            client.app.state.active_engine = gateway
            before = dict(fixture.runtime)
            for patch in ({"privacy_mode": "vignette"}, {"hud_style": "classic"}):
                reply = client.post("/api/config", json={**patch, "conf_threshold": 0.75, "enhance_vascular": "on"})
                self.assertEqual(reply.status_code, 501, reply.text)
                self.assertEqual(fixture.runtime, before)
                self.assertEqual(fixture.enhancement_mode, b"auto")
            health = client.get("/api/health").json()
            self.assertEqual(health["schema_version"], HEALTH_SCHEMA_VERSION)
            for field in ("privacy_mask_mode", "hud_style_mode", "privacy_masked_ratio"):
                self.assertIsNone(health[field])

    def test_names_only_and_validation_precedes_session_check(self):
        fixture = P19Library()
        with TestClient(create_app()) as client:
            for field, valid in (("privacy_mode", "off"), ("hud_style", "precision")):
                self.assertEqual(client.post("/api/config", json={field: valid}).status_code, 409)
                for value in (None, True, False, 0, -1, 1.0, "0", "", " off", "CLASSIC", "solid\0", [], {}):
                    with self.subTest(field=field, value=value):
                        patch = {field: value}
                        reply = client.post("/api/config", json={**patch, "burn_osd": True})
                        self.assertEqual(reply.status_code, 422, reply.text)
                        for factory in (fixture.create, CompareEngine, create_app):
                            with self.assertRaises(ValueError):
                                factory(**patch)
            for raw in (b'{"hud_style":"classic","hud_style":"precision"}',
                        b'{"privacy_mode":"off","privacy_mode":"solid"}',
                        b'{"privacy_mode":"classic"}', b'{"hud_style":"vignette"}',
                        b'{"privacy_mask_mode":3}', b'{"hud_style_mode":1}'):
                self.assertEqual(client.post("/api/config", content=raw).status_code, 422)


@unittest.skipUnless(os.name == "nt" and bridge.DEFAULT_DLL_PATH.is_file(), "Built Windows native DLL required")
class P25NativeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        directory = Path(temp.name)
        self.model, self.store = directory / "detector.onnx", directory / "cases.jsonl"
        fixture_detector(self.model)
        self.video = video_fixture(directory, 8)

    def engine(self, **options):
        return bridge.CppCoreEngine.create(self.model, 160, 120, ep="cpu", threads=1, gpu_preprocess="cpu",
            render_annotations=False, async_media=False, audio_source="off", stream_codec="mjpeg",
            phi_mask="off", case_store=self.store, **options)

    def test_prestart_selection_and_p24_poll_canary(self):
        class Guarded(ctypes.Structure):
            _fields_ = [("prefix", bridge.RtTelemetryP24), ("guard", ctypes.c_ubyte * 32)]

        with self.engine(privacy_mode="frosted", hud_style="classic") as core:
            core.start(self.video)
            self.assertEqual(core.step(), bridge.RT_RC_OK)
            old, frame = Guarded(), bridge.RtFrameView()
            old.guard[:] = [0xA5] * 32
            rc = core._lib.rt_engine_poll_latest_view_p24(core._handle, ctypes.byref(old.prefix),
                None, 0, None, None, 0, None, ctypes.byref(frame))
            self.assertEqual(rc, bridge.RT_RC_NEW_FRAME)
            self.assertEqual(old.prefix.frame_index, 0)
            self.assertTrue(old.prefix.fused_frontend_active)
            self.assertEqual(bytes(old.guard), b"\xa5" * 32)
            health = core.health()
            self.assertEqual((health["privacy_mask_mode"], health["hud_style_mode"]), (1, 1))
            self.assertGreater(health["privacy_masked_ratio"], 0)

    def test_live_switches_change_output_and_match_frame_packet_and_health(self):
        gateway = CompareEngine(case_store=self.store)
        with self.engine() as core, TestClient(create_app(case_store=self.store)) as client:
            core.start(self.video)
            gateway._ctx.native_engine = core
            gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
            client.app.state.active_engine = gateway
            self.assertIsInstance(core.telemetry(), bridge.RtTelemetryP25)
            updates = (({}, 0, 0), ({"privacy_mode": "frosted", "hud_style": "classic"}, 1, 1),
                       ({"privacy_mode": "solid", "conf_threshold": 0.375}, 2, 1),
                       ({"hud_style": "precision"}, 2, 0), ({"privacy_mode": "off"}, 3, 0),
                       ({"privacy_mode": "vignette"}, 0, 0))
            for index, (patch, privacy, hud) in enumerate(updates):
                if patch:
                    reply = client.post("/api/config", json=patch)
                    self.assertEqual(reply.status_code, 200, reply.text)
                    self.assertEqual(reply.json()["updated"], patch)
                self.assertEqual(core.step(), bridge.RT_RC_OK)
                self.assertEqual(core.poll_latest_view().frame_index, index)
                self.assertEqual(core.telemetry().phi_masked_regions, 0)
                view = core.av18_telemetry()
                self.assertEqual((view["privacy_mask_mode"], view["hud_style_mode"]), (privacy, hud))
                ratio = view["privacy_masked_ratio"]
                if privacy == 3:
                    self.assertEqual(ratio, 0.0)
                else:
                    self.assertTrue(0.0 < ratio < 1.0, ratio)
                packet, jpeg, _ = unpack_packet(gateway.get_snapshot()["packet"])
                if privacy in (2, 3):
                    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                    corner = image[:8, :16].mean()
                    if privacy == 2:
                        self.assertLess(corner, 15)
                    else:
                        self.assertGreater(corner, 60)
                native, health = core.health(), client.get("/api/health").json()
                for snapshot in (native, health):
                    self.assertEqual(snapshot["schema_version"], HEALTH_SCHEMA_VERSION)
                for snapshot in (packet, native, health):
                    self.assertIs(type(snapshot["privacy_mask_mode"]), int)
                    self.assertIs(type(snapshot["hud_style_mode"]), int)
                    self.assertEqual((snapshot["privacy_mask_mode"], snapshot["hud_style_mode"]), (privacy, hud))
                    self.assertAlmostEqual(snapshot["privacy_masked_ratio"], ratio, places=5)
            for invalid in ({"privacy_mode": "solid", "hud_style": "invalid", "conf_threshold": 0.5},
                            {"privacy_mode": "off", "abr_min_kbps": 100000}):
                reply = client.post("/api/config", json=invalid)
                self.assertEqual(reply.status_code, 422, reply.text)
                health = core.health()
                self.assertEqual((health["privacy_mask_mode"], health["hud_style_mode"]), (0, 0))
                self.assertEqual(health["active_conf_threshold"], 0.375)


if __name__ == "__main__":
    unittest.main()
