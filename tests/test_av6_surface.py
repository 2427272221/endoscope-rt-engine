"""P13 ABI consumers, legacy negotiation, cockpit telemetry and offline downloads."""
import ctypes
import json
import shutil
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from test_av5_bridge import P12Library
import test_av4_web


METRICS = {
    "osd_simd_active": True, "abr_target_bitrate_kbps": 2400,
    "rtcp_fraction_lost": 0.125, "rtcp_jitter_ms": 7.25, "rtcp_rr_received": 3,
    "encode_queue_depth": 2, "encode_dropped_frames": 5, "async_encode_ms": 4.75,
}


class P13Library(P12Library):
    def __init__(self):
        super().__init__()
        previous_poll = self.lib.rt_engine_poll_latest_view_p12
        signature = ctypes.CFUNCTYPE(
            ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(bridge.RtTelemetryP13),
            *self.lib.rt_engine_poll_latest_view.argtypes[2:],
        )

        @signature
        def poll(handle, telemetry, *args):
            rc = previous_poll(handle, ctypes.cast(telemetry, ctypes.POINTER(bridge.RtTelemetryP12)), *args)
            for key, value in METRICS.items():
                setattr(telemetry.contents, key, value)
            return rc

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32)
        def configure(handle, simd, asynchronous, port):
            self.calls.append(("p13", handle, simd, asynchronous, port))
            return bridge.RT_RC_ERR_STATE if self.running else 0

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
        def step_async(handle):
            self.calls.append(("step_async", handle))
            return bridge.RT_RC_NEW_FRAME

        @ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
        def health(handle):
            self.health_buffer.value = json.dumps({
                "schema_version": 13, "state": self.state, "healthy": self.state != "error",
                "working_set_mb": 137.5, **METRICS,
                "rtcp": {"fraction_lost": 0.125, "jitter_ms": 7.25, "rr_received": 3},
            }).encode()
            return ctypes.addressof(self.health_buffer)

        self.lib.rt_engine_poll_latest_view_p13 = poll
        self.lib.rt_engine_configure_p13 = configure
        self.lib.rt_engine_step_async = step_async
        self.lib.rt_engine_get_health_json = health
        self.bound._bind()


class Av6BridgeTests(unittest.TestCase):
    def test_p13_exact_append_only_abi_and_prefix_roundtrip(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP12), 1080)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP13), 1136)
        expected = [
            ("osd_simd_active", ctypes.c_int32, 1080),
            ("abr_target_bitrate_kbps", ctypes.c_int32, 1084),
            ("rtcp_fraction_lost", ctypes.c_double, 1088),
            ("rtcp_jitter_ms", ctypes.c_double, 1096),
            ("rtcp_rr_received", ctypes.c_uint64, 1104),
            ("encode_queue_depth", ctypes.c_uint64, 1112),
            ("encode_dropped_frames", ctypes.c_uint64, 1120),
            ("async_encode_ms", ctypes.c_double, 1128),
        ]
        self.assertEqual(bridge.RtTelemetryP13._fields_, [(name, kind) for name, kind, _ in expected])
        for name, _, offset in expected:
            self.assertEqual(getattr(bridge.RtTelemetryP13, name).offset, offset, name)
        fixture = P13Library()
        with fixture.create(simd_enabled=False, async_media=False, rtcp_port=5005) as core:
            self.assertIn(("p13", 17, 0, 0, 5005), fixture.calls)
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP13)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            self.assertEqual(core.av6_telemetry(), METRICS)
            # Inherited P12 access must enumerate the P12 fields, not the P13 tail.
            self.assertEqual(core.av5_telemetry()["working_set_mb"], 137.5)
            self.assertEqual(core.av5_telemetry()["worker_queue_depth"], 2)
            self.assertNotIn("async_encode_ms", core.av5_telemetry())
            raw = ctypes.string_at(ctypes.addressof(core.telemetry()), 1080)
            prefix = bridge.RtTelemetryP12.from_buffer_copy(raw)
            self.assertEqual(prefix.rtp_bytes_sent, 4096)
            self.assertEqual(prefix.stream_encode_ms, 2.75)
            self.assertEqual(core.step_async(), bridge.RT_RC_NEW_FRAME)
            self.assertEqual(fixture.calls[-1], ("step_async", 17))
            fixture.lib.rt_engine_step.assert_not_called()
            core.step()
            fixture.lib.rt_engine_step.assert_called_once_with(17)
            fixture.running = True
            with self.assertRaisesRegex(bridge.CppCoreError, "stopped-only"):
                core.configure_p13()

    def test_p13_health_borrow_is_copied_and_legacy_p12_stays_usable(self):
        fixture = P13Library()
        with fixture.create() as core:
            first = core.health()
            fixture.state = "running"
            second = core.health()
            fixture.health_buffer.value = b"{}"
            self.assertEqual(first["state"], "idle")
            self.assertEqual(second["state"], "running")
            self.assertEqual(second["rtcp_rr_received"], 3)
            self.assertEqual(second["schema_version"], 13)
        legacy = P12Library()
        with legacy.create() as core:
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP12)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            self.assertEqual(core.health()["schema_version"], 12)
            for action in (core.configure_p13, core.av6_telemetry, core.step_async):
                with self.assertRaisesRegex(bridge.CppCoreError, "P13"):
                    action()
        for options in ({"simd_enabled": False}, {"async_media": False}, {"rtcp_port": 5005}):
            with self.subTest(options=options), self.assertRaisesRegex(bridge.CppCoreError, "P13"):
                legacy.create(**options)

    def test_config_validation_never_calls_native_on_invalid_input(self):
        fixture = P13Library()
        invalid = [{"simd_enabled": value} for value in (None, 0, 1, "off")]
        invalid += [{"async_media": value} for value in (None, 0, 1, "on")]
        invalid += [{"rtcp_port": value} for value in (-1, 65536, True, 5005.0, "5005", None)]
        with fixture.create() as core:
            before = len(fixture.calls)
            for options in invalid:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    core.configure_p13(**options)
                for factory in (CompareEngine, create_app):
                    with self.subTest(factory=factory, options=options), self.assertRaises(ValueError):
                        factory(**options)
            self.assertEqual(len(fixture.calls), before)
            core.configure_p13(rtcp_port=0)
            core.configure_p13(rtcp_port=65535)

    def test_gateway_health_preserves_live_p13_fields_and_unknown_is_null(self):
        engine = CompareEngine()
        engine._ctx.active_engine = "cpp"
        engine._ctx.state = "running"
        value = {"schema_version": 13, "state": "running", "healthy": True, **METRICS}
        engine._ctx.native_engine = Mock(health=Mock(side_effect=lambda: dict(value)))
        app = create_app(engine_factory=lambda: engine)
        app.state.active_engine = engine
        with TestClient(app) as client:
            health = client.get("/api/health").json()
            self.assertGreaterEqual(health["schema_version"], 16)
            for key, expected in METRICS.items():
                self.assertEqual(health[key], expected)
            value.update(rtcp_rr_received=4, encode_queue_depth=1)
            self.assertEqual(client.get("/api/health").json()["rtcp_rr_received"], 4)
            app.state.active_engine = None
            unknown = client.get("/api/health").json()
            self.assertFalse(unknown["available"])
            for key in METRICS:
                self.assertIsNone(unknown[key], key)


@unittest.skipUnless(shutil.which("node"), "Node required for browser consumer tests")
class Av6BrowserTests(unittest.TestCase):
    run_app = staticmethod(test_av4_web.Av4JavascriptTests.run_app)

    def test_received_frames_drive_feedback_async_queue_and_reset(self):
        self.run_app(r'''
rightView={update(){},reset(){}};clearTelemetry();
const data={osd_simd_active:1,abr_target_bitrate_kbps:2400,rtcp_fraction_lost:0.125,
 rtcp_jitter_ms:7.25,rtcp_rr_received:3,encode_queue_depth:2,encode_dropped_frames:5,async_encode_ms:4.75};
handleFrame({right:{...data,frame_index:0,e2e_latency_ms:12}});
assert.equal(dom.streamAbr.textContent,`2400 kbps / ${formatPct(12.5)}`);
assert.equal(dom.rtcpLink.textContent,'RR RECEIVED');assert.equal(dom.rtcpLink.dataset.level,'error');
assert.equal(dom.rtcpJitter.textContent,formatMs(7.25));assert.equal(dom.rtcpReports.textContent,'3');
assert.equal(dom.osdSimd.textContent,'SIMD ACTIVE');assert.equal(dom.encodeQueue.textContent,'2');
assert.equal(dom.encodeDropped.textContent,'5');assert.equal(dom.asyncEncode.textContent,formatMs(4.75));
assert.deepEqual(sessionTelemetry.at(-1).av6,{...data,osd_simd_active:true});
handleFrame({right:{...data,frame_index:1,e2e_latency_ms:13,rtcp_fraction_lost:0,encode_queue_depth:0,osd_simd_active:false}});
assert.equal(dom.rtcpLink.dataset.level,'good');assert.equal(dom.encodeQueue.textContent,'0');
assert.equal(dom.osdSimd.textContent,'SCALAR / INACTIVE');
handleFrame({right:{frame_index:2,e2e_latency_ms:14,rtcp_rr_received:0,rtcp_fraction_lost:0,rtcp_jitter_ms:0}});
assert.equal(dom.rtcpLink.textContent,'NO RR');assert.equal(dom.rtcpLink.dataset.level,'unavailable');
assert.equal(dom.streamAbr.textContent,'-- kbps / --');assert.equal(dom.rtcpJitter.textContent,'-- ms');
clearTelemetry();assert.equal(dom.rtcpLink.textContent,'UNAVAILABLE');assert.equal(dom.encodeQueue.textContent,'--');
''')

    def test_real_downloads_contain_all_p13_values_and_remain_offline(self):
        self.run_app(r'''
echartsSourceReady=Promise.resolve('');rightView={update(){},reset(){}};clearTelemetry();bindEvents();
const data={osd_simd_active:true,abr_target_bitrate_kbps:2400,rtcp_fraction_lost:0.125,
 rtcp_jitter_ms:7.25,rtcp_rr_received:3,encode_queue_depth:2,encode_dropped_frames:5,async_encode_ms:4.75};
handleFrame({right:{...data,frame_index:0,e2e_latency_ms:12}});
await dom.exportBtn.click();await dom.dicomSrBtn.click();
assert.deepEqual(downloads,['endoscope-summary.html','research-dicom-sr.json']);
const html=await blobs[0].text(),sr=JSON.parse(await blobs[1].text());
for(const text of ['ABR / RTCP / Async Media',`ABR target / receiver loss: 2400 kbps / ${formatPct(12.5)}`,
 'RTCP feedback: RR RECEIVED','Receiver reports: 3',`Jitter: ${formatMs(7.25)}`,
 'OSD composition: SIMD ACTIVE','Async encode queue: 2','Encode frames dropped: 5',
 `Async encode duration: ${formatMs(4.75)}`,'not proof of current connectivity',
 '<td>SIMD ACTIVE</td>','<th>RTCP feedback</th>'])assert.ok(html.includes(text),text);
assert.deepEqual(sr.NativeMedia,data);
const numeric=new Map();function walk(node){if(node.ValueType==='NUM')numeric.set(node.ConceptName,node);
 for(const child of node.ContentSequence||[])walk(child);}walk(sr);
assert.equal(numeric.get('ABR target bitrate').NumericValue,2400);
assert.equal(numeric.get('ABR target bitrate').Unit,'kbit/s');
assert.equal(numeric.get('RTCP receiver-reported loss').NumericValue,0.125);
assert.equal(numeric.get('RTCP interarrival jitter').Unit,'ms');
assert.equal(numeric.get('RTCP receiver reports').NumericValue,3);
assert.equal(numeric.get('Async encode queue depth').NumericValue,2);
assert.equal(numeric.get('Encode dropped frames').NumericValue,5);
assert.equal(numeric.get('Async encode duration').NumericValue,4.75);
assert.equal(numeric.get('OSD SIMD active').NumericValue,1);
assert.ok(html.includes("connect-src 'none'"));
assert.ok(!/<(?:script|link)[^>]+(?:src|href)=["']https?:/i.test(html));
''')

    def test_untrusted_metrics_are_missing_not_injected_or_fabricated(self):
        self.run_app(r'''
const unsafe={osd_simd_active:'PRIVATE',abr_target_bitrate_kbps:-1,rtcp_fraction_lost:1.01,
 rtcp_jitter_ms:NaN,rtcp_rr_received:2**54,encode_queue_depth:1.5,
 encode_dropped_frames:Infinity,async_encode_ms:'<script>PRIVATE</script>'};
assert.ok(Object.values(av6Snapshot(unsafe)).every(value=>value===null));
for(const data of [undefined,{},unsafe]){
 updateInspectorMetrics(data);assert.equal(dom.rtcpLink.textContent,'UNAVAILABLE');
 assert.equal(dom.streamAbr.textContent,'-- kbps / --');assert.equal(dom.encodeQueue.textContent,'--');
 const report=buildAv6Report(data);assert.ok(!report.includes('PRIVATE'));
 assert.ok(!report.includes('NaN'));assert.ok(!report.includes('Infinity'));
 const sr=buildDicomSr(data||{},[]);assert.ok(Object.values(sr.NativeMedia).every(value=>value===null));
}
''')


@unittest.skipUnless(bridge.DEFAULT_DLL_PATH.is_file(), "Built native rt_core required")
class Av6NativeSurfaceTests(unittest.TestCase):
    def test_production_p12_canary_p14_poll_packet_and_health(self):
        import tempfile
        from pathlib import Path
        import cv2
        import numpy as np
        from experiments.eval_segmentation import fixture_detector
        from experiments.benchmark_av4 import unpack_packet

        class LegacyBuffer(ctypes.Structure):
            _fields_ = [("telemetry", bridge.RtTelemetryP12), ("guard", ctypes.c_ubyte * 32)]

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model, video = directory / "fixture.onnx", directory / "clip.avi"
            fixture_detector(model)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 80))
            self.assertTrue(writer.isOpened())
            try:
                for shade in (40, 70):
                    writer.write(np.full((80, 96, 3), shade, dtype=np.uint8))
            finally:
                writer.release()
            with bridge.CppCoreEngine(model, 96, 80, ep="cpu", threads=1,
                                      stream_codec="mjpeg", audio_source="off",
                                      simd_enabled=False, async_media=False) as core:
                self.assertIsInstance(core.telemetry(), bridge.RtTelemetryP16)
                self.assertGreaterEqual(core.health()["schema_version"], 16)
                core.start(video)
                core.step()
                legacy, view = LegacyBuffer(), bridge.RtFrameView()
                legacy.guard[:] = [0xA5] * 32
                rc = core._lib.rt_engine_poll_latest_view_p12(
                    core._handle, ctypes.byref(legacy.telemetry), None, 0, None,
                    None, 0, None, ctypes.byref(view))
                self.assertEqual(rc, bridge.RT_RC_NEW_FRAME)
                self.assertEqual(bytes(legacy.guard), bytes([0xA5]) * 32)
                self.assertEqual(legacy.telemetry.frame_index, 0)
                header, payload, _ = unpack_packet(core.poll_latest_packet())
                self.assertGreater(len(payload), 4)
                self.assertEqual(header["frame_index"], 0)
                for key in METRICS:
                    self.assertIn(key, header["telemetry"])
                    self.assertIsInstance(header["telemetry"][key], (int, float, bool))
                core.step()
                self.assertEqual(core.poll_latest_view().frame_index, 1)
                self.assertFalse(core.av6_telemetry()["osd_simd_active"])
                health = core.health()
                self.assertGreaterEqual(health["schema_version"], 16)
                self.assertEqual(health["rtcp_rr_received"], 0)
                self.assertEqual(health["encode_queue_depth"], 0)
                self.assertIn("working_set_mb", health)
                self.assertIn("rtp", health)
                for key in METRICS:
                    self.assertIn(key, health)
                with self.assertRaises(bridge.CppCoreError):
                    core.configure_p13()
                core.stop()
                self.assertEqual(core.health()["state"], "stopped")


if __name__ == "__main__":
    unittest.main()
