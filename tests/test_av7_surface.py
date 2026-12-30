"""P14 ctypes negotiation, legacy health and offline cockpit reports."""
import ctypes
import json
import shutil
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from test_av6_surface import P13Library, METRICS as P13_METRICS
import test_av4_web


METRICS = {
    "rtsp_active_sessions": 2, "rtsp_port": 8554,
    "yuv_simd_active": True, "aux_stream_active": True,
    "log_dropped_entries": 5, "log_queue_depth": 2, "log_queue_high_water": 8,
}
CONFIG = {"rtsp_port": 8554, "yuv_simd": True,
          "aux_video": Path("auxiliary.avi"), "log_file": Path("diagnostic.log")}


class P14Library(P13Library):
    def __init__(self):
        super().__init__()
        self.configuration = (0, True, b"", b"")
        previous_poll = self.lib.rt_engine_poll_latest_view_p13
        signature = ctypes.CFUNCTYPE(
            ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(bridge.RtTelemetryP14),
            *self.lib.rt_engine_poll_latest_view.argtypes[2:],
        )

        @signature
        def poll(handle, telemetry, *args):
            rc = previous_poll(handle, ctypes.cast(telemetry, ctypes.POINTER(bridge.RtTelemetryP13)), *args)
            for key, value in self.metrics().items():
                setattr(telemetry.contents, key, value)
            return rc

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
                          ctypes.c_char_p, ctypes.c_char_p)
        def configure(handle, port, simd, auxiliary, log):
            self.calls.append(("p14", handle, port, simd, auxiliary, log))
            if self.running:
                return bridge.RT_RC_ERR_STATE
            self.configuration = (port, bool(simd), auxiliary, log)
            return 0

        @ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
        def health(handle):
            self.health_buffer.value = json.dumps({
                "schema_version": 14, "state": self.state, "healthy": self.state != "error",
                "working_set_mb": 137.5, **P13_METRICS, **self.metrics(),
            }).encode()
            return ctypes.addressof(self.health_buffer)

        self.lib.rt_engine_poll_latest_view_p14 = poll
        self.lib.rt_engine_configure_p14 = configure
        self.lib.rt_engine_get_health_json = health
        self.lib.rt_engine_ep_device_label = Mock(return_value=b"CPU")
        self.lib.rt_engine_set_optical_modality_mode = Mock(return_value=0)
        self.lib.rt_engine_configure_media = Mock(return_value=0)
        self.lib.rt_engine_configure_p7 = Mock(return_value=0)
        self.lib.rt_engine_export_dicom_sc = Mock(return_value=bridge.RT_RC_ERR_STATE)
        self.bound._bind()

    def metrics(self):
        port, simd, auxiliary, _ = self.configuration
        return {**METRICS, "rtsp_port": port, "rtsp_active_sessions": 2 if port else 0,
                "yuv_simd_active": simd, "aux_stream_active": bool(auxiliary)}


class Av7BridgeTests(unittest.TestCase):
    def test_p14_append_only_layout_real_ctypes_poll_and_legacy_prefixes(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP13), 1136)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP14), 1176)
        expected = [
            ("rtsp_active_sessions", ctypes.c_int32, 1136),
            ("rtsp_port", ctypes.c_int32, 1140),
            ("yuv_simd_active", ctypes.c_int32, 1144),
            ("aux_stream_active", ctypes.c_int32, 1148),
            ("log_dropped_entries", ctypes.c_uint64, 1152),
            ("log_queue_depth", ctypes.c_uint64, 1160),
            ("log_queue_high_water", ctypes.c_uint64, 1168),
        ]
        self.assertEqual(bridge.RtTelemetryP14._fields_, [(name, kind) for name, kind, _ in expected])
        for name, _, offset in expected:
            self.assertEqual(getattr(bridge.RtTelemetryP14, name).offset, offset, name)
        fixture = P14Library()
        with fixture.create(**CONFIG) as core:
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP14)
            self.assertIn(("p14", 17, 8554, 1, b"auxiliary.avi", b"diagnostic.log"), fixture.calls)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            self.assertEqual(core.av7_telemetry(), METRICS)
            self.assertEqual(core.av6_telemetry(), P13_METRICS)
            self.assertEqual(core.av5_telemetry()["rtp_bytes_sent"], 4096)
            prefix = bridge.RtTelemetryP13.from_buffer_copy(bytes(core.telemetry())[:1136])
            self.assertEqual(prefix.av6_dict(), P13_METRICS)
            self.assertEqual(prefix.frame_index, 21)
            self.assertEqual(core.health()["rtsp_port"], 8554)
            # P14-only counters must not truncate to 32 bits or leak into P13 dictionaries.
            core.telemetry().log_dropped_entries = 2**40 + 3
            self.assertEqual(core.av7_telemetry()["log_dropped_entries"], 2**40 + 3)
            self.assertNotIn("log_dropped_entries", core.av6_telemetry())
            fixture.running = True
            with self.assertRaisesRegex(bridge.CppCoreError, "stopped-only"):
                core.configure_p14()
        with self.assertRaisesRegex(bridge.CppCoreError, "destroyed"):
            core.configure_p14()

    def test_p13_remains_usable_but_explicit_p14_features_never_silently_fall_back(self):
        legacy = P13Library()
        with legacy.create() as core:
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP13)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            self.assertEqual(core.av6_telemetry(), P13_METRICS)
            self.assertEqual(core.health()["schema_version"], 13)
            for action in (core.configure_p14, core.av7_telemetry):
                with self.assertRaisesRegex(bridge.CppCoreError, "P14"):
                    action()
        for options in ({"rtsp_port": 8554}, {"yuv_simd": False},
                        {"aux_video": Path("auxiliary.avi")}, {"log_file": Path("diagnostic.log")}):
            with self.subTest(options=options), self.assertRaisesRegex(bridge.CppCoreError, "P14"):
                legacy.create(**options)

    def test_configuration_validation_precedes_native_calls_and_accepts_boundaries(self):
        fixture = P14Library()
        invalid = [{"rtsp_port": value} for value in (-1, 65536, True, 8554.0, "8554", None)]
        invalid += [{"yuv_simd": value} for value in (None, 0, 1, "off")]
        invalid += [{key: value} for key in ("aux_video", "log_file")
                    for value in (None, 12, b"local", "bad\x00path")]
        with fixture.create() as core:
            before = len(fixture.calls)
            created = fixture.lib.rt_engine_create.call_count
            for options in invalid:
                with self.subTest(options=options), self.assertRaises(ValueError):
                    core.configure_p14(**options)
                with self.subTest(options=options), self.assertRaises(ValueError):
                    fixture.create(**options)
                for factory in (CompareEngine, create_app):
                    with self.subTest(factory=factory, options=options), self.assertRaises(ValueError):
                        factory(**options)
            self.assertEqual(len(fixture.calls), before)
            self.assertEqual(fixture.lib.rt_engine_create.call_count, created)
            core.configure_p14(rtsp_port=65535, yuv_simd=False)
            self.assertEqual(fixture.configuration, (65535, False, b"", b""))
            core.configure_p14(rtsp_port=0)
            self.assertEqual(fixture.configuration, (0, True, b"", b""))


class Av7GatewayTests(unittest.TestCase):
    def test_live_health_legacy_nulls_and_cached_final_measurements(self):
        engine = CompareEngine()
        ctx = engine._ctx
        ctx.state, ctx.active_engine = "running", "cpp"
        value = {"schema_version": 14, "state": "running", "healthy": True,
                 "working_set_mb": 137.5, **P13_METRICS, **METRICS}
        ctx.native_engine = Mock(health=Mock(side_effect=lambda: dict(value)))
        app = create_app(engine_factory=lambda: engine)
        app.state.active_engine = engine
        with TestClient(app) as client:
            first = client.get("/api/health")
            self.assertEqual(first.headers["cache-control"], "no-store")
            self.assertGreaterEqual(first.json()["schema_version"], 16)
            for key, expected in {**P13_METRICS, **METRICS}.items():
                self.assertEqual(first.json()[key], expected, key)
            value.update(rtsp_active_sessions=1, log_dropped_entries=6)
            self.assertEqual(client.get("/api/health").json()["rtsp_active_sessions"], 1)
            self.assertEqual(client.get("/api/health").json()["log_dropped_entries"], 6)
            self.assertEqual(first.json()["rtsp_active_sessions"], 2)
            value.update(state="ended")
            final = client.get("/api/health").json()
            ctx.native_engine = None
            self.assertEqual(client.get("/api/health").json(), final)
            # Legacy native health remains available without fabricating P14 measurements.
            ctx.native_engine = Mock(health=Mock(return_value={
                "schema_version": 13, "state": "running", "healthy": True, **P13_METRICS}))
            legacy = client.get("/api/health").json()
            self.assertGreaterEqual(legacy["schema_version"], 16)
            self.assertTrue(legacy["available"])
            self.assertEqual(legacy["rtcp_rr_received"], 3)
            for key in METRICS:
                self.assertIsNone(legacy[key], key)
            app.state.active_engine = None
            unknown = client.get("/api/health").json()
            self.assertGreaterEqual(unknown["schema_version"], 16)
            self.assertFalse(unknown["available"])
            for key in METRICS:
                self.assertIsNone(unknown[key], key)
            ctx.native_engine, ctx.health_snapshot, ctx.active_engine = None, None, "python"
            app.state.active_engine = engine
            python = client.get("/api/health").json()
            self.assertGreaterEqual(python["schema_version"], 16)
            self.assertFalse(python["native"])
            for key in METRICS:
                self.assertIsNone(python[key], key)

    def test_gateway_bootstrap_configures_actual_p14_bridge_before_start(self):
        fixture = P14Library()
        engine = CompareEngine(right_only=True, **CONFIG)
        ctx = engine._ctx
        ctx.video_path, ctx.model_precision = Path("fixture.avi"), "fp32"
        with patch.object(bridge, "_get_library", return_value=fixture.bound), \
                patch("engine.web_server.probe_video", return_value=(25, 2, 1, 3)), \
                patch("engine.web_server.cpp_core_available", return_value=True):
            engine._bootstrap(ctx)
        try:
            self.assertEqual(ctx.state, "running", ctx.error)
            self.assertEqual(ctx.native_engine.poll_latest_view().frame_index, 21)
            self.assertEqual(ctx.native_engine.av7_telemetry(), METRICS)
            self.assertEqual(engine.health()["rtsp_port"], 8554)
            self.assertTrue(engine.health()["aux_stream_active"])
            self.assertEqual(fixture.configuration[3], b"diagnostic.log")
        finally:
            engine.stop()


@unittest.skipUnless(shutil.which("node"), "Node required for browser consumer tests")
class Av7BrowserTests(unittest.TestCase):
    run_app = staticmethod(test_av4_web.Av4JavascriptTests.run_app)

    def test_received_frames_drive_rtsp_auxiliary_and_log_diagnostics_and_clear(self):
        self.run_app(r'''
rightView={update(){},reset(){}};clearTelemetry();
const data={rtsp_active_sessions:2,rtsp_port:8554,yuv_simd_active:1,aux_stream_active:1,
 log_dropped_entries:5,log_queue_depth:2,log_queue_high_water:8};
handleFrame({right:{...data,frame_index:0,e2e_latency_ms:12}});
assert.equal(dom.rtspState.textContent,'RTSP :8554 (2 clients)');assert.equal(dom.rtspSessions.textContent,'2');
assert.equal(dom.yuvSimd.textContent,'SIMD ACTIVE');assert.equal(dom.auxStream.textContent,'AUX ACTIVE');
assert.equal(dom.logDropped.textContent,'5');assert.equal(dom.logDropped.dataset.level,'warn');
assert.equal(dom.logQueue.textContent,'2 / 8');
assert.deepEqual(sessionTelemetry.at(-1).av7,{...data,yuv_simd_active:true,aux_stream_active:true});
handleFrame({right:{...data,frame_index:1,e2e_latency_ms:13,rtsp_port:0,rtsp_active_sessions:0,
 yuv_simd_active:false,aux_stream_active:false,log_dropped_entries:0,log_queue_depth:0}});
assert.equal(dom.rtspState.textContent,'RTSP OFF');assert.equal(dom.rtspSessions.textContent,'0');
assert.equal(dom.yuvSimd.textContent,'SCALAR / INACTIVE');assert.equal(dom.auxStream.textContent,'AUX OFF / INACTIVE');
assert.equal(dom.logDropped.textContent,'0');assert.equal(dom.logDropped.dataset.level,'good');
assert.equal(dom.logQueue.textContent,'0 / 8');
handleFrame({right:{frame_index:2,e2e_latency_ms:14}});
assert.equal(dom.rtspState.textContent,'UNAVAILABLE');assert.equal(dom.auxStream.textContent,'--');
assert.equal(dom.logQueue.textContent,'-- / --');
clearTelemetry();assert.equal(dom.rtspState.textContent,'UNAVAILABLE');
assert.equal(dom.logDropped.textContent,'--');assert.equal(dom.logDropped.dataset.level,'unavailable');
''')

    def test_actual_offline_html_and_sr_downloads_include_all_p14_measurements(self):
        self.run_app(r'''
echartsSourceReady=Promise.resolve('');rightView={update(){},reset(){}};clearTelemetry();bindEvents();
let requests=0;globalThis.fetch=()=>{requests++;throw new Error('Report must not fetch');};
const data={rtsp_active_sessions:2,rtsp_port:8554,yuv_simd_active:true,aux_stream_active:true,
 log_dropped_entries:5,log_queue_depth:2,log_queue_high_water:8};
handleFrame({right:{...data,frame_index:0,e2e_latency_ms:12,rtsp_active_sessions:1,log_queue_depth:1}});
handleFrame({right:{...data,frame_index:1,e2e_latency_ms:14,
 aux_video:'PRIVATE_AUX_PATH',log_file:'PRIVATE_LOG_PATH'}});
await dom.exportBtn.click();await dom.dicomSrBtn.click();
assert.deepEqual(downloads,['endoscope-summary.html','research-dicom-sr.json']);
const html=await blobs[0].text(),text=await blobs[1].text(),sr=JSON.parse(text);
assert.deepEqual(sr.NativeDiagnostics,data);
for(const value of ['RTSP / Auxiliary Video / Log Diagnostics','RTSP :8554 (2 clients)',
 'RTSP active sessions: 2','YUV conversion: SIMD ACTIVE','Auxiliary video: AUX ACTIVE',
 'Log entries dropped: 5','Log queue: 2 / 8','<td>RTSP :8554 (1 clients)</td>',
 '<td>1 / 8</td>','<th>RTSP active sessions</th>','<th>Log queue current / high-water</th>',
 'independent of browser WebSocket delivery','not a live connectivity check'])assert.ok(html.includes(value),value);
const numeric=new Map();function walk(node){if(node.ValueType==='NUM')numeric.set(node.ConceptName,node);
 for(const child of node.ContentSequence||[])walk(child);}walk(sr);
for(const [name,value] of [['RTSP server port',8554],['RTSP active sessions',2],['YUV SIMD active',1],
 ['Auxiliary stream active',1],['Log dropped entries',5],['Log queue depth',2],['Log queue high-water',8]]){
 assert.equal(numeric.get(name).NumericValue,value,name);assert.equal(numeric.get(name).Unit,'1');}
assert.ok(html.includes("connect-src 'none'"));assert.equal(requests,0);
assert.ok(!/<(?:script|link)[^>]+(?:src|href)=["']https?:/i.test(html));
for(const value of ['PRIVATE_AUX_PATH','PRIVATE_LOG_PATH']){
 assert.ok(!html.includes(value));assert.ok(!text.includes(value));}
''')

    def test_missing_unsafe_and_legacy_values_stay_null_not_injected_or_zero(self):
        self.run_app(r'''
const unsafe={rtsp_active_sessions:2**31,rtsp_port:65536,yuv_simd_active:'PRIVATE',aux_stream_active:'on',
 log_dropped_entries:2**54,log_queue_depth:1.5,log_queue_high_water:Infinity};
for(const source of [undefined,{},unsafe]){
 assert.ok(Object.values(av7Snapshot(source)).every(value=>value===null));
 updateInspectorMetrics(source);assert.equal(dom.rtspState.textContent,'UNAVAILABLE');
 assert.equal(dom.logDropped.textContent,'--');assert.equal(dom.logQueue.textContent,'-- / --');
 const html=buildAv7Report(source);assert.ok(html.includes('Log entries dropped: --'));
 for(const invalid of ['PRIVATE','NaN','Infinity','RTSP OFF'])assert.ok(!html.includes(invalid));
 const sr=buildDicomSr(source||{},[]);assert.ok(Object.values(sr.NativeDiagnostics).every(value=>value===null));
}
for(const value of [-1,1.5,'8554',true,null])assert.equal(av7Snapshot({rtsp_port:value}).rtsp_port,null);
assert.equal(av7Snapshot({rtsp_port:65535}).rtsp_port,65535);
assert.equal(av7Snapshot({log_dropped_entries:Number.MAX_SAFE_INTEGER}).log_dropped_entries,Number.MAX_SAFE_INTEGER);
''')


@unittest.skipUnless(bridge.DEFAULT_DLL_PATH.is_file(), "Built native rt_core required")
class Av7NativeIntegrationTests(unittest.TestCase):
    def test_native_rtsp_auxiliary_log_drain_and_legacy_canaries(self):
        import cv2
        import numpy as np
        from experiments.benchmark_av4 import unpack_packet
        from experiments.eval_segmentation import fixture_detector

        auxiliary = bridge.PROJECT_ROOT / "data" / "test_videos" / "102.mp4"
        if not auxiliary.is_file():
            self.skipTest("Local 102.mp4 auxiliary fixture required")

        class P12Buffer(ctypes.Structure):
            _fields_ = [("telemetry", bridge.RtTelemetryP12), ("guard", ctypes.c_ubyte * 32)]

        class P13Buffer(ctypes.Structure):
            _fields_ = [("telemetry", bridge.RtTelemetryP13), ("guard", ctypes.c_ubyte * 32)]

        with tempfile.TemporaryDirectory(prefix="av7_native_") as temporary:
            directory = Path(temporary)
            model, source = directory / "fixture.onnx", directory / "source.avi"
            log_file = directory / "diagnostic.jsonl"
            fixture_detector(model)
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 80))
            self.assertTrue(writer.isOpened())
            try:
                for index in range(10):
                    writer.write(np.full((80, 96, 3), 40 + index * 10, dtype=np.uint8))
            finally:
                writer.release()
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reservation:
                reservation.bind(("127.0.0.1", 0))
                port = reservation.getsockname()[1]

            with bridge.CppCoreEngine(
                model, 96, 80, ep="cpu", threads=1, render_annotations=False,
                stream_codec="mjpeg", audio_source="off", async_media=False,
                rtsp_port=port, yuv_simd=True, aux_video=auxiliary, log_file=log_file,
            ) as core:
                self.assertIsInstance(core.telemetry(), bridge.RtTelemetryP16)
                core.start(source)
                auxiliary_seen, p14_frames, published = False, 0, 0
                for index in range(10):
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    published += 1
                    # Legacy entry points share a view cursor, so exercise each
                    # on its own frame before using the latest negotiated poll.
                    if index < 2:
                        buffer_type, function = (
                            (P12Buffer, core._lib.rt_engine_poll_latest_view_p12)
                            if index == 0 else (P13Buffer, core._lib.rt_engine_poll_latest_view_p13)
                        )
                        legacy, view = buffer_type(), bridge.RtFrameView()
                        legacy.guard[:] = [0xA5] * 32
                        result = function(
                            core._handle, ctypes.byref(legacy.telemetry), None, 0, None,
                            None, 0, None, ctypes.byref(view))
                        self.assertEqual(result, bridge.RT_RC_NEW_FRAME)
                        self.assertEqual(bytes(legacy.guard), bytes([0xA5]) * 32)
                        self.assertEqual(legacy.telemetry.frame_index, index)
                        self.assertEqual((view.stride_bytes, view.size_bytes), (96 * 3, 96 * 80 * 3))
                    else:
                        frame = core.poll_latest_view()
                        self.assertIsNotNone(frame)
                        self.assertEqual(frame.frame_index, index)
                        self.assertEqual(core.av7_telemetry()["rtsp_port"], port)
                        p14_frames += 1

                    packet = core.poll_latest_packet()
                    self.assertIsNotNone(packet)
                    header, video, audio = unpack_packet(packet)
                    self.assertEqual(bytes(packet[:4]), b"RTFR")
                    self.assertGreater(len(video), 4)
                    self.assertEqual(len(audio), 0)
                    self.assertEqual(header["frame_index"], index)
                    telemetry, health = header["telemetry"], core.health()
                    self.assertGreaterEqual(health["schema_version"], 16)
                    self.assertEqual(health["state"], "paused")
                    for snapshot in (telemetry, health):
                        self.assertEqual(snapshot["rtsp_port"], port)
                        self.assertEqual(snapshot["rtsp_active_sessions"], 0)
                        for name in ("yuv_simd_active", "aux_stream_active"):
                            self.assertIsInstance(snapshot[name], bool, name)
                        for name in ("log_dropped_entries", "log_queue_depth", "log_queue_high_water"):
                            self.assertIsInstance(snapshot[name], int, name)
                            self.assertGreaterEqual(snapshot[name], 0, name)
                        self.assertEqual(snapshot["log_dropped_entries"], 0)
                    auxiliary_seen |= telemetry["aux_stream_active"] and health["aux_stream_active"]
                    if p14_frames >= 3 and auxiliary_seen:
                        break

                self.assertGreaterEqual(p14_frames, 3)
                self.assertTrue(auxiliary_seen, "Auxiliary video never reached packet and health telemetry")
                with self.assertRaises(bridge.CppCoreError):
                    core.configure_p14()
                core.stop()
                stopped = core.health()
                self.assertEqual(stopped["state"], "stopped")
                self.assertFalse(stopped["aux_stream_active"])
                self.assertEqual(stopped["log_queue_depth"], 0)
                self.assertEqual(stopped["log_dropped_entries"], 0)
                self.assertGreaterEqual(stopped["log_queue_high_water"], 1)
                # stop() is the drain barrier: inspect real persisted JSONL,
                # without sleeps, mocks, or dependence on a background watcher.
                records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
                events = [record["event"] for record in records]
                self.assertEqual(events[0], "engine_start")
                self.assertEqual(events[-1], "engine_stop")
                self.assertEqual(events.count("frame_published"), published)
                for record in records:
                    self.assertEqual(record["level"], "info")
                    self.assertIsInstance(record["time_us"], int)
                    self.assertGreater(record["time_us"], 0)


if __name__ == "__main__":
    unittest.main()
