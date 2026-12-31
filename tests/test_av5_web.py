"""AV5 live health and actual browser/report telemetry consumers; no native build required."""
import shutil
import unittest
from unittest.mock import Mock

from fastapi.testclient import TestClient

from engine.cpp_bridge import CppCoreError
from engine.web_server import CompareEngine, create_app
import test_av4_web
from test_web_server import FakeEngine


def native_health(state="running", working_set_mb=144.5):
    return {
        "schema_version": 12, "state": state, "healthy": state != "error",
        "working_set_mb": working_set_mb,
        "queues": {name: {"current": index, "high_water": index + 4}
                   for index, name in enumerate(("worker", "audio_capture", "audio_cue", "audio_marker"))},
        "stages_ms": {name: index / 10 for index, name in enumerate((
            "demux", "decode", "sws", "quality", "preprocess", "infer", "postprocess",
            "tracker", "osd", "stream_encode", "total"))},
        "rtp": {"packets_sent": 11, "bytes_sent": 12000, "packets_dropped": 2, "send_errors": 1},
        "vad": {"bandpass_rms_dbfs": -34.5, "zero_crossing_rate": 0.125, "noise_suppressed": 7},
        "pip_enabled": True,
    }


class Av5HealthTests(unittest.TestCase):
    def test_idle_and_missing_core_never_invent_native_resource_measurements(self):
        app = create_app(engine_factory=FakeEngine)
        with TestClient(app) as client:
            for engine in (None, FakeEngine(), CompareEngine()):
                app.state.active_engine = engine
                response = client.get("/api/health")
                self.assertEqual(response.status_code, 200)
                value = response.json()
                self.assertEqual(value["state"], "idle")
                self.assertFalse(value["healthy"])
                self.assertFalse(value["available"])
                self.assertFalse(value["native"])
                for key in ("working_set_mb", "queues", "stages_ms", "rtp", "vad", "pip_enabled"):
                    self.assertIsNone(value[key], key)

    def test_python_backend_and_missing_running_native_remain_unavailable(self):
        engine = CompareEngine()
        engine._ctx.state = "running"
        app = create_app(engine_factory=lambda: engine)
        app.state.active_engine = engine
        with TestClient(app) as client:
            for backend in ("python", "cpp"):
                engine._ctx.active_engine = backend
                value = client.get("/api/health").json()
                self.assertEqual(value["state"], "running")
                self.assertEqual(value["backend"], backend)
                self.assertFalse(value["healthy"])
                self.assertIsNone(value["working_set_mb"])
                self.assertIsNone(value["queues"])

    def test_health_reads_live_core_in_existing_locks_and_overrides_gateway_error(self):
        engine = CompareEngine()
        ctx = engine._ctx
        ctx.state = "running"
        ctx.active_engine = "cpp"
        current = native_health()

        def read():
            self.assertTrue(engine._lock._is_owned())
            self.assertTrue(ctx.condition._is_owned())
            return current

        ctx.native_engine = Mock(health=Mock(side_effect=read))
        app = create_app(engine_factory=lambda: engine)
        app.state.active_engine = engine
        with TestClient(app) as client:
            first = client.get("/api/health").json()
            self.assertEqual(first["working_set_mb"], 144.5)
            self.assertEqual(first["rtp"]["bytes_sent"], 12000)
            self.assertEqual(first["last_frame_infer_ms"], current["stages_ms"]["infer"])
            self.assertEqual(first["last_frame_track_ms"], current["stages_ms"]["tracker"])
            self.assertIsNone(first["frame_infer_skipped"])
            self.assertIsNone(first["kalman_cov_rx"])
            self.assertIsNone(first["kalman_cov_ry"])
            self.assertIsNone(first["kalman_cov_angle_rad"])
            self.assertTrue(first["available"])
            self.assertTrue(first["native"])
            current.update(state="paused", working_set_mb=155.25)
            second = client.get("/api/health").json()
            self.assertEqual(second["state"], "paused")
            self.assertEqual(second["working_set_mb"], 155.25)
            engine._fail_context(ctx, RuntimeError("worker failed"))
            failed = client.get("/api/health").json()
            self.assertEqual(failed["state"], "error")
            self.assertFalse(failed["healthy"])
            self.assertEqual(failed["working_set_mb"], 155.25)

    def test_unreadable_legacy_health_is_explicitly_unavailable_even_after_close(self):
        engine = CompareEngine()
        ctx = engine._ctx
        ctx.state = "running"
        ctx.active_engine = "cpp"
        ctx.native_engine = Mock(health=Mock(side_effect=CppCoreError("P12 required")))
        app = create_app(engine_factory=lambda: engine)
        app.state.active_engine = engine
        with TestClient(app) as client:
            value = client.get("/api/health").json()
            self.assertFalse(value["available"])
            self.assertIsNone(value["rtp"])
            with ctx.condition:
                engine._close_native(ctx)
            self.assertFalse(client.get("/api/health").json()["healthy"])

    def test_final_ended_health_survives_packet_cleanup_and_socket_disconnect(self):
        engine = CompareEngine(right_only=True)
        ctx = engine._ctx
        ctx.state = "running"
        ctx.active_engine = "cpp"
        ctx.capture_done = ctx.left_done = True
        ended = native_health("ended")
        native = Mock(packet_ended=True, poll_latest_packet=Mock(return_value=None),
                      health=Mock(side_effect=lambda: dict(ended)),
                      export_perfetto_trace=Mock(return_value='{"traceEvents":[]}'),
                      export_dicom_sc=Mock(side_effect=CppCoreError("no keyframe")))

        def stop():
            ended.update(state="stopped", working_set_mb=1)

        native.stop.side_effect = stop
        ctx.native_engine = native
        snapshot = engine.get_snapshot()
        self.assertEqual(snapshot["state"], "finished")
        self.assertIsNone(ctx.native_engine)
        native.destroy.assert_called_once()
        self.assertEqual(engine.health()["state"], "ended")
        self.assertEqual(engine.health()["working_set_mb"], 144.5)
        app = create_app(engine_factory=lambda: engine)
        with TestClient(app) as client:
            with client.websocket_connect("/ws/compare") as websocket:
                self.assertEqual(websocket.receive_json()["type"], "hello")
                live = client.get("/api/health").json()
                self.assertEqual(live["state"], "ended")
            final = client.get("/api/health").json()
            self.assertEqual(final, live)
            self.assertEqual(final["rtp"]["packets_dropped"], 2)

    def test_p12_options_validate_without_starting_workers(self):
        for options in ({"pip_zoom": "on"}, {"pip_zoom": 1}, {"rtp_dst": "host:0"},
                        {"rtp_dst": "rtp://host:5004"}, {"sdp_out": "local.sdp"}):
            for factory in (CompareEngine, create_app):
                with self.subTest(options=options, factory=factory), self.assertRaises(ValueError):
                    factory(**options)
        engine = CompareEngine(pip_zoom=False, rtp_dst="[::1]:5004", sdp_out="local.sdp")
        self.assertFalse(engine.pip_zoom)
        self.assertEqual(engine.rtp_dst, "[::1]:5004")
        self.assertEqual(engine.sdp_out, "local.sdp")


@unittest.skipUnless(shutil.which("node"), "Node required for browser consumer tests")
class Av5BrowserTests(unittest.TestCase):
    run_app = staticmethod(test_av4_web.Av4JavascriptTests.run_app)

    def test_received_frames_drive_p12_inspector_and_numeric_snapshots(self):
        self.run_app(r'''
rightView={update(){},reset(){}};clearTelemetry();
const values={rtp_packets_sent:42,rtp_bytes_sent:4096,rtp_packets_dropped:2,rtp_send_errors:1,
 vad_noise_suppressed:7,bandpass_rms_dbfs:-34.5,zero_crossing_rate:0.125,working_set_mb:144.5,
 pip_enabled:true,worker_busy:1,worker_queue_depth:2,worker_queue_high_water:4,
 audio_capture_depth:3,audio_capture_high_water:6,audio_cue_depth:0,audio_cue_high_water:8,
 audio_marker_depth:1,audio_marker_high_water:9,stream_encode_ms:2.75};
handleFrame({right:{...values,frame_index:0,e2e_latency_ms:12}});
assert.equal(dom.rtpSent.textContent,'42 / 4096');assert.equal(dom.rtpLoss.textContent,'2 / 1');
assert.equal(dom.vadBandpass.textContent,'-34.5 dBFS / 0.1250');
assert.equal(dom.vadSuppressed.textContent,'7');assert.equal(dom.workingSet.textContent,'144.5 MB');
assert.equal(dom.pipState.textContent,'PiP ON');assert.equal(dom.workerState.textContent,'BUSY');
assert.equal(dom.workerQueue.textContent,'2 / 4');assert.equal(dom.captureQueue.textContent,'3 / 6');
assert.equal(dom.cueQueue.textContent,'0 / 8');assert.equal(dom.markerQueue.textContent,'1 / 9');
assert.equal(dom.streamEncode.textContent,'2.8 ms');
assert.deepEqual(sessionTelemetry.at(-1).av5,{...values,worker_busy:true});
handleFrame({right:{frame_index:1,e2e_latency_ms:13,pip_enabled:false,worker_busy:false,rtp_bytes_sent:0}});
assert.equal(dom.rtpSent.textContent,'-- / 0');assert.equal(dom.workingSet.textContent,'-- MB');
assert.equal(dom.pipState.textContent,'PiP OFF');assert.equal(dom.workerState.textContent,'IDLE');
assert.equal(sessionTelemetry.at(-1).av5.working_set_mb,null);
clearTelemetry();assert.equal(dom.rtpSent.textContent,'-- / --');assert.equal(dom.pipState.textContent,'--');
''')

    def test_actual_offline_download_contains_p12_summary_and_per_frame_values(self):
        self.run_app(r'''
echartsSourceReady=Promise.resolve('');rightView={update(){},reset(){}};clearTelemetry();bindEvents();
const values={rtp_packets_sent:42,rtp_bytes_sent:4096,rtp_packets_dropped:2,rtp_send_errors:1,
 vad_noise_suppressed:7,bandpass_rms_dbfs:-34.5,zero_crossing_rate:0.125,working_set_mb:144.5,
 pip_enabled:true,worker_busy:true,worker_queue_depth:2,worker_queue_high_water:4,
 audio_capture_depth:3,audio_capture_high_water:6,audio_cue_depth:0,audio_cue_high_water:8,
 audio_marker_depth:1,audio_marker_high_water:9,stream_encode_ms:2.75};
handleFrame({right:{...values,frame_index:0,e2e_latency_ms:12}});
handleFrame({right:{...values,frame_index:1,e2e_latency_ms:14,working_set_mb:145.5,rtp_bytes_sent:8192}});
await dom.exportBtn.click();assert.deepEqual(downloads,['endoscope-summary.html']);
const html=await blobs[0].text();
for(const text of ['Native Resources / PiP / VAD','RTP packets / bytes: 42 / 8192',
 'RTP drops / send errors: 2 / 1','300–3400 Hz RMS / ZCR: -34.5 dBFS / 0.1250',
 'Noise windows suppressed: 7','Working set: 145.5 MB','Worker: BUSY','Worker queue: 2 / 4',
 'Audio capture queue: 3 / 6','Audio cue queue: 0 / 8','Audio marker queue: 1 / 9',
 'PiP ON','Stream encode: 2.8 ms','not speech recognition','not for clinical assessment',
 'sender counters do not establish receiver delivery','<td>144.5 MB</td>','<td>42 / 4096</td>'])
 assert.ok(html.includes(text),text);
assert.ok(!html.includes('zero on WebSocket'));
assert.ok(!/<(?:script|link)[^>]+(?:src|href)=["']https?:/i.test(html));
''')

    def test_unavailable_legacy_and_unsafe_metrics_stay_missing_in_reports(self):
        self.run_app(r'''
const unsafe={rtp_packets_sent:-1,rtp_bytes_sent:'PRIVATE',rtp_packets_dropped:1.5,
 rtp_send_errors:Infinity,vad_noise_suppressed:-2,bandpass_rms_dbfs:NaN,
 zero_crossing_rate:'<script>PRIVATE</script>',working_set_mb:null,pip_enabled:'false',
 worker_busy:'on',worker_queue_depth:2**54,worker_queue_high_water:undefined};
const snapshot=av5Snapshot(unsafe);assert.ok(Object.values(snapshot).every(value=>value===null));
updateInspectorMetrics(unsafe);
assert.equal(dom.rtpSent.textContent,'-- / --');assert.equal(dom.vadBandpass.textContent,'-- dBFS / --');
assert.equal(dom.workerQueue.textContent,'-- / --');assert.equal(dom.workerState.textContent,'--');
for(const source of [undefined,{},unsafe]){
 const html=buildAv5Report(source);
 assert.ok(html.includes('Working set: -- MB'));assert.ok(html.includes('RTP packets / bytes: -- / --'));
 assert.ok(html.includes('Missing native measurements remain --'));
 assert.ok(!html.includes('PRIVATE'));assert.ok(!html.includes('NaN'));assert.ok(!html.includes('Infinity'));
}
''')


if __name__ == "__main__":
    unittest.main()
