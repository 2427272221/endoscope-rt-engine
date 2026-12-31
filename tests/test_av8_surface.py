"""AV8 real ctypes negotiation, atomic HTTP controls and offline cockpit consumers."""
import ctypes
import json
import shutil
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from test_av7_surface import P14Library
import test_av4_web


METRICS = {
    "rtsp_tcp_sessions": 2, "rtsp_udp_sessions": 1,
    "rtsp_audio_packets_sent": 2**40 + 7, "clips_saved_count": 3,
    "active_conf_threshold": 0.25, "latest_clip_path": "clips/event_0003.mp4",
}


class P15Library(P14Library):
    """Exercise the actual ctypes boundary with C-callable fixture functions."""

    def __init__(self):
        super().__init__()
        self.av8_configuration = (b"", b"")
        self.runtime = {"conf_threshold": 0.25, "abr_min_kbps": 450,
                        "abr_max_kbps": 1200, "burn_osd": False, "pip_enabled": False}
        self.runtime_error = 0
        self.clips_requested = 0
        previous_poll = self.lib.rt_engine_poll_latest_view_p14
        signature = ctypes.CFUNCTYPE(
            ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(bridge.RtTelemetryP15),
            *self.lib.rt_engine_poll_latest_view.argtypes[2:])

        @signature
        def poll(handle, telemetry, *args):
            result = previous_poll(handle, ctypes.cast(telemetry, ctypes.POINTER(bridge.RtTelemetryP14)), *args)
            for name, value in self.av8_metrics().items():
                setattr(telemetry.contents, name, value.encode() if isinstance(value, str) else value)
            return result

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p)
        def configure(handle, auth, directory):
            if self.running:
                return bridge.RT_RC_ERR_STATE
            self.av8_configuration = (auth, directory)
            return bridge.RT_RC_OK

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(bridge.RtRuntimeConfig))
        def update(handle, pointer):
            config = pointer.contents
            self.calls.append(("runtime", config.mask))
            if self.runtime_error:
                return self.runtime_error
            values = dict(self.runtime)
            for name, bit in bridge.RUNTIME_CONFIG_BITS.items():
                if config.mask & bit:
                    values[name] = getattr(config, name)
            if values["abr_min_kbps"] > values["abr_max_kbps"]:
                return bridge.RT_RC_ERR_ARGUMENT
            self.runtime = values
            return bridge.RT_RC_OK

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p)
        def trigger(handle):
            if not self.av8_configuration[1] or not self.running:
                return bridge.RT_RC_ERR_STATE
            self.clips_requested += 1
            return bridge.RT_RC_OK

        @ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
        def health(handle):
            self.health_buffer.value = json.dumps({
                "schema_version": 15, "state": self.state, "healthy": True,
                **self.metrics(), **self.av8_metrics(),
                "abr_min_kbps": self.runtime["abr_min_kbps"],
                "abr_max_kbps": self.runtime["abr_max_kbps"],
                "osd_enabled": bool(self.runtime["burn_osd"]),
                "pip_enabled": bool(self.runtime["pip_enabled"]),
            }).encode()
            return ctypes.addressof(self.health_buffer)

        self.lib.rt_engine_poll_latest_view_p15 = poll
        self.lib.rt_engine_configure_p15 = configure
        self.lib.rt_engine_update_runtime_config = update
        self.lib.rt_engine_trigger_event_clip = trigger
        self.lib.rt_engine_get_health_json = health
        self.bound._bind()

    def av8_metrics(self):
        return {**METRICS, "active_conf_threshold": self.runtime["conf_threshold"]}


class Av8BridgeTests(unittest.TestCase):
    def test_p15_poll_preserves_p14_prefix_and_uint64_counters(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP14), 1176)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP15), 1720)
        self.assertEqual(ctypes.sizeof(bridge.RtRuntimeConfig), 24)
        expected = {"rtsp_tcp_sessions": 1176, "rtsp_udp_sessions": 1180,
                    "rtsp_audio_packets_sent": 1184, "clips_saved_count": 1192,
                    "active_conf_threshold": 1200, "latest_clip_path": 1204}
        for name, offset in expected.items():
            self.assertEqual(getattr(bridge.RtTelemetryP15, name).offset, offset, name)
        fixture = P15Library()
        with fixture.create(clip_dir=Path("clips"), rtsp_port=8554) as core:
            self.assertEqual(fixture.av8_configuration, (b"", b"clips"))
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP15)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            self.assertEqual(core.av8_telemetry(), METRICS)
            prefix = bridge.RtTelemetryP14.from_buffer_copy(bytes(core.telemetry())[:1176])
            self.assertEqual(prefix.av7_dict(), core.av7_telemetry())
            self.assertNotIn("latest_clip_path", core.av7_telemetry())
            self.assertEqual(core.health()["rtsp_audio_packets_sent"], 2**40 + 7)
            fixture.running = True
            self.assertTrue(core.trigger_event_clip())
            self.assertEqual(fixture.clips_requested, 1)
            self.assertEqual(core.health()["clips_saved_count"], 3,
                             "Queue acceptance must not invent a completed file")

    def test_p14_default_still_works_explicit_av8_never_silently_falls_back(self):
        fixture = P14Library()
        with fixture.create() as core:
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP14)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            for action in (core.configure_av8, core.av8_telemetry, core.trigger_event_clip,
                           lambda: core.update_runtime_config(conf_threshold=0.5)):
                with self.assertRaises(bridge.CppCoreUnsupportedError):
                    action()
        with self.assertRaises(bridge.CppCoreUnsupportedError):
            fixture.create(clip_dir="clips")

    def test_stopped_configuration_validates_before_native_and_runtime_mask_is_atomic(self):
        fixture = P15Library()
        with fixture.create() as core:
            original = fixture.av8_configuration
            for values in ({"rtsp_auth": None}, {"rtsp_auth": "missing-separator"},
                           {"rtsp_auth": ":empty-user"}, {"rtsp_auth": "user:"},
                           {"rtsp_auth": "bad\nvalue"}, {"clip_dir": b"bytes"},
                           {"clip_dir": "bad\x00path"}):
                with self.subTest(values=values), self.assertRaises(ValueError):
                    core.configure_av8(**values)
                self.assertEqual(fixture.av8_configuration, original)
                for factory in (CompareEngine, create_app):
                    with self.assertRaises(ValueError):
                        factory(**values)
            core.update_runtime_config(conf_threshold=0.5, abr_min_kbps=500,
                                       abr_max_kbps=1500, burn_osd=True, pip_enabled=False)
            self.assertEqual(fixture.calls[-1], ("runtime", 31))
            self.assertEqual(core.health()["active_conf_threshold"], 0.5)
            previous = dict(fixture.runtime)
            with self.assertRaises(ValueError):
                core.update_runtime_config(conf_threshold=0.75, abr_min_kbps=2000)
            self.assertEqual(fixture.runtime, previous, "A failing partial ABR update must not apply confidence")
            fixture.running = True
            with self.assertRaises(bridge.CppCoreStateError):
                core.configure_av8()
        with self.assertRaisesRegex(bridge.CppCoreError, "destroyed"):
            core.trigger_event_clip()


class Av8GatewayTests(unittest.TestCase):
    def setUp(self):
        self.fixture = P15Library()
        self.core = self.fixture.create(clip_dir="clips")
        self.addCleanup(self.core.destroy)
        self.fixture.running, self.fixture.state = True, "running"
        self.engine = CompareEngine(clip_dir="clips")
        self.engine._ctx.native_engine = self.core
        self.engine._ctx.active_engine, self.engine._ctx.state = "cpp", "running"
        self.app = create_app(engine_factory=lambda: self.engine)
        self.app.state.active_engine = self.engine
        self.client = TestClient(self.app)
        self.addCleanup(self.client.close)

    def test_hot_update_success_updates_live_health_without_restart(self):
        values = {"conf_threshold": 0.625, "abr_min_kbps": 600, "abr_max_kbps": 1400,
                  "burn_osd": True, "pip_enabled": True}
        response = self.client.post("/api/config", json=values)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.headers["cache-control"], "no-store")
        result = response.json()
        self.assertEqual(result["status"], "applied")
        self.assertEqual(result["updated"], values)
        self.assertEqual(result["health"]["active_conf_threshold"], 0.625)
        self.assertTrue(result["health"]["osd_enabled"])
        self.assertTrue(result["health"]["pip_enabled"])
        self.assertEqual(result["health"]["abr_min_kbps"], 600)
        self.assertEqual(result["health"]["abr_max_kbps"], 1400)
        self.assertEqual(self.client.get("/api/health").json(), result["health"])
        self.fixture.lib.rt_engine_start.assert_not_called()
        self.assertEqual(self.engine._ctx.state, "running")
        self.engine._ctx.state = "paused"
        self.assertEqual(self.client.post("/api/config", json={"conf_threshold": 0}).status_code, 200)
        self.assertEqual(self.client.get("/api/health").json()["active_conf_threshold"], 0)

    def test_strict_invalid_whole_update_never_reaches_native(self):
        invalid = [None, [], {}, "value", {"unknown": 1}, {"burn_osd": 1}, {"pip_enabled": "true"},
                   {"conf_threshold": True}, {"conf_threshold": "0.5"}, {"conf_threshold": -0.01},
                   {"conf_threshold": 1.01}, {"conf_threshold": 10**400},
                   {"abr_min_kbps": True}, {"abr_max_kbps": 800.0}, {"abr_min_kbps": 0},
                   {"abr_max_kbps": 2**31}, {"abr_min_kbps": 63}, {"abr_max_kbps": 100001},
                   {"abr_min_kbps": 2000, "abr_max_kbps": 1000},
                   {"conf_threshold": 0.75, "burn_osd": "off"}]
        before = dict(self.fixture.runtime)
        count = len(self.fixture.calls)
        for values in invalid:
            with self.subTest(values=values):
                response = self.client.post("/api/config", content=json.dumps(values),
                                            headers={"Content-Type": "application/json"})
                self.assertEqual(response.status_code, 422, response.text)
        for raw in ('{"conf_threshold":NaN}', '{"conf_threshold":Infinity}', '{', '',
                    '{"burn_osd":true,"burn_osd":false}'):
            self.assertEqual(self.client.post("/api/config", content=raw,
                                             headers={"Content-Type": "application/json"}).status_code, 422)
        oversized = self.client.post("/api/config", content=b" " * 32769)
        self.assertEqual(oversized.status_code, 400)
        self.assertEqual(oversized.json(), {"detail": "Invalid Content-Length"})
        self.assertEqual(self.fixture.runtime, before)
        self.assertEqual(len(self.fixture.calls), count)

    def test_native_rejection_does_not_partially_apply_and_failures_have_accurate_status(self):
        before = dict(self.fixture.runtime)
        rejected = self.client.post("/api/config", json={"conf_threshold": 0.9, "abr_min_kbps": 5000})
        self.assertEqual(rejected.status_code, 422)
        self.assertEqual(self.fixture.runtime, before)
        self.fixture.runtime_error = bridge.RT_RC_ERR_RUNTIME
        self.assertEqual(self.client.post("/api/config", json={"burn_osd": True}).status_code, 503)
        self.fixture.runtime_error = bridge.RT_RC_ERR_STATE
        self.assertEqual(self.client.post("/api/config", json={"burn_osd": True}).status_code, 409)
        self.app.state.active_engine = None
        self.assertEqual(self.client.post("/api/config", json={"conf_threshold": 0.5}).status_code, 409)
        self.assertEqual(self.client.post("/api/clip/trigger").status_code, 409)
        self.app.state.active_engine = self.engine
        legacy = P14Library()
        with legacy.create() as core:
            self.engine._ctx.native_engine = core
            self.assertEqual(self.client.post("/api/config", json={"conf_threshold": 0.5}).status_code, 501)
            self.assertEqual(self.client.post("/api/clip/trigger").status_code, 501)
        self.engine._ctx.native_engine = self.core

    def test_clip_trigger_is_accepted_not_falsely_reported_as_saved(self):
        response = self.client.post("/api/clip/trigger")
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json(), {"status": "queued", "accepted": True})
        self.assertEqual(self.fixture.clips_requested, 1)
        health = self.client.get("/api/health").json()
        for name, value in METRICS.items():
            self.assertEqual(health[name], value, name)
        self.fixture.av8_configuration = (b"", b"")
        self.assertEqual(self.client.post("/api/clip/trigger").status_code, 409)
        self.assertEqual(self.fixture.clips_requested, 1)
        self.engine._ctx.state = "finished"
        self.assertEqual(self.client.post("/api/config", json={"conf_threshold": 0.5}).status_code, 409)

    def test_legacy_and_missing_health_leave_p15_values_null(self):
        self.app.state.active_engine = None
        unknown = self.client.get("/api/health").json()
        self.assertGreaterEqual(unknown["schema_version"], 16)
        for name in METRICS:
            self.assertIsNone(unknown[name])
        legacy = P14Library()
        with legacy.create() as core:
            self.engine._ctx.native_engine = core
            self.app.state.active_engine = self.engine
            health = self.client.get("/api/health").json()
            self.assertTrue(health["available"])
            for name in METRICS:
                self.assertIsNone(health[name])
        self.engine._ctx.native_engine = self.core

    def test_eof_resource_snapshot_retains_clips_completed_during_stop(self):
        engine = CompareEngine(right_only=True)
        ctx = engine._ctx
        ctx.state, ctx.active_engine = "running", "cpp"
        ctx.capture_done = ctx.left_done = True
        current = {"schema_version": 15, "state": "ended", "healthy": True,
                   "working_set_mb": 137.5, **METRICS,
                   "clips_saved_count": 0, "latest_clip_path": ""}
        native = Mock(packet_ended=True, poll_latest_packet=Mock(return_value=None),
                      health=Mock(side_effect=lambda: dict(current)),
                      export_perfetto_trace=Mock(return_value='{"traceEvents":[]}'),
                      export_dicom_sc=Mock(side_effect=bridge.CppCoreError("no keyframe")))
        native.stop.side_effect = lambda: current.update(
            state="stopped", working_set_mb=1, clips_saved_count=1,
            latest_clip_path="clips/final.mp4", rtsp_tcp_sessions=0, rtsp_udp_sessions=0)
        ctx.native_engine = native
        self.assertEqual(engine.get_snapshot()["state"], "finished")
        final = engine.health()
        self.assertEqual(final["state"], "ended")
        self.assertEqual(final["working_set_mb"], 137.5)
        self.assertEqual(final["clips_saved_count"], 1)
        self.assertEqual(final["latest_clip_path"], "clips/final.mp4")
        self.assertEqual(final["rtsp_tcp_sessions"], 0)

    def test_normal_gateway_bootstrap_propagates_clip_directory(self):
        engine = CompareEngine(right_only=True, clip_dir=Path("clips"))
        ctx = engine._ctx
        ctx.video_path, ctx.model_precision = Path("fixture.avi"), "fp32"
        fixture = P15Library()
        with patch.object(bridge, "_get_library", return_value=fixture.bound), \
                patch("engine.web_server.probe_video", return_value=(25, 2, 1, 3)), \
                patch("engine.web_server.cpp_core_available", return_value=True):
            engine._bootstrap(ctx)
        try:
            self.assertEqual(ctx.state, "running", ctx.error)
            self.assertEqual(fixture.av8_configuration, (b"", b"clips"))
            self.assertEqual(ctx.native_engine.poll_latest_view().frame_index, 21)
            self.assertEqual(ctx.native_engine.av8_telemetry(), METRICS)
        finally:
            engine.stop()


@unittest.skipUnless(shutil.which("node"), "Node required for actual cockpit/report consumers")
class Av8BrowserTests(unittest.TestCase):
    run_app = staticmethod(test_av4_web.Av4JavascriptTests.run_app)

    def test_frame_telemetry_and_legacy_clear_drive_real_readouts(self):
        self.run_app(r'''
rightView={update(){},reset(){}};socketConnected=true;appState='running';clearTelemetry();
const data={rtsp_tcp_sessions:2,rtsp_udp_sessions:1,rtsp_audio_packets_sent:1099511627783,
 clips_saved_count:3,active_conf_threshold:0.25,latest_clip_path:'clips/event_0003.mp4'};
handleFrame({right:{...data,frame_index:0,e2e_latency_ms:12}});
assert.equal(dom.rtspTransportSessions.textContent,'2 / 1');
assert.equal(dom.rtspAudioPackets.textContent,formatInteger(1099511627783));
assert.equal(dom.clipsSavedCount.textContent,'3');assert.equal(dom.activeConfidence.textContent,'0.25');
assert.equal(dom.latestClipPath.textContent,data.latest_clip_path);assert.equal(dom.saveClipBtn.disabled,false);
assert.equal(dom.confidenceRange.disabled,false);assert.deepEqual(sessionTelemetry.at(-1).av8,data);
handleFrame({right:{frame_index:1,e2e_latency_ms:13}});
assert.equal(dom.clipsSavedCount.textContent,'--');assert.equal(dom.activeConfidence.textContent,'--');
assert.equal(dom.latestClipPath.textContent,'--');assert.equal(dom.saveClipBtn.disabled,true);
assert.equal(dom.confidenceRange.disabled,true);clearTelemetry();
assert.equal(dom.rtspTransportSessions.textContent,'-- / --');
''')

    def test_debounced_confidence_success_failures_and_clip_controls(self):
        self.run_app(r'''
rightView={update(){},reset(){}};socketConnected=true;appState='running';clearTelemetry();bindEvents();
handleFrame({right:{frame_index:0,e2e_latency_ms:12,active_conf_threshold:0.25,clips_saved_count:3}});
const timers=new Map();let id=0;window.setTimeout=(callback,delay)=>{timers.set(++id,{callback,delay});return id;};
window.clearTimeout=key=>timers.delete(key);
const requests=[];let fail=false,staleHealth=false;
globalThis.fetch=async(url,options)=>{requests.push({url,options});return {ok:!fail,status:fail?409:200,
 json:async()=>fail?{detail:'Native session unavailable'}:url.endsWith('/api/config')?
 {status:'applied',health:{active_conf_threshold:staleHealth?0.25:JSON.parse(options.body).conf_threshold}}:
 {status:'queued',accepted:true}};};
dom.confidenceRange.value='0.4';dom.confidenceRange.listeners.input();
dom.confidenceInput.value='0.55';dom.confidenceInput.listeners.input();
assert.equal(requests.length,0);assert.equal(timers.size,1);assert.equal(dom.confidenceRange.value,'0.55');
const fire=async()=>{const [key,timer]=[...timers].find(([,value])=>value.delay===250);timers.delete(key);timer.callback();await confidenceQueue;};
await fire();assert.equal(requests.length,1);assert.ok(requests[0].url.endsWith('/api/config'));
assert.equal(requests[0].options.method,'POST');assert.deepEqual(JSON.parse(requests[0].options.body),{conf_threshold:0.55});
assert.equal(dom.activeConfidence.textContent,'0.55');assert.equal(dom.runtimeConfigStatus.dataset.level,'good');
staleHealth=true;dom.confidenceInput.value='0.56';dom.confidenceInput.listeners.input();await fire();
assert.equal(dom.activeConfidence.textContent,'0.25','Acknowledgement must not invent frame-boundary application');
assert.ok(dom.runtimeConfigStatus.textContent.includes('Confidence accepted: 0.56'));
fail=true;dom.confidenceInput.value='0.65';dom.confidenceInput.listeners.input();await fire();
assert.equal(dom.runtimeConfigStatus.dataset.level,'error');assert.ok(dom.notice.textContent.includes('Native session unavailable'));
await dom.saveClipBtn.click();assert.equal(dom.runtimeConfigStatus.dataset.level,'error');
assert.equal(dom.clipsSavedCount.textContent,'3','Failed requests cannot invent a saved clip');
fail=false;await dom.saveClipBtn.click();assert.ok(requests.at(-1).url.endsWith('/api/clip/trigger'));
assert.equal(dom.runtimeConfigStatus.dataset.level,'good');assert.equal(dom.clipsSavedCount.textContent,'3');
dom.confidenceInput.value='0.7';dom.confidenceInput.listeners.input();clearTelemetry();
assert.equal([...timers.values()].filter(value=>value.delay===250).length,0,'Reset cancels delayed native writes');
handleFrame({right:{frame_index:2,e2e_latency_ms:12,active_conf_threshold:0.25}});
let finishClip;globalThis.fetch=()=>new Promise(resolve=>{finishClip=()=>resolve({ok:true,json:async()=>({status:'queued',accepted:true})});});
const pendingClip=dom.saveClipBtn.click();clearTelemetry();finishClip();await pendingClip;
assert.equal(dom.runtimeConfigStatus.textContent,'Live controls require an active P15 native session.',
 'An old-session clip acknowledgement must not overwrite reset status');
''')

    def test_live_health_refresh_captures_final_clips_without_rewriting_frame_history(self):
        self.run_app(r'''
rightView={update(){},reset(){}};socketConnected=true;appState='running';clearTelemetry();
handleFrame({right:{frame_index:0,e2e_latency_ms:12,clips_saved_count:0,active_conf_threshold:0.25}});
appState='finished';
const final={available:true,native:true,rtsp_tcp_sessions:0,rtsp_udp_sessions:0,rtsp_audio_packets_sent:42,
 clips_saved_count:1,active_conf_threshold:0.5,latest_clip_path:'clips/final.mp4'};
globalThis.fetch=async(url,options)=>{
 assert.equal(options.cache,'no-store');
 if(url.endsWith('/api/cases'))return {ok:true,json:async()=>({active_case_id:'',cases:[]})};
 assert.ok(url.endsWith('/api/health'));return {ok:true,json:async()=>final};};
await refreshAv8Health();
assert.equal(dom.clipsSavedCount.textContent,'1');assert.equal(dom.latestClipPath.textContent,'clips/final.mp4');
assert.equal(latest.right.clips_saved_count,1);assert.equal(sessionTelemetry[0].av8.clips_saved_count,0);
assert.equal(dom.saveClipBtn.disabled,true,'Final snapshots do not reactivate native controls');
appState='running';let complete;
globalThis.fetch=()=>new Promise(resolve=>{complete=()=>resolve({ok:true,json:async()=>final});});
const pending=refreshAv8Health();clearTelemetry();complete();await pending;
assert.equal(latest.right,null);assert.equal(dom.clipsSavedCount.textContent,'--','Old-session health must not leak after reset');
''')

    def test_real_offline_downloads_include_p15_metrics_and_escape_clip_path(self):
        self.run_app(r'''
echartsSourceReady=Promise.resolve('');rightView={update(){},reset(){}};clearTelemetry();bindEvents();
const data={rtsp_tcp_sessions:2,rtsp_udp_sessions:1,rtsp_audio_packets_sent:42,
 clips_saved_count:3,active_conf_threshold:0.55,latest_clip_path:'clips/<event>&".mp4'};
handleFrame({right:{...data,frame_index:0,e2e_latency_ms:12}});
await dom.dicomSrBtn.click();await dom.exportBtn.click();
const sr=JSON.parse(await blobs[0].text()),html=await blobs[1].text();
assert.deepEqual(sr.NativeEventClips,data);
for(const token of ['RTSP TCP / UDP sessions: 2 / 1','AAC RTP packets sent: 42','Event clips saved: 3',
 'Active confidence threshold: 0.55','clips/&lt;event&gt;&amp;&quot;.mp4'])assert.ok(html.includes(token),token);
assert.ok(!html.includes(data.latest_clip_path));assert.ok(html.includes("connect-src 'none'"));
assert.ok(!/<(?:script|link|img)[^>]+(?:src|href)\s*=\s*["']https?:/i.test(html));
for(const source of [{},{active_conf_threshold:NaN,clips_saved_count:-1,rtsp_tcp_sessions:'2',latest_clip_path:'bad\npath'}]){
 const report=buildAv8Report(source);assert.ok(!report.includes('NaN'));assert.ok(!report.includes('bad'));
 assert.equal(av8Snapshot(source).active_conf_threshold,null);
}
''')


if __name__ == "__main__":
    unittest.main()
