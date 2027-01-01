"""AV-3 gateway preferences and actual Node cockpit/report behavior."""
import asyncio
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient

from engine.web_server import CompareEngine, _handle_command, create_app


ROOT = Path(__file__).resolve().parents[1]
JS = ROOT / "web/app.js"


class Av3GatewayTests(unittest.TestCase):
    def test_mute_before_start_persists_and_active_control_is_transactional(self):
        engine = CompareEngine(audio_source="synthetic")
        websocket = Mock(send_json=AsyncMock())
        asyncio.run(_handle_command(websocket, engine, {"action": "audio_mute", "muted": True}))
        self.assertEqual(websocket.send_json.call_args.args[0],
                         {"type": "ack", "action": "audio_mute", "audio_muted": True})
        engine.reset()
        self.assertTrue(engine.get_snapshot()["audio_muted"])
        native = Mock(packet_ended=False)
        native.poll_latest_packet.return_value = None
        engine._ctx.native_engine = native
        engine._ctx.state = "running"
        asyncio.run(_handle_command(websocket, engine, {"type": "audio_mute", "muted": False}))
        native.set_audio_muted.assert_called_once_with(False)
        native.start.assert_not_called()
        native.stop.assert_not_called()
        self.assertFalse(engine.get_snapshot()["audio_muted"])
        native.set_audio_muted.side_effect = RuntimeError("legacy DLL does not support audio")
        asyncio.run(_handle_command(websocket, engine, {"action": "audio_mute", "muted": True}))
        self.assertEqual(websocket.send_json.call_args.args[0]["type"], "error")
        self.assertFalse(engine.audio_muted)
        for value in (None, 0, 1, "false"):
            asyncio.run(_handle_command(websocket, engine, {"action": "audio_mute", "muted": value}))
            self.assertEqual(websocket.send_json.call_args.args[0]["type"], "error")
            self.assertFalse(engine.get_snapshot()["audio_muted"])

    def test_bootstrap_honors_unmute_during_native_construction(self):
        engine = CompareEngine(right_only=True, audio_source="synthetic", audio_mute=True)
        ctx = engine._ctx
        ctx.video_path = Path("fixture.mp4")
        ctx.model_precision = "fp32"
        native = Mock(active_ep="CPUExecutionProvider", ep_device_label="CPU", packet_ended=False)
        native.poll_latest_packet.return_value = None

        def construct(*args, **options):
            self.assertEqual(options["audio_source"], "synthetic")
            self.assertTrue(options["audio_mute"])
            engine.set_audio_muted(False)
            return native

        with patch("engine.web_server.probe_video", return_value=(25, 2, 1, 3)), \
                patch("engine.web_server.cpp_core_available", return_value=True), \
                patch("engine.web_server.CppCoreEngine.create", side_effect=construct):
            engine._bootstrap(ctx)
        self.assertEqual(ctx.state, "running")
        self.assertIs(ctx.native_engine, native)
        native.set_audio_muted.assert_called_once_with(False)
        self.assertFalse(engine.get_snapshot()["audio_muted"])
        self.assertFalse(engine._new_context().audio_muted)
        engine.stop()

    def test_websocket_status_and_ack_agree_on_saved_mute(self):
        engine = CompareEngine(audio_source="off", audio_mute=True)
        with TestClient(create_app(engine_factory=lambda: engine)) as client:
            with client.websocket_connect("/ws/compare") as websocket:
                self.assertEqual(websocket.receive_json()["type"], "hello")
                initial = websocket.receive_json()
                self.assertEqual(initial["type"], "status")
                self.assertTrue(initial["audio_muted"])
                websocket.send_json({"action": "audio_mute", "muted": False})
                ack = websocket.receive_json()
                status = websocket.receive_json()
                self.assertEqual(ack, {"type": "ack", "action": "audio_mute", "audio_muted": False})
                self.assertEqual(status["type"], "status")
                self.assertFalse(status["audio_muted"])


NODE_SETUP = r'''
const assert=require('node:assert/strict');
const elements=new Map(), downloads=[], blobs=[];
class Element {
  constructor(){this.checked=true;this.value='cpp';this.dataset={};this.style={setProperty(){}};
    this.children=[];this.listeners={};this.attributes={};this.textContent='';this.disabled=false;this.options=[];}
  get parentElement(){return this;}
  get previousElementSibling(){return this;}
  get firstChild(){return this.children[0];}
  addEventListener(name,callback){this.listeners[name]=callback;}
  querySelector(){return new Element();}
  querySelectorAll(){return [];}
  setAttribute(name,value){this.attributes[name]=value;}
  toggleAttribute(){}
  append(...values){this.children.push(...values);}
  appendChild(value){this.children.push(value);}
  remove(){}
  replaceChildren(){this.children=[];}
  insertRow(){return {insertCell:()=>new Element()};}
  click(){if(this.download)downloads.push(this.download);else if(!this.disabled)return this.listeners.click?.();}
}
const document={getElementById:id=>{if(!elements.has(id))elements.set(id,new Element());return elements.get(id);},
  querySelectorAll:()=>[],createElement:()=>new Element(),addEventListener(){},body:new Element()};
const window={location:{origin:'http://localhost:1001'},requestAnimationFrame(){},addEventListener(){},
  setTimeout:()=>1,clearTimeout(){}};
const WebSocket={OPEN:1};
URL.createObjectURL=blob=>{blobs.push(blob);return 'blob:'+blobs.length;};
URL.revokeObjectURL=()=>{};
'''


@unittest.skipUnless(shutil.which("node"), "Node required for actual cockpit JavaScript tests")
class Av3JavascriptTests(unittest.TestCase):
    @staticmethod
    def run_app(body):
        source = JS.read_text(encoding="utf-8")
        marker = "\n  init();\n})();"
        if marker not in source:
            raise AssertionError("Cockpit initializer boundary changed")
        injected = "\n(async()=>{\n" + body + "\n})().catch(error=>{console.error(error);process.exitCode=1;});\n})();"
        result = subprocess.run(["node", "-"], input=NODE_SETUP + source.replace(marker, injected),
                                text=True, encoding="utf-8", capture_output=True, timeout=10)
        if result.returncode:
            raise AssertionError(result.stderr or result.stdout)

    def test_mute_ack_status_and_real_rtfr_audio_readout(self):
        self.run_app(r'''
const messages=[];
socket={readyState:1,send:text=>messages.push(JSON.parse(text))}; socketConnected=true;
rightView={updatePacket(){},reset(){}};
clearTelemetry(); bindEvents(); updateButtons();
assert.equal(dom.avSyncState.textContent,'UNAVAILABLE');
assert.equal(dom.avSyncOffset.textContent,'-- ms');
dom.audioMuteBtn.click();
assert.deepEqual(messages.at(-1),{action:'audio_mute',muted:false});
assert.equal(audioMuted,false,'Unacknowledged commands must not fake native mute');
handleAck({action:'audio_mute',audio_muted:true});
assert.equal(dom.audioCueState.textContent,'Mute');
assert.equal(dom.audioMuteBtn.attributes['aria-pressed'],'true');
clearTelemetry(); assert.equal(audioMuted,true,'Reset keeps the server mute preference');
handleStatus({type:'status',state:'idle',audio_muted:false,available_models:[]});
assert.equal(dom.audioCueState.textContent,'Mute','Native status must not activate browser audio');
const telemetry={audio_backend_label:'synthetic',av_sync_offset_ms:-24,av_sync_state:2,
  audio_rms_dbfs:-18,audio_sample_rate:48000,audio_muted:false,voice_activity_active:1,
  acoustic_alerts_played:7,voice_markers_count:3,av_sync_corrections:2,cue_response_latency_ms:8.5,
  video_encoder_backend:'libx264',audio_pts_us:40000,e2e_latency_ms:12};
const header={frame_index:0,tracks:[],flow_vectors:[],payload_bytes:4,telemetry};
const text=new TextEncoder().encode(JSON.stringify(header)), bytes=new Uint8Array(8+text.length+4);
bytes.set(new TextEncoder().encode('RTFR'));new DataView(bytes.buffer).setUint32(4,text.length,true);
bytes.set(text,8);bytes.set([255,216,255,217],8+text.length);
handleMessage(bytes.buffer);
assert.equal(dom.avSyncState.textContent,'AUDIO_LEAD');
assert.equal(dom.avSyncState.dataset.level,'warn');
assert.equal(dom.avSyncOffset.textContent,'-24.0 ms');
assert.equal(dom.audioBackend.textContent,'synthetic');
assert.equal(dom.audioFormat.textContent,'PCM 48 kHz mono / AAC 48 kHz MP4');
assert.equal(dom.audioAlerts.textContent,'7');
assert.equal(dom.audioMarkers.textContent,'3 / ACTIVE');
assert.equal(dom.audioRmsMeter.value,-18);
assert.equal(dom.audioRmsValue.textContent,'-18.0 dBFS');
updateAudioReadout({...telemetry,av_sync_state:3,av_sync_offset_ms:27});
assert.equal(dom.avSyncState.textContent,'AUDIO_LAG');
updateAudioReadout({...telemetry,av_sync_state:1,av_sync_offset_ms:0,audio_rms_dbfs:-120});
assert.equal(dom.avSyncState.textContent,'IN_SYNC');
assert.equal(dom.audioRmsMeter.value,-96);assert.equal(dom.audioRmsValue.textContent,'-120.0 dBFS');
updateAudioReadout({audio_backend_label:'off',av_sync_state:0,audio_sample_rate:48000});
assert.equal(dom.avSyncState.textContent,'VIDEO_ONLY');assert.equal(dom.audioFormat.textContent,'--');
updateAudioReadout({});assert.equal(dom.avSyncState.textContent,'UNAVAILABLE');
assert.equal(dom.audioAlerts.textContent,'--');
''')

    def test_actual_downloads_include_audio_and_keep_legacy_helpers_extractable(self):
        self.run_app(r'''
echartsSourceReady=Promise.resolve('');rightView={update(){},reset(){}};
clearTelemetry();bindEvents();
const base={audio_backend_label:'wasapi',av_sync_offset_ms:7.5,av_sync_state:1,
 audio_rms_dbfs:-21,audio_sample_rate:48000,audio_muted:1,voice_activity_active:0,
 acoustic_alerts_played:4,voice_markers_count:2,av_sync_corrections:3,cue_response_latency_ms:9.5,
 audio_pts_us:40000,video_encoder_backend:'libx264',e2e_latency_ms:12};
handleFrame({right:{...base,frame_index:0}});
handleFrame({right:{...base,frame_index:1,av_sync_offset_ms:-12.5}});
dom.dicomSrBtn.click(); await dom.exportBtn.click();
assert.deepEqual(downloads,['research-dicom-sr.json','endoscope-summary.html']);
const report=JSON.parse(await blobs[0].text()), html=await blobs[1].text();
assert.equal(report.AudioSynchronization.backend,'wasapi');
assert.equal(report.AudioSynchronization.state,'IN_SYNC');
assert.equal(report.AudioSynchronization.offset_ms,-12.5);
assert.equal(report.AudioSynchronization.sample_rate_hz,48000);
assert.equal(report.AudioSynchronization.muted,true);
assert.equal(report.AudioSynchronization.voice_activity_active,false);
assert.equal(report.AudioSynchronization.acoustic_alerts_played,4);
assert.equal(report.AudioSynchronization.voice_markers_count,2);
assert.deepEqual(report.AudioSynchronization.bounds.in_sync_offset_ms,[-20,20]);
for(const value of ['A/V Sync &amp; Audio','wasapi','IN_SYNC','-12.5 to 7.5 ms','48000 Hz',
 'AAC 48 kHz mono MP4','Muted: yes','VAD: quiet','Voice markers: 2','source-media PTS',
 'inspection steady-clock t0','does not establish hardware drift','cue-only PCM16LE mono'])assert.ok(html.includes(value),value);
const missing=buildDicomSr({},[]).AudioSynchronization;
assert.equal(missing.state,'UNAVAILABLE');assert.equal(missing.offset_ms,null);
assert.equal(missing.sample_rate_hz,null);assert.equal(missing.muted,null);
const unsafe=buildDicomSr({...base,audio_backend_label:'<script>PRIVATE</script>',audio_sample_rate:-1,
 audio_rms_dbfs:NaN,acoustic_alerts_played:1.5,voice_markers_count:-1,audio_muted:'false'},[]).AudioSynchronization;
assert.equal(unsafe.backend,null);assert.equal(unsafe.state,'UNAVAILABLE');
assert.equal(unsafe.offset_ms,null);assert.equal(unsafe.muted,null);
assert.equal(unsafe.acoustic_alerts_played,null);assert.equal(unsafe.voice_markers_count,null);
assert.ok(!buildAudioReport(unsafe,[]).includes('PRIVATE'));
''')
        source = JS.read_text(encoding="utf-8")
        names = "isFiniteNumber|radarCoverage|pairedMask|validContour|lesionMeasurement|safeDeviceLabel|av6Snapshot|av7Snapshot|av8Snapshot|av9Snapshot|av10Snapshot|av11Snapshot|av12Snapshot|av13Snapshot|av14Snapshot|av15Snapshot|hasAv16Telemetry|av16Snapshot|av17Snapshot|av18Snapshot|nativeCount|nativeFlag|latencyValue|eqiDecomposition|buildDicomSr"
        names += "|sweepSnapshot|safetySnapshot"
        helpers = "\n".join(re.findall(r"  const (?:LATENCY_STAGES|LATENCY_PERCENTILES|EQI_COMPONENTS|PRIVACY_MODES|HUD_STYLES) = .*?;", source)) + "\n"
        helpers += "\n".join(source[match.start():source.index("\n  }", match.start()) + 4]
                            for match in re.finditer(r"  function (?:" + names + r")\(", source))
        result = subprocess.run(["node", "-"], input=helpers + "\nconsole.log(JSON.stringify(buildDicomSr({},[]).AudioSynchronization));",
                                text=True, encoding="utf-8", capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["state"], "UNAVAILABLE")
