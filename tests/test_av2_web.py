import asyncio
import ctypes
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, _handle_command, create_app


ROOT = Path(__file__).resolve().parents[1]
JS = ROOT / "web/app.js"


JS_FIXTURES = r'''
const assert = require('node:assert/strict');
const api = window.av2;
const concat = (...arrays) => Uint8Array.from(arrays.flatMap(value => Array.from(value)));
const text = value => new TextEncoder().encode(value);
function escapeRbsp(bytes) {
  const output = []; let zeros = 0;
  for (const byte of bytes) {
    if (zeros >= 2 && byte <= 3) { output.push(3); zeros = 0; }
    output.push(byte); zeros = byte === 0 ? zeros + 1 : 0;
  }
  return Uint8Array.from(output);
}
function sizeBytes(size) {
  const bytes = [];
  while (size >= 255) { bytes.push(255); size -= 255; }
  return [...bytes, size];
}
function metadata(index = 0, pts = 100000) {
  return {frame_index:index, pts_us:pts, tracks:[{id:index + 10}], flow_vectors:[],
    telemetry:{pts_us:pts, primary_track_id:index + 10, contour:[[.1,.2],[.3,.4],[.5,.2]]}};
}
function accessUnit(record, keyframe = true) {
  const user = concat(text('ENSC-RT-AV2-SEI0'), text(JSON.stringify(record)));
  // Include an unrelated extended SEI payload type and long payload before our UUID.
  const rbsp = concat([255, 45, 2, 0x31, 0x32, 5], sizeBytes(user.length), user, [128]);
  const sei = concat([0,0,1,6], escapeRbsp(rbsp));
  const parameters = keyframe ? [0,0,0,1,0x67,0x64,0,0x28,0xab,0,0,1,0x68,0xee,0x3c] : [];
  return concat(parameters, sei, [0,0,0,1,keyframe ? 0x65 : 0x41,0x88,0x84]);
}
function packet(index = 0, pts = 100000, keyframe = true, record = metadata(index, pts)) {
  const payload = accessUnit(record, keyframe);
  const header = {frame_index:index, pts_us:pts, keyframe, codec:'avc1.42001e', tracks:[{id:999}],
    flow_vectors:[], payload_bytes:payload.length, telemetry:{primary_track_id:999, stream_bitrate_kbps:321.5}};
  const json = text(JSON.stringify(header));
  const bytes = concat(text('RTAV'), [json.length & 255, (json.length >>> 8) & 255, 0, 0], json, payload);
  return api.parseStreamEnvelope(bytes.buffer);
}
class Chunk { constructor(config) { Object.assign(this, config); } }
class Decoder {
  static instances = [];
  constructor(callbacks) { this.callbacks=callbacks; this.state='unconfigured'; this.decodeQueueSize=0; this.chunks=[]; Decoder.instances.push(this); }
  configure(config) { this.config=config; this.state='configured'; }
  decode(chunk) { this.chunks.push(chunk); }
  close() { this.state='closed'; }
}
function frame(timestamp) { return {timestamp, closed:0, close(){this.closed++;}}; }
'''


@unittest.skipUnless(shutil.which("node"), "Node required for actual JavaScript transport tests")
class Av2JavascriptTests(unittest.TestCase):
    @staticmethod
    def run_js(body, *, integration=False):
        source = JS.read_text(encoding="utf-8")
        helpers = source[source.index("  const AV2_UUID"):source.index("  const WINDOW_LIMIT")]
        script = "const window={};\n" + helpers + JS_FIXTURES
        if integration:
            send = source[source.index("  function sendControl("):]
            send = send[:send.index("\n  }") + 4]
            setup = r'''
const messages=[], notices=[], events=[];
const dom={streamCodecSelect:{value:'h264'}};
const WebSocket={OPEN:1};
let socket={readyState:1,send:message=>messages.push(JSON.parse(message))};
let commandPending=false, commandTimer=null;
window.setTimeout=()=>1; window.clearTimeout=()=>{};
function setNotice(message){notices.push(message);}
function addEvent(message){events.push(message);}
function updateButtons(){}
function updateStreamReadout(){}
function handleFrame(){throw new Error('Missing decoder must not fake a frame');}
'''
            instance = source[source.index("  const av2Stream ="):source.index("  function updateStreamReadout(")]
            script += setup + send + instance
        script += body
        result = subprocess.run(["node", "-"], input=script, text=True, encoding="utf-8",
                                capture_output=True, timeout=10)
        if result.returncode:
            raise AssertionError(result.stderr or result.stdout)

    def test_real_envelopes_sps_and_sei_authority(self):
        self.run_js(r'''
const embedded=metadata(); embedded.padding='x'.repeat(600);
const input=packet(0,100000,true,embedded);
const parsed=api.parseAv2AccessUnit(input.header,input.payload);
assert.equal(parsed.codec,'avc1.640028');
assert.equal(parsed.keyframe,true);
assert.deepEqual(parsed.metadata,embedded);
assert.equal(parsed.metadata.tracks[0].id,10);
assert.equal(input.header.tracks[0].id,999);
const jpeg=Uint8Array.from([255,216,255,217]);
const header=text(JSON.stringify({frame_index:1,tracks:[],flow_vectors:[],telemetry:{},payload_bytes:4}));
const rtfr=concat(text('RTFR'),[header.length,0,0,0],header,jpeg);
assert.equal(api.parseStreamEnvelope(rtfr.buffer).protocol,'RTFR');
rtfr[rtfr.length-1]=0; assert.throws(()=>api.parseStreamEnvelope(rtfr.buffer),/JPEG/);
const mismatch=packet(); mismatch.header.pts_us++;
assert.throws(()=>api.parseAv2AccessUnit(mismatch.header,mismatch.payload),/alignment/);
const duplicate=concat(input.payload,input.payload);
assert.throws(()=>api.parseAv2AccessUnit(input.header,duplicate),/one AV2 SEI/);
assert.throws(()=>api.parseStreamEnvelope(new ArrayBuffer(4)),/Truncated/);
''')

    def test_epb_preserves_zero_bytes_and_rejects_truncation(self):
        self.run_js(r'''
for(const rbsp of [[0,0,0,0,1],[0,0,1,0,0,2,0,0,3,0,0,0,4],[0,0,3,3,0,0,0,0,0]]) {
  assert.deepEqual(Array.from(api.removeEmulationPrevention(escapeRbsp(rbsp))),rbsp);
}
for(const malformed of [[0,0,3],[0,0,3,4],[0,0,0],[0,0,2]]) {
  assert.throws(()=>api.removeEmulationPrevention(Uint8Array.from(malformed)),/EPB/);
}
for(const rbsp of [[5,255],[5,8,1,2,128],[255],[5,0]]) {
  assert.throws(()=>api.extractAv2Sei([concat([6],rbsp)]),/SEI/);
}
assert.throws(()=>api.splitAnnexB(Uint8Array.from([0,0,1])),/NAL/);
assert.throws(()=>api.splitAnnexB(Uint8Array.from([8,0,0,1,6,128])),/Annex-B/);
const valid=packet();
const wrongUuid=valid.payload.slice();
const pos=wrongUuid.findIndex((value,index)=>String.fromCharCode(...wrongUuid.subarray(index,index+4))==='ENSC');
wrongUuid[pos]=0x58;
assert.throws(()=>api.parseAv2AccessUnit(valid.header,wrongUuid),/one AV2 SEI/);
''')

    def test_timestamp_output_alignment_bounded_map_and_stale_frames(self):
        self.run_js(r'''
const rendered=[], fallbacks=[], requests=[];
const stream=new api.Av2StreamDecoder({Decoder,Chunk,onFrame:(f,m)=>rendered.push(m.frame_index),
  onFallback:reason=>fallbacks.push(reason),onKeyframe:()=>requests.push(1)});
stream.accept(packet()); stream.accept(packet(1,140000,false));
const decoder=Decoder.instances.at(-1);
assert.equal(decoder.config.codec,'avc1.640028');
assert.equal(decoder.config.hardwareAcceleration,'no-preference');
assert.equal(decoder.chunks[0].timestamp,100000);
const later=frame(140000), earlier=frame(100000);
decoder.callbacks.output(later); decoder.callbacks.output(earlier);
assert.deepEqual(rendered,[1,0]); assert.equal(later.closed,1); assert.equal(earlier.closed,1);
assert.equal(stream.snapshot().seiMatched,2);
assert.equal(stream.snapshot().seiErrors,0);
stream.reset();
const stale=frame(100000); decoder.callbacks.output(stale);
assert.equal(stale.closed,1); assert.deepEqual(rendered,[1,0]);
assert.equal(decoder.state,'closed');
stream.accept(packet(0,100000,false)); assert.equal(stream.frames.size,0);
assert.equal(stream.snapshot().waitingForKeyframe,true);
stream.accept(packet(1,140000,true));
for(let index=2;index<90;index++) stream.accept(packet(index,100000+index*40000,false));
assert.ok(stream.frames.size<=64); assert.ok(stream.snapshot().recoveries>0);
assert.ok(requests.length>0); assert.deepEqual(fallbacks,[]);
stream.reset(); stream.accept(packet());
const active=Decoder.instances.at(-1), missing=frame(12345);
active.callbacks.output(missing);
assert.equal(missing.closed,1); assert.equal(stream.snapshot().seiErrors,1);
assert.equal(stream.snapshot().decoded,1); assert.equal(stream.snapshot().seiMatched,0);
assert.equal(stream.snapshot().waitingForKeyframe,true); assert.equal(active.state,'closed');
''')

    def test_pps_only_repeat_does_not_reset_continuous_decoder(self):
        self.run_js(r'''
const stream=new api.Av2StreamDecoder({Decoder,Chunk,onFrame:()=>{},
  onFallback:()=>assert.fail('Unexpected fallback')});
stream.accept(packet());
const decoder=Decoder.instances.at(-1);
const next=packet(1,140000,false);
next.payload=concat([0,0,0,1,0x68,0xee,0x3c],next.payload);
stream.accept(next);
assert.equal(stream.snapshot().recoveries,0);
assert.equal(stream.snapshot().waitingForKeyframe,false);
assert.equal(decoder.chunks.length,2);
assert.equal(decoder.chunks[1].type,'delta');
assert.equal(decoder.state,'configured');
''')

    def test_decoder_error_requests_idr_then_truthful_fallback(self):
        self.run_js(r'''
const reasons=[], requests=[];
const stream=new api.Av2StreamDecoder({Decoder,Chunk,onFrame:()=>assert.fail('Unexpected output'),
  onFallback:reason=>reasons.push(reason),onKeyframe:()=>requests.push(1)});
for(let i=0;i<3;i++) {
  stream.accept(packet(i,100000+i*40000,true));
  Decoder.instances.at(-1).callbacks.error(new Error('decode failed'));
}
assert.equal(stream.snapshot().decoderErrors,3);
assert.equal(reasons.length,1); assert.equal(requests.length,3);
assert.equal(stream.snapshot().fallback,true); assert.equal(stream.frames.size,0);
stream.accept(packet(3,220000,true)); assert.equal(reasons.length,1);
stream.reset(true); assert.equal(stream.snapshot().fallback,false);
''')

    def test_missing_decoder_sends_actual_mjpeg_control_without_rendering(self):
        self.run_js(r'''
av2Stream.accept(packet()); av2Stream.accept(packet(1,140000,true));
assert.deepEqual(messages,[{type:'stream_codec',stream_codec:'mjpeg'}]);
assert.equal(dom.streamCodecSelect.value,'mjpeg');
assert.equal(window.av2Performance().decodedFrames,0);
assert.equal(window.av2Performance().seiVerified,0);
assert.equal(window.av2Performance().fallback,true);
assert.equal(window.av2Performance().fallbackCount,1);
assert.equal(notices.length,1); assert.equal(events.length,1);
av2Stream.reset(); assert.equal(av2Stream.snapshot().fallback,true);
av2Stream.reset(true); av2Stream.accept(packet());
assert.equal(messages.length,2);
''', integration=True)


class Av2BridgeGatewayTests(unittest.TestCase):
    def test_p9_poll_and_control_keep_old_abi_and_native_counters(self):
        # Expose only this fixture's actual P9 exports, not automatically
        # generated mocks for every future native capability.
        lib = Mock(spec=[
            "rt_engine_create", "rt_engine_destroy", "rt_engine_last_error",
            "rt_engine_start", "rt_engine_pause", "rt_engine_resume",
            "rt_engine_step", "rt_engine_stop", "rt_engine_poll_latest_view",
            "rt_engine_poll_latest_view_p8", "rt_engine_poll_latest_view_p9",
            "rt_engine_poll_latest_packet", "rt_engine_set_model",
            "rt_engine_active_ep", "rt_engine_set_jpeg_quality",
            "rt_engine_set_stream_codec", "rt_engine_request_keyframe",
        ])
        lib.rt_engine_poll_latest_view_p16 = None
        lib.rt_engine_configure_p16 = None
        lib.rt_engine_poll_latest_view_p15 = None
        lib.rt_engine_configure_p15 = None
        lib.rt_engine_update_runtime_config = None
        lib.rt_engine_trigger_event_clip = None
        lib.rt_engine_poll_latest_view_p14 = None
        lib.rt_engine_configure_p14 = None
        lib.rt_engine_poll_latest_view_p13 = None
        lib.rt_engine_configure_p13 = None
        lib.rt_engine_step_async = None
        lib.rt_engine_poll_latest_view_p12 = None
        lib.rt_engine_poll_latest_view_p11 = None
        lib.rt_engine_poll_latest_view_p10 = None
        lib.rt_engine_configure_audio = None
        lib.rt_engine_set_audio_muted = None
        lib.rt_engine_create.return_value = 17
        lib.rt_engine_stop.return_value = 0
        lib.rt_engine_set_stream_codec.return_value = 0
        lib.rt_engine_request_keyframe.return_value = 0
        with patch.object(bridge, "_get_library", return_value=Mock(lib=lib)):
            core = bridge.CppCoreEngine("fixture.onnx", 2, 1, stream_codec="h264")
        self.addCleanup(core.destroy)
        self.assertIsInstance(core.telemetry(), bridge.RtTelemetryP9)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP8), 768)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP9), 832)
        core.set_stream_codec("mjpeg")
        core.request_keyframe()
        lib.rt_engine_set_stream_codec.assert_called_with(17, b"mjpeg")
        lib.rt_engine_request_keyframe.assert_called_once_with(17)
        pixels = (ctypes.c_uint8 * 6)(1, 2, 3, 4, 5, 6)

        def publish(handle, telemetry, tracks, track_capacity, track_count,
                    flows, flow_capacity, flow_count, view):
            snapshot = ctypes.cast(telemetry, ctypes.POINTER(bridge.RtTelemetryP9)).contents
            snapshot.stream_codec_label = b"libx264"
            snapshot.stream_bitrate_kbps = 432.5
            snapshot.sei_packets_injected = 7
            snapshot.stream_keyframe = 1
            ctypes.cast(view, ctypes.POINTER(bridge.RtFrameView))[0] = bridge.RtFrameView(pixels, 6, 6)
            return bridge.RT_RC_NEW_FRAME

        lib.rt_engine_poll_latest_view_p9.side_effect = publish
        self.assertIsNotNone(core.poll_latest_view())
        lib.rt_engine_poll_latest_view_p8.assert_not_called()
        self.assertEqual(core.stream_telemetry(), {
            "stream_codec_label": "libx264", "stream_bitrate_kbps": 432.5,
            "sei_packets_injected": 7, "rtp_packets_sent": 0, "stream_keyframe": True,
        })
        self.assertEqual(core.media_telemetry()["pts_us"], 0)
        with self.assertRaises(ValueError):
            core.set_stream_codec("vp9")

    def test_stream_fallback_and_keyframe_commands_forward_without_restart(self):
        engine = CompareEngine()
        native = Mock(packet_ended=False)
        native.poll_latest_packet.return_value = None
        engine._ctx.native_engine = native
        engine._ctx.state = "running"
        websocket = Mock(send_json=AsyncMock())
        asyncio.run(_handle_command(websocket, engine, {"action": "stream_codec", "stream_codec": "mjpeg"}))
        self.assertEqual(engine.get_snapshot()["stream_codec"], "mjpeg")
        native.set_stream_codec.assert_called_once_with("mjpeg")
        native.start.assert_not_called()
        native.stop.assert_not_called()
        self.assertEqual(websocket.send_json.call_args.args[0]["stream_codec"], "mjpeg")
        asyncio.run(_handle_command(websocket, engine, {"type": "config", "stream_codec": "h264"}))
        self.assertEqual(engine._ctx.stream_codec, "h264")
        asyncio.run(_handle_command(websocket, engine, {"type": "keyframe"}))
        native.request_keyframe.assert_called_once_with()
        asyncio.run(_handle_command(websocket, engine, {"type": "stream_codec", "stream_codec": "invalid"}))
        self.assertEqual(websocket.send_json.call_args.args[0]["type"], "error")
        self.assertEqual(engine._ctx.stream_codec, "h264")

    def test_start_honors_explicit_legacy_codec_and_default_is_h264(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = root / "model.onnx"
            model.touch()
            (root / "clip.mp4").touch()
            engine = CompareEngine(video_dir=root, model_path=model)
            self.assertEqual(engine._ctx.stream_codec, "h264")
            with patch("engine.web_server.threading.Thread"):
                engine.start("clip.mp4", stream_codec="mjpeg")
            self.assertEqual(engine._ctx.stream_codec, "mjpeg")
            engine._threads.clear()

    def test_rtav_bytes_are_forwarded_without_repacking(self):
        class PacketEngine:
            def __init__(self):
                self.packet = memoryview(b"RTAV\x02\0\0\0{}\0\0\0\x01\x65\x88")

            def get_snapshot(self):
                packet, self.packet = self.packet, None
                return {"state": "running", "active_engine": "cpp", "packet": packet, "version": 0}

            def stop(self):
                pass

        engine = PacketEngine()
        original = bytes(engine.packet)
        with TestClient(create_app(engine_factory=lambda: engine)) as client:
            with client.websocket_connect("/ws/compare") as websocket:
                self.assertEqual(websocket.receive_json()["type"], "hello")
                self.assertEqual(websocket.receive_json()["type"], "status")
                self.assertEqual(websocket.receive_bytes(), original)
