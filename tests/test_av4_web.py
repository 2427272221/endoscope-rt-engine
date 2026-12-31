"""AV-4 browser transport, cue playback and download behavior in deterministic Node runs."""
import shutil
import subprocess
import unittest
from pathlib import Path


JS = Path(__file__).resolve().parents[1] / "web/app.js"

NODE_SETUP = r'''
const assert = require('node:assert/strict');
const elements = new Map(), downloads = [], blobs = [], contexts = [];
class Element {
  constructor() { this.checked=true;this.value='cpp';this.dataset={};this.style={setProperty(){}};
    this.children=[];this.listeners={};this.attributes={};this.textContent='';this.disabled=false;this.options=[]; }
  get parentElement(){return this;}
  get previousElementSibling(){return this;}
  get firstChild(){return this.children[0];}
  addEventListener(name, callback){this.listeners[name]=callback;}
  querySelector(){return new Element();}
  querySelectorAll(){return [];}
  setAttribute(name, value){this.attributes[name]=value;}
  toggleAttribute(){}
  append(...values){this.children.push(...values);}
  appendChild(value){this.children.push(value);}
  remove(){}
  replaceChildren(...values){this.children=values;this.options=values;}
  insertRow(){return {insertCell:()=>new Element()};}
  click(){if(this.download)downloads.push(this.download);else if(!this.disabled)return this.listeners.click?.();}
}
class Option {
  constructor(text, value){this.text=text;this.value=value;}
}
class FakeContext {
  constructor(){this.currentTime=10;this.state='suspended';this.destination={};this.sources=[];this.buffers=[];contexts.push(this);}
  resume(){this.state='running';return Promise.resolve();}
  createBuffer(channels, length, rate){
    assert.equal(channels,1);
    const data=new Float32Array(length), buffer={sampleRate:rate,getChannelData:()=>data};
    this.buffers.push(buffer);return buffer;
  }
  createBufferSource(){
    const source={connect(){this.connected=true;},disconnect(){this.connected=false;},
      start(when){this.when=when;},stop(){this.stopped=true;}};
    this.sources.push(source);return source;
  }
}
const document={getElementById:id=>{if(!elements.has(id))elements.set(id,new Element());return elements.get(id);},
  querySelectorAll:()=>[],createElement:()=>new Element(),addEventListener(){},body:new Element()};
const window={location:{origin:'http://localhost:1001'},requestAnimationFrame(){},addEventListener(){},
  setTimeout:()=>1,clearTimeout(){},AudioContext:FakeContext};
let WebSocket=class {
  static OPEN=1;static CONNECTING=0;
  constructor(){this.readyState=1;}
  send(){}
};
URL.createObjectURL=blob=>{blobs.push(blob);return 'blob:'+blobs.length;};
URL.revokeObjectURL=()=>{};
function envelope({samples=[32767,-32768,16000,0],pts=40000,legacy=false,patch={},protocol='RTAV',unaligned=false}={}) {
  const video=protocol==='RTFR'?new Uint8Array([255,216,255,217]):new Uint8Array([0,0,1,101,37]);
  const audio=new Uint8Array(legacy?0:samples.length*2), pcm=new DataView(audio.buffer);
  for(let i=0;i<audio.length/2;i++)pcm.setInt16(i*2,samples[i],true);
  const header={frame_index:pts/40000,pts_us:pts,telemetry:{audio_pts_us:999999},tracks:[],flow_vectors:[],
    payload_bytes:video.length+audio.length,...(legacy?{}:{video_bytes:video.length,audio_bytes:audio.length,
      audio_sample_rate:48000,audio_pts_us:pts}),...patch};
  let text=new TextEncoder().encode(JSON.stringify(header));
  if(unaligned)while((8+text.length+video.length)%2!==1){header.pad=(header.pad||'')+' ';text=new TextEncoder().encode(JSON.stringify(header));}
  const bytes=new Uint8Array(8+text.length+video.length+audio.length);
  bytes.set(new TextEncoder().encode(protocol));new DataView(bytes.buffer).setUint32(4,text.length,true);
  bytes.set(text,8);bytes.set(video,8+text.length);bytes.set(audio,8+text.length+video.length);
  return bytes.buffer;
}
'''


@unittest.skipUnless(shutil.which("node"), "Node required for actual AV-4 browser JavaScript tests")
class Av4JavascriptTests(unittest.TestCase):
    @staticmethod
    def run_app(body):
        source = JS.read_text(encoding="utf-8")
        marker = "\n  init();\n})();"
        if marker not in source:
            raise AssertionError("Cockpit initializer boundary changed")
        injected = "\n(async()=>{\n" + body + "\n})().catch(error=>{console.error(error);process.exitCode=1;});\n})();"
        result = subprocess.run(["node", "--unhandled-rejections=strict", "-"],
                                input=NODE_SETUP + source.replace(marker, injected),
                                text=True, encoding="utf-8", capture_output=True, timeout=10)
        if result.returncode or result.stderr:
            raise AssertionError(result.stderr or result.stdout)

    def test_pcm_envelope_roundtrip_zero_copy_legacy_and_malformed(self):
        self.run_app(r'''
const parse=window.av4.parseStreamEnvelope;
const buffer=envelope({unaligned:true}), packet=parse(buffer);
assert.equal(packet.protocol,'RTAV');assert.equal(packet.payload.length,13);
assert.equal(packet.video.length,5);assert.equal(packet.audio.length,8);
assert.equal(packet.audio.byteOffset%2,1);
for(const bytes of [packet.payload,packet.video,packet.audio])assert.equal(bytes.buffer,buffer);
assert.deepEqual([...packet.video],[0,0,1,101,37]);
const pcm=new DataView(packet.audio.buffer,packet.audio.byteOffset,packet.audio.byteLength);
assert.deepEqual(Array.from({length:4},(_,i)=>pcm.getInt16(i*2,true)),[32767,-32768,16000,0]);
packet.audio[0]=0;assert.equal(new Uint8Array(buffer)[packet.audio.byteOffset],0);
for(const protocol of ['RTAV','RTFR']){
  const old=parse(envelope({legacy:true,protocol}));
  assert.equal(old.audio.length,0);assert.equal(old.video.length,old.payload.length);
}
for(const patch of [{payload_bytes:5},{audio_bytes:7},{audio_bytes:-2},{video_bytes:4},
  {video_bytes:5.5},{audio_bytes:'8'},{audio_sample_rate:0},{audio_sample_rate:7999},
  {audio_sample_rate:192001},{audio_sample_rate:48000.5},{audio_sample_rate:null},
  {tracks:{}},{frame_index:0.5},{frame_index:-1},{telemetry:1},{audio_pts_us:'40000'},
  {audio_pts_us:-1}])assert.throws(()=>parse(envelope({patch})));
assert.throws(()=>parse(envelope({legacy:true,patch:{audio_bytes:0}})));
assert.throws(()=>parse(envelope({protocol:'RTFR'})));
assert.throws(()=>parse(buffer.slice(0,-1)));
assert.throws(()=>parse(new ArrayBuffer(8)));
assert.throws(()=>parse(new Uint8Array(buffer)));
const noAudio=parse(envelope({samples:[]}));assert.equal(noAudio.audio.length,0);
assert.ok(Object.isFrozen(window.av4));
''')

    def test_clinical_pcm_requires_gesture_unaligned_samples_and_immediate_mute(self):
        self.run_app(r'''
const player=new window.av4.Av4CuePlayer(), packet=window.av4.parseStreamEnvelope(envelope({unaligned:true}));
assert.equal(player.accept(packet),false);assert.equal(contexts.length,0);
assert.equal(player.snapshot().muted,true);
assert.equal(await player.activate(),true);
assert.equal(player.accept(packet),true);
const context=contexts[0], source=context.sources[0];
assert.deepEqual([...source.buffer.getChannelData(0)],[32767/32768,-1,16000/32768,0]);
assert.equal(source.buffer.sampleRate,48000);assert.equal(source.connected,true);
assert.ok(source.when>context.currentTime);assert.ok(source.when-context.currentTime<0.1);
assert.equal(player.snapshot().scheduledSamples,4);assert.equal(player.snapshot().queuedSources,1);
player.mute();assert.equal(source.stopped,true);assert.equal(source.connected,false);
assert.equal(player.snapshot().queuedSources,0);assert.equal(player.snapshot().aheadSeconds,0);
assert.equal(player.accept(packet),false);assert.equal(context.sources.length,1);
for(let i=0;i<3;i++){
  assert.equal(await player.activate(),true);assert.equal(player.accept(packet),true);
  player.mute();assert.equal(player.snapshot().queuedSources,0);
}
assert.equal(contexts.length,1,'Repeated activation reuses the audio context');
await player.activate();
const silent=window.av4.parseStreamEnvelope(envelope({samples:[0,0,0,0]}));
const before=context.sources.length;assert.equal(player.accept(silent),false);
assert.equal(context.sources.length,before,'Zero PCM does not create playback sources');
assert.ok(Object.isFrozen(player.snapshot()));
''')

    def test_jitter_queue_discontinuity_overflow_pause_and_reset_are_bounded(self):
        self.run_app(r'''
const player=new window.av4.Av4CuePlayer({maxSources:4}), parse=window.av4.parseStreamEnvelope;
await player.activate();const context=contexts[0], cue=Array(1920).fill(4096);
for(let i=1;i<=50;i++){
  player.accept(parse(envelope({pts:i*40000,samples:cue})));
  assert.ok(player.snapshot().queuedSources<=4);
  assert.ok(player.snapshot().aheadSeconds<=0.35+1e-9);
}
assert.ok(player.snapshot().dropped>0);assert.ok(context.sources.some(source=>source.stopped));
const queued=context.sources.filter(source=>source.connected);
player.accept(parse(envelope({pts:0,samples:cue})));
assert.ok(queued.every(source=>source.stopped),'PTS rewind stops the old timeline');
const prior=context.sources.at(-1);
player.accept(parse(envelope({pts:1000000,samples:cue})));
assert.equal(prior.stopped,true,'Large forward discontinuity resets the clock');
player.setPaused(true);const count=context.sources.length;
assert.equal(player.accept(parse(envelope({pts:1040000,samples:cue}))),false);
assert.equal(context.sources.length,count);assert.equal(player.snapshot().queuedSources,0);
player.setPaused(false);assert.equal(player.accept(parse(envelope({pts:1080000,samples:cue}))),true);
player.reset('reconnect');assert.equal(player.snapshot().queuedSources,0);
assert.equal(player.snapshot().aheadSeconds,0);
assert.equal(player.accept(parse(envelope({pts:0,samples:cue}))),true);
context.currentTime+=1;
player.accept(parse(envelope({pts:40000,samples:cue})));
assert.equal(player.snapshot().queuedSources,1,'Expired sources do not accumulate');
player.reset();
assert.equal(player.accept(parse(envelope({pts:80000,samples:Array(48000).fill(1)}))),false);
assert.equal(player.snapshot().queuedSources,0,'Oversized cue is dropped, not buffered');
''')

    def test_unsupported_rejected_blocked_and_cancelled_activation_stay_silent(self):
        self.run_app(r'''
const parse=window.av4.parseStreamEnvelope, packet=parse(envelope());
const unsupported=new window.av4.Av4CuePlayer({Context:null});
assert.equal(await unsupported.activate(),false);assert.equal(unsupported.snapshot().reason,'unsupported');
assert.equal(unsupported.accept(packet),false);assert.equal(contexts.length,0);
class Rejected extends FakeContext {resume(){return Promise.reject(new Error('policy'));}}
class Blocked extends FakeContext {resume(){return Promise.resolve();}}
class Failed extends FakeContext {constructor(){super();throw new Error('disabled');}}
for(const Context of [Rejected,Blocked,Failed]){
  const player=new window.av4.Av4CuePlayer({Context});
  assert.equal(await player.activate(),false);assert.equal(player.snapshot().muted,true);
  assert.equal(player.accept(packet),false);assert.equal(player.snapshot().queuedSources,0);
}
let finish;
class Delayed extends FakeContext {resume(){return new Promise(resolve=>{finish=()=>{this.state='running';resolve();};});}}
const pending=new window.av4.Av4CuePlayer({Context:Delayed});
const activation=pending.activate();assert.equal(pending.snapshot().pending,true);
assert.equal(pending.accept(packet),false);pending.mute();finish();
assert.equal(await activation,false);assert.equal(pending.snapshot().muted,true);
assert.equal(pending.accept(packet),false);assert.equal(pending.snapshot().scheduledSamples,0);
await new Promise(resolve=>setImmediate(resolve));
''')

    def test_button_status_packet_dispatch_and_native_controls_are_independent(self):
        self.run_app(r'''
const messages=[];
socket={readyState:1,send:text=>messages.push(JSON.parse(text))};socketConnected=true;
clearTelemetry();bindEvents();updateButtons();
handleStatus({state:'idle',audio_muted:false,available_models:[]});
assert.equal(window.av4AudioState().enabled,false);assert.equal(contexts.length,0);
assert.equal(window.av4AudioState().initialized,false);
assert.equal(dom.audioCueState.textContent,'Mute');
await dom.audioMuteBtn.click();
assert.deepEqual(messages.at(-1),{action:'audio_mute',muted:false});
handleAck({action:'audio_mute',audio_muted:false});applyState('running');
assert.equal(window.av4AudioState().enabled,true);
assert.equal(window.av4AudioState().initialized,true);
let decoderPayload;
av2Stream.accept=packet=>{decoderPayload=packet.payload;assert.equal(packet.audio,undefined);};
const packet=envelope({unaligned:true});handleMessage(packet);
assert.deepEqual([...decoderPayload],[0,0,1,101,37]);
assert.equal(decoderPayload.buffer,packet);
assert.equal(window.av4AudioState().scheduledSamples,4,'Audio is scheduled independently of video decode output');
const source=contexts[0].sources[0];
commandPending=true;updateButtons();assert.equal(dom.audioMuteBtn.disabled,false);
const muted=dom.audioMuteBtn.click();assert.equal(source.stopped,true,'Mute stops synchronously before native acknowledgment');
assert.equal(window.av4AudioState().queuedSources,0);await muted;
assert.deepEqual(messages.at(-1),{action:'audio_mute',muted:true});
handleAck({action:'audio_mute',audio_muted:false});
assert.equal(window.av4AudioState().enabled,false,'Late unmute ack cannot enable browser');
await dom.audioMuteBtn.click();handleAck({action:'audio_mute',audio_muted:false});
handleMessage(envelope({pts:80000}));
assert.ok(window.av4AudioState().queuedSources>0);
requestPauseToggle();assert.equal(window.av4AudioState().queuedSources,0);
clearTelemetry();assert.equal(window.av4AudioState().queuedSources,0);
assert.equal(Object.isFrozen(window.av4AudioState()),true);
assert.equal(Object.getOwnPropertyDescriptor(window,'av4AudioState').writable,false);
''')

    def test_real_dcm_download_type_filename_errors_and_qc(self):
        self.run_app(r'''
socketConnected=true;latest.right={frame_index:0};bindEvents();updateButtons();
const requests=[], bytes=new Uint8Array(132);bytes.set(new TextEncoder().encode('DICM'),128);
globalThis.fetch=async(url,options)=>{requests.push({url,options});
  if(url.endsWith('/api/cases'))return {ok:true,json:async()=>({active_case_id:'',cases:[]})};
  return {ok:true,headers:new Headers({'Content-Type':'application/dicom','Content-Disposition':'attachment; filename="endoscope_keyframe_sc.dcm"'}),
  blob:async()=>new Blob([bytes],{type:'application/dicom'})};};
await dom.dicomExportBtn.click();
assert.deepEqual(downloads,['endoscope_keyframe_sc.dcm']);
assert.ok(requests[0].url.endsWith('/api/export/dicom'));assert.equal(requests[0].options.method,'GET');
assert.ok(requests[1].url.endsWith('/api/cases'));
assert.equal(blobs[0].type,'application/dicom');
assert.equal(new TextDecoder().decode((await blobs[0].arrayBuffer()).slice(128)),'DICM');
assert.ok(dom.notice.textContent.includes('not for clinical assessment'));
for(const response of [{ok:false,status:503},{ok:true,headers:new Headers({'content-type':'text/html'})},
  {ok:true,headers:new Headers({'content-type':'application/dicom'}),blob:async()=>new Blob([])}]){
  globalThis.fetch=async()=>response;await dom.dicomExportBtn.click();
  assert.equal(downloads.length,1);assert.equal(dom.notice.dataset.level,'error');
  assert.equal(dom.dicomExportBtn.disabled,false);
}
updateInspectorMetrics({clock_domain:'FILE_PTS',osd_enabled:true,osd_compose_ms:1.5});
assert.equal(dom.clockDomain.textContent,'FILE_PTS');assert.equal(dom.nativeOsd.textContent,'ON / 1.5 ms');
updateInspectorMetrics({clock_domain:'LIVE_MASTER',osd_enabled:false,osd_compose_ms:0});
assert.equal(dom.clockDomain.textContent,'LIVE_MASTER');assert.equal(dom.nativeOsd.textContent,'OFF / 0.0 ms');
updateInspectorMetrics({});assert.equal(dom.clockDomain.textContent,'--');assert.equal(dom.nativeOsd.textContent,'--');
''')


if __name__ == "__main__":
    unittest.main()
