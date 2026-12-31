"""AV9 shipped WebCodecs decoder, recovery and P16 offline-report consumers."""
import shutil
import unittest

import test_av2_web
import test_av4_web


@unittest.skipUnless(shutil.which("node"), "Node required for actual AV9 browser consumers")
class Av9DecoderTests(unittest.TestCase):
    run_js = staticmethod(test_av2_web.Av2JavascriptTests.run_js)

    def test_native_fields_win_and_first_parameterized_idr_is_submitted_immediately(self):
        self.run_js(r'''
const rendered=[], fallbacks=[];
const stream=new api.Av2StreamDecoder({Decoder,Chunk,onFrame:(f,m)=>rendered.push([f.timestamp,m]),
 onFallback:reason=>fallbacks.push(reason)});
const first=packet(0,100000,true);
Object.assign(first.header,{avc_codec_string:'avc1.640029',is_keyframe:1,keyframe:false,codec:'avc1.42001e'});
const parsed=api.parseAv2AccessUnit(first.header,first.video);
assert.equal(parsed.codec,'avc1.640029');assert.equal(parsed.keyframe,true);
stream.accept(first);
const decoder=Decoder.instances.at(-1);
assert.deepEqual(decoder.config,{codec:'avc1.640029',optimizeForLatency:true,hardwareAcceleration:'no-preference'});
assert.equal(decoder.chunks.length,1,'The first SPS/PPS IDR must not wait for a later keyframe');
assert.equal(decoder.chunks[0].type,'key');assert.equal(decoder.chunks[0].timestamp,100000);
assert.equal(decoder.chunks[0].data,first.payload,'Annex-B input remains zero-copy');
assert.equal(stream.snapshot().firstSubmittedFrame,0);assert.equal(stream.snapshot().submitted,1);
assert.equal(stream.snapshot().configured,1);assert.equal(stream.snapshot().activePath,'--','Configuration is not decoded output');
const output=frame(100000);decoder.callbacks.output(output);
assert.equal(output.closed,1);assert.deepEqual(rendered,[[100000,metadata()]]);
assert.equal(stream.snapshot().activePath,'WebCodecs H264+SEI');
assert.equal(stream.snapshot().firstDecodedFrame,0);assert.equal(stream.snapshot().seiMatched,1);
assert.deepEqual(fallbacks,[]);
const next=packet(1,140000,false);
Object.assign(next.header,{avc_codec_string:'avc1.640029',is_keyframe:0,keyframe:true});
stream.accept(next);assert.equal(decoder.chunks[1].type,'delta');assert.equal(stream.snapshot().recoveries,0);
const mismatched=packet(2,180000,true);mismatched.header.is_keyframe=false;
assert.throws(()=>api.parseAv2AccessUnit(mismatched.header,mismatched.payload),/alignment/);
''')

    def test_legacy_dynamic_sps_stale_hint_and_missing_parameters_recover_without_fallback(self):
        self.run_js(r'''
let requested=0;
const stream=new api.Av2StreamDecoder({Decoder,Chunk,onFrame(){},onFallback:()=>assert.fail('Unexpected fallback'),
 onKeyframe:()=>requested++});
const incomplete=packet();
incomplete.payload=concat(...api.splitAnnexB(incomplete.payload).filter(nal=>(nal[0]&31)!==8).map(nal=>concat([0,0,1],nal)));
stream.accept(incomplete);assert.equal(Decoder.instances.length,0);assert.equal(stream.snapshot().submitted,0);
assert.equal(stream.snapshot().waitingForKeyframe,true);assert.equal(requested,1);
stream.accept(packet(1,140000,true));const decoder=Decoder.instances.at(-1);
assert.equal(decoder.config.codec,'avc1.640028','Legacy profile comes from real SPS, not the stale legacy hint');
stream.accept(packet(2,180000,false));assert.equal(decoder.chunks.length,2);
assert.equal(stream.snapshot().recoveries,0,'Legacy codec hint on P frames must not reset SPS configuration');
const raw=packet(3,220000,false);delete raw.header.keyframe;
assert.equal(api.parseAv2AccessUnit(raw.header,raw.payload).keyframe,false,'NALs remain authoritative without a legacy flag');
stream.accept(raw);assert.equal(decoder.chunks.length,3);
for(let i=4;i<9;i++){
 const corrupt=packet(i,100000+i*40000,true);corrupt.header.pts_us++;
 stream.accept(corrupt);
}
assert.equal(stream.snapshot().seiErrors,5);assert.equal(stream.snapshot().decoderErrors,0);
assert.equal(stream.snapshot().fallback,false);assert.ok(requested>=6);
stream.accept(packet(9,460000,true));assert.equal(Decoder.instances.at(-1).chunks.length,1);
assert.equal(stream.snapshot().submitted,4);
''')

    def test_repeated_configuration_and_decode_exceptions_are_the_only_error_fallback(self):
        self.run_js(r'''
for(const phase of ['configure','decode']){
 class Failing extends Decoder {
  configure(config){if(phase==='configure'){const error=new Error('temporarily unsupported');error.name='NotSupportedError';throw error;}super.configure(config);}
  decode(chunk){if(phase==='decode')throw new Error('decode failure');super.decode(chunk);}
 }
 const reasons=[], requests=[];
 const stream=new api.Av2StreamDecoder({Decoder:Failing,Chunk,onFrame:()=>assert.fail('No fake frames'),
  onFallback:reason=>reasons.push(reason),onKeyframe:()=>requests.push(1)});
 for(let index=0;index<3;index++){
  stream.accept(packet(index,100000+index*40000,true));
  assert.equal(stream.snapshot().decoderErrors,index+1);
  assert.equal(stream.snapshot().fallback,index===2,'A single NotSupportedError must request recovery, not fallback');
 }
 assert.equal(reasons.length,1);assert.equal(requests.length,3);
 assert.equal(stream.snapshot().fallbackCount,1);assert.equal(stream.snapshot().pendingFrames,0);
 assert.equal(stream.snapshot().activePath,'--','A fallback request does not prove received MJPEG');
 stream.accept(packet(3,220000,true));assert.equal(reasons.length,1);
}
''')

    def test_success_resets_exception_streak_and_backpressure_still_requests_idr(self):
        self.run_js(r'''
const reasons=[], requests=[];
const stream=new api.Av2StreamDecoder({Decoder,Chunk,onFrame(){},onFallback:reason=>reasons.push(reason),
 onKeyframe:()=>requests.push(1)});
for(let i=0;i<2;i++){
 stream.accept(packet(i,100000+i*40000,true));Decoder.instances.at(-1).callbacks.error(new Error('failed'));
}
stream.accept(packet(2,180000,true));const good=Decoder.instances.at(-1);
good.callbacks.output(frame(180000));good.callbacks.error(new Error('new failure'));
assert.equal(stream.snapshot().fallback,false);assert.equal(stream.snapshot().decoderErrors,3);
stream.accept(packet(3,220000,true));const queued=Decoder.instances.at(-1);queued.decodeQueueSize=8;
stream.accept(packet(4,260000,false));
assert.equal(queued.state,'closed');assert.equal(stream.snapshot().waitingForKeyframe,true);
assert.equal(stream.snapshot().pendingFrames,0);assert.ok(stream.snapshot().dropped>=2);
stream.accept(packet(5,300000,true));const resumed=Decoder.instances.at(-1);
assert.equal(resumed.chunks[0].timestamp,300000);assert.equal(resumed.chunks[0].type,'key');
const stale=frame(220000);queued.callbacks.output(stale);assert.equal(stale.closed,1);
assert.equal(stream.snapshot().seiMatched,1);assert.deepEqual(reasons,[]);assert.ok(requests.length>=4);
''')

    def test_absent_webcodecs_requests_fallback_once_without_configuration_or_output(self):
        self.run_js(r'''
for(const missing of [{Decoder:null,Chunk},{Decoder,Chunk:null}]){
 const reasons=[];
 const stream=new api.Av2StreamDecoder({...missing,onFrame:()=>assert.fail('No decoder output'),
  onFallback:reason=>reasons.push(reason)});
 stream.accept(packet());stream.accept(packet(1,140000,true));
 assert.equal(reasons.length,1);assert.match(reasons[0],/unavailable/);
 assert.equal(stream.snapshot().fallback,true);assert.equal(stream.snapshot().submitted,0);
 assert.equal(stream.snapshot().configured,0);assert.equal(stream.snapshot().decoded,0);
 assert.equal(stream.snapshot().activePath,'--');assert.equal(stream.snapshot().fallbackCount,1);
}
''')


@unittest.skipUnless(shutil.which("node"), "Node required for actual AV9 cockpit/report consumers")
class Av9BrowserTests(unittest.TestCase):
    run_app = staticmethod(test_av4_web.Av4JavascriptTests.run_app)

    def test_active_path_tracks_actual_decoder_and_packets_not_codec_acknowledgements(self):
        fixtures = test_av2_web.JS_FIXTURES[test_av2_web.JS_FIXTURES.index("const api ="):]
        self.run_app(fixtures + r'''
rightView={update(){},updateVideoFrame(){},updatePacket(){},reset(){}};clearTelemetry();
av2Stream.Decoder=Decoder;av2Stream.Chunk=Chunk;
handleAck({action:'stream_codec',stream_codec:'h264'});
assert.equal(dom.streamDecoder.textContent,'--');
const input=packet();input.header.is_keyframe=true;input.header.avc_codec_string='avc1.640028';
av2Stream.accept(input);assert.equal(dom.streamDecoder.textContent,'--');
Decoder.instances.at(-1).callbacks.output(frame(100000));
assert.equal(dom.streamDecoder.textContent,'WebCodecs H264+SEI');
assert.equal(window.av2Performance().decodedFrames,1);assert.equal(window.av2Performance().seiVerified,1);
assert.equal(window.av2Performance().firstSubmittedFrame,0);assert.equal(window.av2Performance().firstDecodedFrame,0);
handleAck({action:'stream_codec',stream_codec:'mjpeg'});
assert.equal(dom.streamDecoder.textContent,'WebCodecs H264+SEI','An ack cannot pretend MJPEG arrived');
handlePacket(envelope({protocol:'RTFR',legacy:true,pts:40000}));
assert.equal(dom.streamDecoder.textContent,'MJPEG Fallback');
handleAck({action:'stream_codec',stream_codec:'h264'});
assert.equal(dom.streamDecoder.textContent,'MJPEG Fallback','An ack cannot pretend H264 decoded');
av2Stream.accept(packet(2,180000,true));Decoder.instances.at(-1).callbacks.output(frame(180000));
assert.equal(dom.streamDecoder.textContent,'WebCodecs H264+SEI');
av2Stream.useMjpeg('repeated decoder error');
assert.equal(dom.streamDecoder.textContent,'WebCodecs H264+SEI','A requested fallback is not an active decoder');
handleAck({action:'stream_codec',stream_codec:'h264'});
assert.equal(window.av2Performance().fallback,false,'Explicit H264 retry clears the fallback latch');
av2Stream.accept(packet());assert.equal(Decoder.instances.at(-1).chunks.length,1);
''')

    def test_p16_telemetry_drives_ui_history_and_actual_offline_downloads(self):
        self.run_app(r'''
echartsSourceReady=Promise.resolve('');rightView={update(){},reset(){}};clearTelemetry();bindEvents();
const data={avc_codec_string:'avc1.640028',rtsp_sessions_reaped:2,rtcp_nack_received:7,
 rtp_retransmitted_packets:11,shm_frames_published:1099511627783};
handleFrame({right:{...data,frame_index:0,e2e_latency_ms:12}});
assert.equal(dom.avcCodecString.textContent,data.avc_codec_string);assert.equal(dom.rtspSessionsReaped.textContent,'2');
assert.equal(dom.rtcpNackReceived.textContent,'7');assert.equal(dom.rtpRetransmittedPackets.textContent,'11');
assert.equal(dom.shmFramesPublished.textContent,formatInteger(data.shm_frames_published));
assert.deepEqual(sessionTelemetry[0].av9,data);
await dom.dicomSrBtn.click();await dom.exportBtn.click();
assert.deepEqual(downloads,['research-dicom-sr.json','endoscope-summary.html']);
const sr=JSON.parse(await blobs[0].text()),html=await blobs[1].text();
assert.deepEqual(sr.NativeTransportReliability,data);
const group=sr.ContentSequence[1].ContentSequence.find(item=>item.ConceptName==='Native codec and transport reliability');
assert.equal(group.ContentSequence[0].TextValue,'avc1.640028');
assert.deepEqual(group.ContentSequence.slice(1).map(item=>item.NumericValue),[2,7,11,1099511627783]);
for(const token of ['AVC codec string: avc1.640028','RTSP sessions reaped: 2','RTCP NACK received: 7',
 'RTP retransmitted packets: 11',`Shared-memory frames published: ${formatInteger(data.shm_frames_published)}`])assert.ok(html.includes(token),token);
assert.ok(html.includes("connect-src 'none'"));assert.ok(!/<(?:script|link|img)[^>]+(?:src|href)\s*=\s*["']https?:/i.test(html));
const history=html.match(/<table><thead><tr><th>Frame<\/th>.*?<\/table>/s)[0];
const row=history.match(/<tbody><tr>(.*?)<\/tr><\/tbody>/s)[1];
assert.equal((row.match(/<td>/g)||[]).length,(history.match(/<th>/g)||[]).length,'P16 frame-history cells align with headers');
handleFrame({right:{frame_index:1,e2e_latency_ms:13}});
for(const id of ['avcCodecString','rtspSessionsReaped','rtcpNackReceived','rtpRetransmittedPackets','shmFramesPublished']){
 assert.equal(dom[id].textContent,'--',id);
}
assert.deepEqual(sessionTelemetry[0].av9,data,'Later legacy frames cannot overwrite prior P16 samples');
assert.ok(Object.values(buildDicomSr({},[]).NativeTransportReliability).every(value=>value===null));
clearTelemetry();assert.equal(dom.shmFramesPublished.textContent,'--');
''')

    def test_p16_invalid_values_are_missing_and_never_injected_into_reports(self):
        self.run_app(r'''
for(const source of [null,{},
 {avc_codec_string:'<script>PRIVATE</script>',rtsp_sessions_reaped:-1,rtcp_nack_received:'7',
  rtp_retransmitted_packets:NaN,shm_frames_published:Number.MAX_SAFE_INTEGER+1},
 {avc_codec_string:'avc1.640028\nPRIVATE',rtsp_sessions_reaped:1.5,rtcp_nack_received:Infinity,
  rtp_retransmitted_packets:null,shm_frames_published:false}]){
 const values=av9Snapshot(source);assert.ok(Object.values(values).every(value=>value===null));
 const report=buildAv9Report(source);assert.ok(!report.includes('PRIVATE'));assert.ok(!report.includes('NaN'));
 assert.ok(Object.values(buildDicomSr(source||{},[]).NativeTransportReliability).every(value=>value===null));
}
const zero={avc_codec_string:'avc1.42E01E',rtsp_sessions_reaped:0,rtcp_nack_received:0,
 rtp_retransmitted_packets:0,shm_frames_published:0};
assert.deepEqual(av9Snapshot(zero),zero,'Measured zero is not unavailable');
''')

    def test_p16_final_health_refresh_preserves_frame_history(self):
        self.run_app(r'''
rightView={update(){},reset(){}};socketConnected=true;appState='running';clearTelemetry();
const first={avc_codec_string:'avc1.640028',rtsp_sessions_reaped:0,rtcp_nack_received:1,
 rtp_retransmitted_packets:2,shm_frames_published:3};
handleFrame({right:{...first,frame_index:0,e2e_latency_ms:12}});appState='finished';
const final={...first,rtsp_sessions_reaped:2,rtcp_nack_received:4,rtp_retransmitted_packets:5,shm_frames_published:6};
globalThis.fetch=async()=>({ok:true,json:async()=>({...final,available:true,native:true})});
await refreshAv8Health();assert.equal(dom.rtspSessionsReaped.textContent,'2');assert.equal(dom.shmFramesPublished.textContent,'6');
assert.deepEqual(av9Snapshot(latest.right),final);assert.deepEqual(sessionTelemetry[0].av9,first);
''')


if __name__ == "__main__":
    unittest.main()
