"""AV-14 acceleration readouts, local downloads and live interval updates."""
import shutil
import unittest

import test_av4_web


@unittest.skipUnless(shutil.which("node"), "Node required for cockpit consumers")
class Av14BrowserTests(unittest.TestCase):
    run_app = staticmethod(test_av4_web.Av4JavascriptTests.run_app)

    def test_processed_frame_rate_and_direct_path_reach_offline_downloads(self):
        self.run_app(r'''
rightView={update(){},reset(){}};clearTelemetry();bindEvents();echartsSourceReady=Promise.resolve('');
const data={detect_interval:'auto',frames_processed:16,infer_skipped_frames:5,
 track_feature_reused_frames:11,yuv_direct_preprocess_active:true};
handleFrame({right:{...data,frame_index:99,e2e_latency_ms:12,yuv_simd_active:false,gpu_preprocess_active:false}});
assert.equal(dom.framesProcessed.textContent,'16');assert.equal(dom.inferSkippedFrames.textContent,'5');
assert.equal(dom.trackFeatureReusedFrames.textContent,'11');assert.equal(dom.trackFeatureReuseRate.textContent,'68.75 %');
assert.equal(dom.activeDetectInterval.textContent,'Auto');assert.equal(dom.yuvDirectPreprocess.textContent,'ON');
await dom.dicomSrBtn.click();await dom.exportBtn.click();
const sr=JSON.parse(await blobs[0].text()),html=await blobs[1].text();
for(const [field,value] of Object.entries(data))assert.equal(sr[field],value,field);
assert.equal(sr.track_feature_reuse_rate_pct,68.75);
const items=sr.ContentSequence[1].ContentSequence.find(g=>g.ConceptName==='Detection and tracking acceleration').ContentSequence;
const rate=items.find(item=>item.ConceptName==='Feature reuse rate per processed frame');
assert.equal(rate.NumericValue,68.75);assert.equal(rate.Unit,'%');
assert.equal(items.find(item=>item.ConceptName==='YUV direct preprocessing active').NumericValue,1);
for(const text of ['Detection interval: Auto','Frames processed: 16','Inference skipped: 5',
 'Feature reuse frames: 11','Feature reuse rate: 68.75 %','YUV direct to NCHW: ON',"connect-src 'none'"]){
 assert.ok(html.includes(text),text);
}
assert.doesNotMatch(html,/<(?:script|img|link)\b[^>]*(?:src|href)=["']https?:/i);
''')

    def test_no_fabricated_rates_or_active_path_on_legacy_and_invalid_frames(self):
        self.run_app(r'''
socketConnected=true;appState='running';rightView={update(){},reset(){}};clearTelemetry();
const data={detect_interval:1,frames_processed:3,infer_skipped_frames:0,
 track_feature_reused_frames:0,yuv_direct_preprocess_active:0};
handleFrame({right:{...data,frame_index:2,e2e_latency_ms:12}});
assert.equal(dom.detectIntervalSelect.disabled,false);assert.equal(dom.trackFeatureReuseRate.textContent,'0.00 %');
assert.equal(dom.inferSkippedFrames.textContent,'0');assert.equal(dom.yuvDirectPreprocess.textContent,'OFF');
assert.equal(buildDicomSr(data,[]).yuv_direct_preprocess_active,false);
handleFrame({right:{frame_index:3,e2e_latency_ms:14,active_conf_threshold:.25,yuv_simd_active:true}});
assert.equal(dom.detectIntervalSelect.disabled,true);assert.equal(dom.trackFeatureReuseRate.textContent,'-- %');
assert.equal(dom.yuvDirectPreprocess.textContent,'--');assert.equal(dom.inferSkippedFrames.textContent,'--');
assert.equal(dom.confidenceRange.disabled,false);
for(const frames_processed of [undefined,null,0,-1,1,2.5,Number.MAX_SAFE_INTEGER+1]){
 const r={frame_index:12,frames_processed,track_feature_reused_frames:2};
 assert.equal(buildDicomSr(r,[]).track_feature_reuse_rate_pct,null);
 assert.ok(buildAv14Report(r).includes('Feature reuse rate: -- %'));
}
const bad={detect_interval:'<img src=x>',infer_skipped_frames:-1,track_feature_reused_frames:1.5,
 yuv_direct_preprocess_active:'on',track_feature_reuse_rate_pct:999};
const sr=buildDicomSr(bad,[]);for(const key of Object.keys(bad))assert.equal(sr[key],null,key);
assert.doesNotMatch(buildAv14Report(bad),/<img|999/);
''')

    def test_health_only_transport_and_stale_poll_do_not_mix_snapshots(self):
        self.run_app(r'''
rightView={update(){},reset(){}};socketConnected=true;appState='running';clearTelemetry();
const health={available:true,native:true,detect_interval:2,frames_processed:10,infer_skipped_frames:3,
 track_feature_reused_frames:8,yuv_direct_preprocess_active:1};
globalThis.fetch=async()=>({ok:true,json:async()=>health});
handleFrame({right:{frame_index:13,e2e_latency_ms:14}});await refreshAv8Health();
handleFrame({right:{frame_index:15,e2e_latency_ms:15}});
assert.equal(dom.trackFeatureReuseRate.textContent,'80.00 %');assert.equal(dom.detectIntervalSelect.value,'2');
assert.equal(dom.yuvDirectPreprocess.textContent,'ON');
handleFrame({right:{...health,frame_index:16,e2e_latency_ms:15,frames_processed:12,track_feature_reused_frames:9}});
await refreshAv8Health();assert.equal(dom.trackFeatureReuseRate.textContent,'75.00 %');
assert.equal(buildDicomSr(latest.right,[]).frames_processed,12);
clearTelemetry();handleFrame({right:{frame_index:0,e2e_latency_ms:16}});
assert.equal(dom.inferSkippedFrames.textContent,'--');assert.equal(dom.detectIntervalSelect.disabled,true);
''')

    def test_interval_changes_track_native_application_rejection_and_session_reset(self):
        self.run_app(r'''
rightView={update(){},reset(){}};socketConnected=true;appState='paused';clearTelemetry();bindEvents();
const select=dom.detectIntervalSelect,calls=[];
const frame=(index,interval)=>handleFrame({right:{frame_index:index,e2e_latency_ms:5,detect_interval:interval}});
frame(0,1);
globalThis.fetch=async(url,options)=>{calls.push([url,options.method,JSON.parse(options.body)]);
 return {ok:true,json:async()=>({status:'applied',health:{detect_interval:latest.right.detect_interval}})}};
let index=0;
for(const value of ['auto',2,3,1]){
 const previous=dom.activeDetectInterval.textContent;
 select.value=String(value);await select.listeners.change();
 assert.equal(dom.activeDetectInterval.textContent,previous,'An acknowledgement is not an observed frame');
 assert.equal(select.value,String(value));assert.equal(select.disabled,false);
 frame(++index,value);assert.equal(dom.activeDetectInterval.textContent,value==='auto'?'Auto':String(value));
}
assert.deepEqual(calls,['auto',2,3,1].map(detect_interval=>['http://localhost:2001/api/config','POST',{detect_interval}]));
globalThis.fetch=async()=>({ok:false,json:async()=>({detail:'Unsupported interval'})});
select.value='2';await select.listeners.change();assert.equal(select.value,'1');
assert.match(dom.detectIntervalStatus.textContent,/Unsupported interval/);assert.equal(select.disabled,false);
let reply;globalThis.fetch=()=>new Promise(resolve=>reply=resolve);
select.value='3';const old=select.listeners.change();assert.equal(select.disabled,true);
clearTelemetry();reply({ok:true,json:async()=>({status:'applied'})});await old;
assert.equal(dom.detectIntervalStatus.textContent,'');assert.equal(select.value,'');assert.equal(select.disabled,true);
frame(0,2);assert.equal(select.value,'2');applyState('finished');assert.equal(select.disabled,true);
''')


if __name__ == "__main__":
    unittest.main()
