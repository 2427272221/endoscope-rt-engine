"""AV11 saved-clip overlay consumer behavior and security telemetry exports."""
import shutil
import unittest

import test_av4_web


@unittest.skipUnless(shutil.which("node"), "Node required for browser consumer tests")
class Av11BrowserTests(unittest.TestCase):
    run_app = staticmethod(test_av4_web.Av4JavascriptTests.run_app)

    def test_nearest_frame_binary_lookup_filters_bad_data_and_rebases_only_from_endpoint(self):
        self.run_app(r'''
const metadata={pts_us:9000000,telemetry:{nice_type:2},tracks:[]};
const timeline=reviewTimeline({width:640,height:480,frames:[
 {pts_sec:.4,metadata},{pts_sec:0,metadata},{pts_sec:.2,metadata},
 {pts_sec:-1,metadata},{pts_sec:NaN,metadata},{pts_sec:.3,metadata:null},{pts_sec:.3,metadata:{telemetry:[]}}]});
assert.deepEqual(timeline.frames.map(x=>x.pts_sec),[0,.2,.4]);
for(const [time,pts] of [[-1,0],[0,0],[.09,0],[.11,.2],[.2,.2],[.31,.4],[10,.4]])
 assert.equal(nearestReviewFrame(timeline.frames,time).pts_sec,pts);
assert.equal(nearestReviewFrame([],1),null);assert.equal(nearestReviewFrame(timeline.frames,NaN),null);
assert.equal(timeline.frames[0].metadata,metadata,'Recorded JSON must not be replaced with inferred measurements');
for(const bad of [null,{}, {width:0,height:2,frames:[]},{width:2,height:2,frames:{}}])assert.throws(()=>reviewTimeline(bad));
''')

    def test_canvas_is_transparent_letterboxed_seekable_and_labels_only_primary_track(self):
        self.run_app(r'''
const calls=[],ctx={setTransform(...args){calls.push(['transform',...args])},clearRect(...args){calls.push(['clear',...args])},
 save(){},restore(){},beginPath(){},rect(...args){calls.push(['clipRect',...args])},clip(){},
 strokeRect(...args){calls.push(['box',...args])},measureText(text){return {width:text.length*6}},
 fillRect(...args){calls.push(['labelBackground',...args])},fillText(...args){calls.push(['label',...args])},
 moveTo(...args){calls.push(['move',...args])},lineTo(...args){calls.push(['line',...args])},closePath(){},fill(){},stroke(){}};
dom.clipReviewOverlay.getContext=()=>ctx;window.devicePixelRatio=2;
Object.assign(dom.clipReviewVideo,{clientWidth:400,clientHeight:300,videoWidth:640,videoHeight:360,currentTime:.23,paused:true});
const record={frame_index:41,pts_us:8000000,telemetry:{primary_track_id:7,physical_diameter_mm:6.25,nice_type:2,
 contour:[[.1,.2],[.3,.2],[.2,.4]]},tracks:[{id:7,observed:true,box:[64,36,128,72]},
 {id:8,observed:true,box:[320,180,400,240]}, {id:9,box:[0,0,NaN,8]}]};
clipTimeline=reviewTimeline({width:640,height:360,frames:[{pts_sec:0,metadata:{telemetry:{},tracks:[]}},{pts_sec:.2,metadata:record}]});
drawReviewOverlay();assert.equal(dom.clipReviewOverlay.width,800);assert.equal(dom.clipReviewOverlay.height,600);
assert.deepEqual(calls.find(c=>c[0]==='clipRect'),['clipRect',0,37.5,400,225]);
assert.deepEqual(calls.find(c=>c[0]==='box'),['box',40,60,40,22.5]);
assert.deepEqual(calls.find(c=>c[0]==='move'),['move',40,82.5]);
assert.equal(calls.filter(c=>c[0]==='box').length,2);assert.ok(!calls.some(c=>c[0]==='background'));
assert.deepEqual(calls.filter(c=>c[0]==='label').map(c=>c[1]),['#7 / 6.3 mm / NICE 2','#8']);
assert.equal(dom.clipReviewOverlay.dataset.framePts,'0.2');assert.equal(dom.clipReviewOverlay.dataset.frameIndex,'41');
dom.clipReviewVideo.currentTime=0;drawReviewOverlay();assert.equal(dom.clipReviewOverlay.dataset.framePts,'0');
Object.assign(dom.clipReviewVideo,{clientWidth:800,clientHeight:300,currentTime:.2});calls.length=0;drawReviewOverlay();
assert.deepEqual(calls.find(c=>c[0]==='clipRect'),['clipRect',133.33333333333331,0,533.3333333333334,300]);
clipTimeline=null;drawReviewOverlay();assert.equal(dom.clipReviewOverlay.dataset.framePts,undefined);
assert.equal(dom.clipReviewOverlay.dataset.frameIndex,undefined);
''')

    def test_clip_switch_aborts_and_stale_responses_cannot_paint_or_replace_status(self):
        self.run_app(r'''
let loads=0;dom.clipReviewVideo.load=()=>loads++;dom.clipReviewVideo.pause=()=>{};
dom.clipReviewVideo.removeAttribute=()=>{};
const requests=[];globalThis.fetch=(url,options)=>new Promise(resolve=>requests.push({url,options,resolve}));
const button=document.createElement('button');dom.clipReviewList.appendChild(button);
const a=selectReviewClip({filename:'first.mp4'},button),b=selectReviewClip({filename:'second.mp4'},button);
assert.equal(loads,2);assert.equal(requests[0].options.signal.aborted,true);
assert.equal(requests[1].url,'http://localhost:2001/api/clips/second.mp4/sei');
const record={telemetry:{nice_type:2},tracks:[]};
requests[1].resolve({ok:true,json:async()=>({width:64,height:48,frames:[{pts_sec:.2,metadata:record}]})});await b;
const status=dom.clipReviewStatus.textContent;assert.equal(clipTimeline.frames[0].pts_sec,.2);
requests[0].resolve({ok:true,json:async()=>({width:64,height:48,frames:[{pts_sec:99,metadata:record}]})});await a;
assert.equal(clipTimeline.frames[0].pts_sec,.2);assert.equal(dom.clipReviewStatus.textContent,status);
const c=selectReviewClip({filename:'third.mp4'},button);closeClipReview();
assert.equal(requests[2].options.signal.aborted,true);requests[2].resolve({ok:true,json:async()=>({width:64,height:48,frames:[]})});await c;
assert.equal(clipTimeline,null);assert.equal(clipTimelineRequest,null);
''')

    def test_empty_bad_metadata_and_play_pause_seek_close_release_resources(self):
        self.run_app(r'''
let disconnected=0,observed=0,cancelled=[],scheduled=[],next=0;
window.ResizeObserver=class {observe(){observed++}disconnect(){disconnected++}};
window.requestAnimationFrame=callback=>{scheduled.push(callback);return ++next};
window.cancelAnimationFrame=id=>cancelled.push(id);
dom.clipReviewVideo.load=()=>{};dom.clipReviewVideo.pause=()=>{};dom.clipReviewVideo.removeAttribute=()=>{};
const button=document.createElement('button');
let response={width:64,height:48,frames:[]};globalThis.fetch=async()=>({ok:true,json:async()=>response});
await selectReviewClip({filename:'empty.mp4'},button);assert.match(dom.clipReviewStatus.textContent,/no recorded SEI/);
response={width:64,height:48,frames:{}};await selectReviewClip({filename:'bad.mp4'},button);
assert.match(dom.clipReviewStatus.textContent,/overlays unavailable/);assert.equal(clipTimeline,null);
response={width:64,height:48,frames:[{pts_sec:0,metadata:{telemetry:{},tracks:[]}}]};
Object.assign(dom.clipReviewVideo,{paused:false,ended:false});await selectReviewClip({filename:'ok.mp4'},button);
assert.equal(scheduled.length,1);assert.notEqual(clipOverlayAnimation,null);bindEvents();
dom.clipReviewVideo.paused=true;dom.clipReviewVideo.listeners.pause();assert.equal(clipOverlayAnimation,null);assert.ok(cancelled.length);
dom.clipReviewVideo.paused=false;dom.clipReviewVideo.listeners.play();assert.notEqual(clipOverlayAnimation,null);
dom.clipReviewVideo.listeners.seeking();assert.equal(clipOverlayAnimation,null);
dom.clipReviewVideo.listeners.seeked();assert.notEqual(clipOverlayAnimation,null);
closeClipReview();assert.equal(clipOverlayAnimation,null);assert.equal(clipTimeline,null);assert.equal(observed,3);assert.equal(disconnected,3);
''')

    def test_p18_fields_survive_ui_history_and_offline_downloads_without_network_keys(self):
        self.run_app(r'''
echartsSourceReady=Promise.resolve('');rightView={update(){},reset(){}};clearTelemetry();bindEvents();
const data={srtp_active:true,srtp_protected_packets:421,srtp_auth_failures:3,hls_variant_count:2};
handleFrame({right:{...data,frame_index:0,e2e_latency_ms:12}});
assert.equal(dom.srtpActive.textContent,'ON');assert.equal(dom.srtpProtectedPackets.textContent,'421');
assert.equal(dom.srtpAuthFailures.textContent,'3');assert.equal(dom.hlsVariantCount.textContent,'2');
assert.deepEqual(sessionTelemetry[0].av11,data);await dom.dicomSrBtn.click();await dom.exportBtn.click();
const sr=JSON.parse(await blobs[0].text()),html=await blobs[1].text();assert.deepEqual(sr.NativeSecureTransport,data);
assert.ok(html.includes('srtp_active: ON'));assert.ok(html.includes('srtp_protected_packets: 421'));
assert.ok(html.includes('srtp_auth_failures: 3'));assert.ok(html.includes('hls_variant_count: 2'));
assert.ok(html.includes("connect-src 'none'"));
handleFrame({right:{frame_index:1,e2e_latency_ms:13}});assert.equal(dom.srtpActive.textContent,'--');
assert.equal(dom.hlsVariantCount.textContent,'--');assert.deepEqual(sessionTelemetry[0].av11,data);
for(const bad of [null,{}, {srtp_active:'on',srtp_protected_packets:-1,srtp_auth_failures:1.5,hls_variant_count:Infinity}])
 assert.ok(Object.values(av11Snapshot(bad)).every(v=>v===null));
''')


if __name__ == "__main__":
    unittest.main()
