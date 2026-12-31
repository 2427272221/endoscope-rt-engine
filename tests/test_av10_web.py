"""AV10 cockpit clip review, safe metadata and P17 offline exports."""
import shutil
import unittest

import test_av4_web
import test_av2_web


@unittest.skipUnless(shutil.which("node"), "Node required for browser consumer tests")
class Av10BrowserTests(unittest.TestCase):
    run_app = staticmethod(test_av4_web.Av4JavascriptTests.run_app)

    def test_webcodecs_cold_metrics_include_first_four_and_reset(self):
        test_av2_web.Av2JavascriptTests.run_js(r'''
let now=0;const saved=globalThis.performance;globalThis.performance={now:()=>now};
const stream=new api.Av2StreamDecoder({Decoder,Chunk,onFrame(){},onFallback:()=>assert.fail('No fallback')});
for(let index=0;index<5;index++){
 now=index*100;stream.accept(packet(index,100000+index*40000,index===0));
 now+=index===0?75:index===4?90:10;Decoder.instances.at(-1).callbacks.output(frame(100000+index*40000));
}
assert.equal(stream.snapshot().firstFrameOutputMs,75);
assert.equal(stream.snapshot().firstFourOutputMaxMs,75,'Steady-state fifth frame cannot rewrite cold first four');
assert.equal(stream.snapshot().decoded,5);stream.reset();
assert.equal(stream.snapshot().firstFrameOutputMs,null);assert.equal(stream.snapshot().firstFourOutputMaxMs,null);
globalThis.performance=saved;
''')

    def test_drawer_loads_local_clips_and_closing_releases_video(self):
        self.run_app(r'''
let loaded=0,paused=0;
dom.clipReviewDrawer.showModal=function(){this.open=true};
dom.clipReviewDrawer.close=function(){this.open=false;this.listeners.close()};
dom.clipReviewVideo.load=()=>loaded++;dom.clipReviewVideo.pause=()=>paused++;
dom.clipReviewVideo.removeAttribute=name=>{assert.equal(name,'src');delete dom.clipReviewVideo.src};
const clip={filename:'event 123.mp4',size_bytes:4096,created_at:'2026-12-30T12:00:00Z',
 duration_seconds:2.4,url:'https://never.example/leak',metadata:{tracks:[{id:7}],note:'<script>not executable</script>'}};
const requests=[];globalThis.fetch=async(url,options)=>{requests.push([url,options]);return {ok:true,json:async()=>({clips:[clip,
 {...clip,filename:'../escape.mp4'},{...clip,filename:'bad%2f.mp4'},{...clip,filename:'x..mp4'}]})}};
bindEvents();await dom.clipReviewBtn.click();
assert.equal(dom.clipReviewDrawer.open,true);assert.equal(requests.length,1);
assert.equal(requests[0][0],'http://localhost:2001/api/clips');assert.equal(requests[0][1].cache,'no-store');
assert.equal(dom.clipReviewList.children.length,1);const button=dom.clipReviewList.children[0];
button.click();assert.equal(loaded,1);assert.equal(button.attributes['aria-pressed'],'true');
assert.equal(dom.clipReviewVideo.src,'http://localhost:2001/api/clips/event%20123.mp4');
assert.deepEqual(JSON.parse(dom.clipReviewMetadata.textContent).metadata,clip.metadata);
assert.ok(dom.clipReviewMetadata.textContent.includes('<script>not executable</script>'));
dom.clipReviewClose.click();assert.equal(dom.clipReviewDrawer.open,false);assert.equal(paused,1);
assert.equal(loaded,2);assert.equal(dom.clipReviewVideo.src,undefined);
''')

    def test_refresh_failure_and_stale_response_do_not_restore_old_list(self):
        self.run_app(r'''
globalThis.fetch=async()=>({ok:false,status:503});await loadReviewClips();
assert.match(dom.clipReviewStatus.textContent,/503/);assert.equal(dom.clipReviewRefresh.disabled,false);
let finish;globalThis.fetch=()=>new Promise(resolve=>finish=resolve);
const old=loadReviewClips();
globalThis.fetch=async()=>({ok:true,json:async()=>({clips:[]})});await loadReviewClips();
finish({ok:true,json:async()=>({clips:[{filename:'stale.mp4',size_bytes:1}]})});await old;
assert.equal(dom.clipReviewList.children.length,0);assert.equal(dom.clipReviewStatus.textContent,'No completed event clips saved.');
globalThis.fetch=async()=>({ok:true,json:async()=>({clips:null})});await loadReviewClips();
assert.match(dom.clipReviewStatus.textContent,/Invalid clip list/);
''')

    def test_vascular_mode_is_hot_applied_and_reverts_on_rejection(self):
        self.run_app(r'''
rightView={update(){},reset(){}};clearTelemetry();socketConnected=true;appState='paused';
latest.right={active_conf_threshold:0.15,vascular_enhance_active:false};rightDone=false;bindEvents();
const calls=[];globalThis.fetch=async(url,options)=>{calls.push([url,JSON.parse(options.body)]);
 return {ok:true,json:async()=>({status:'applied',health:{vascular_enhance_active:true}})}};
dom.vascularEnhanceSelect.value='on';await dom.vascularEnhanceSelect.listeners.change();
assert.deepEqual(calls,[['http://localhost:2001/api/config',{enhance_vascular:'on'}]]);
assert.equal(vascularMode,'on');assert.equal(dom.vascularEnhanceSelect.disabled,false);
globalThis.fetch=async()=>({ok:false,json:async()=>({detail:'invalid mode'})});
dom.vascularEnhanceSelect.value='off';await dom.vascularEnhanceSelect.listeners.change();
assert.equal(dom.vascularEnhanceSelect.value,'on');assert.match(dom.runtimeConfigStatus.textContent,/invalid mode/);
''')

    def test_p17_fields_reach_ui_history_and_actual_offline_downloads(self):
        self.run_app(r'''
echartsSourceReady=Promise.resolve('');rightView={update(){},reset(){}};clearTelemetry();bindEvents();
const data={hls_active_segments:6,hls_sequence:12,vascular_enhance_active:true,cold_start_first_frame_ms:1.25};
handleFrame({right:{...data,frame_index:0,e2e_latency_ms:12}});
assert.equal(dom.hlsSegments.textContent,'6 / 12');assert.equal(dom.vascularEnhanceActive.textContent,'ON');
assert.match(dom.coldStartFirstFrame.textContent,/1.3/);assert.deepEqual(sessionTelemetry[0].av10,data);
await dom.dicomSrBtn.click();await dom.exportBtn.click();
const sr=JSON.parse(await blobs[0].text()),html=await blobs[1].text();
assert.deepEqual(sr.NativeLiveReviewEnhancement,data);
assert.ok(html.includes('HLS active segments / sequence: 6 / 12'));assert.ok(html.includes('Vascular enhancement: ON'));
const history=html.match(/<table><thead><tr><th>Frame<\/th>.*?<\/table>/s)[0];
const row=history.match(/<tbody><tr>(.*?)<\/tr><\/tbody>/s)[1];
assert.equal((row.match(/<td>/g)||[]).length,(history.match(/<th>/g)||[]).length);
assert.ok(html.includes("connect-src 'none'"));
handleFrame({right:{frame_index:1,e2e_latency_ms:13}});assert.equal(dom.hlsSegments.textContent,'-- / --');
assert.equal(dom.vascularEnhanceActive.textContent,'--');assert.deepEqual(sessionTelemetry[0].av10,data);
for(const bad of [null,{}, {hls_active_segments:-1,hls_sequence:1.5,vascular_enhance_active:'on',cold_start_first_frame_ms:NaN}]){
 assert.ok(Object.values(av10Snapshot(bad)).every(value=>value===null));
}
assert.deepEqual(av10Snapshot({hls_active_segments:0,hls_sequence:0,vascular_enhance_active:0,cold_start_first_frame_ms:0}),
 {hls_active_segments:0,hls_sequence:0,vascular_enhance_active:false,cold_start_first_frame_ms:0});
''')


if __name__ == "__main__":
    unittest.main()
