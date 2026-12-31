"""P25 live output controls, offline snapshots and unburned canvas HUD."""
import shutil
import unittest

import test_av4_web


@unittest.skipUnless(shutil.which("node"), "Node required for cockpit consumers")
class Av18BrowserTests(unittest.TestCase):
    run_app = staticmethod(test_av4_web.Av4JavascriptTests.run_app)

    def test_partial_hot_switch_paused_output_rejection_and_session_reset(self):
        self.run_app(r'''
rightView={update(){},reset(){}};socketConnected=true;appState='paused';clearTelemetry();bindEvents();
const mask=dom.privacyModeSelect,hud=dom.hudStyleSelect;
const frame=(frame_index,privacy_mask_mode,hud_style_mode)=>handleFrame({right:{frame_index,privacy_mask_mode,hud_style_mode}});
const choose=(select,value)=>{select.value=value;return select.listeners.change()};
frame(0);assert.ok(mask.disabled && hud.disabled);
frame(1,0,0);assert.equal(mask.value,'vignette');assert.equal(hud.value,'precision');
assert.ok(!mask.disabled && !hud.disabled);
const calls=[];globalThis.fetch=async(url,options)=>{
 calls.push([url,options.method,JSON.parse(options.body)]);
 return {ok:true,json:async()=>({status:'applied'})};
};
await choose(mask,'frosted');await choose(hud,'classic');
assert.deepEqual(calls,[['http://localhost:2001/api/config','POST',{privacy_mode:'frosted'}],
 ['http://localhost:2001/api/config','POST',{hud_style:'classic'}]]);
assert.equal(mask.value,'frosted');assert.equal(hud.value,'classic');
assert.equal(dom.privacyMaskMode.textContent,'vignette');assert.equal(dom.hudStyleMode.textContent,'precision');
assert.equal(buildDicomSr(latest.right,[]).privacy_mask_mode,0);
frame(2,1,1);assert.equal(dom.privacyMaskMode.textContent,'frosted');assert.equal(dom.hudStyleMode.textContent,'classic');
frame(3,2,0);assert.equal(mask.value,'solid');assert.equal(hud.value,'precision');
globalThis.fetch=async()=>({ok:false,json:async()=>({detail:'mode rejected'})});
await choose(mask,'off');assert.equal(mask.value,'solid');assert.match(dom.notice.textContent,/mode rejected/);
let resolve;globalThis.fetch=()=>new Promise(done=>resolve=done);
const pending=choose(mask,'off');assert.equal(mask.disabled,true);
clearTelemetry();frame(0,0,0);resolve({ok:true,json:async()=>({status:'applied'})});await pending;
assert.equal(mask.value,'vignette');assert.equal(mask.disabled,false);
applyState('finished');assert.ok(mask.disabled && hud.disabled);
''')

    def test_health_only_frames_yield_to_wire_and_exports_use_frame_fraction(self):
        self.run_app(r'''
rightView={update(){},updatePacket(){},reset(){}};socketConnected=true;appState='running';clearTelemetry();bindEvents();
echartsSourceReady=Promise.resolve('');
const health={available:true,native:true,schema_version:25,privacy_mask_mode:3,hud_style_mode:1,privacy_masked_ratio:0};
const response={ok:true,json:async()=>health};globalThis.fetch=async()=>response;
handleFrame({right:{frame_index:0}});await refreshAv8Health();handleFrame({right:{frame_index:1}});
assert.equal(dom.privacyModeSelect.value,'off');assert.equal(dom.hudStyleSelect.value,'classic');
assert.equal(dom.privacyMaskedRatio.textContent,'0.00 %');
let reply;globalThis.fetch=()=>new Promise(resolve=>reply=resolve);
const pending=refreshAv8Health();
const values={privacy_mask_mode:1,hud_style_mode:0,privacy_masked_ratio:.125};
handlePacket(envelope({legacy:true,protocol:'RTFR',patch:{frame_index:2,telemetry:{...values,e2e_latency_ms:12}}}));
reply(response);await pending;
assert.equal(dom.privacyModeSelect.value,'frosted');assert.equal(dom.hudStyleSelect.value,'precision');
assert.equal(dom.privacyMaskedRatio.textContent,'12.50 %');
await dom.dicomSrBtn.click();await dom.exportBtn.click();
const sr=JSON.parse(await blobs[0].text()),html=await blobs[1].text();
for(const [field,value] of Object.entries(values))assert.equal(sr[field],value,field);
const items=sr.ContentSequence[1].ContentSequence.find(g=>g.ConceptName==='Optical privacy and HUD').ContentSequence;
assert.deepEqual(Object.fromEntries(items.map(i=>[i.ConceptName,i.TextValue??[i.NumericValue,i.Unit]])),
 {'Privacy Mask':'frosted','HUD Style':'precision','Masked frame area ratio':[.125,'1'],
  'Trajectory Trail':[null,'1'],'Quadrant Radar':[null,'1'],'Active track trail length':[null,'1']});
for(const text of ['Privacy Mask: frosted','HUD Style: precision','Masked frame area: 12.50 %',"connect-src 'none'"])
 assert.ok(html.includes(text),text);
assert.doesNotMatch(html,/<(?:script|img|link)\b[^>]*(?:src|href)=["']https?:/i);
clearTelemetry();handleFrame({right:{frame_index:0}});assert.equal(dom.privacyMaskedRatio.textContent,'-- %');
for(const data of [{},{privacy_mask_mode:4,hud_style_mode:-1,privacy_masked_ratio:1.01},
 {privacy_mask_mode:'0',hud_style_mode:false,privacy_masked_ratio:'0'},
 {privacy_mask_mode:-1,hud_style_mode:.5,privacy_masked_ratio:-.1}]){
 updateInspectorMetrics(data);const report=buildDicomSr(data,[]);
 assert.equal(dom.privacyMaskMode.textContent,'--');assert.equal(dom.hudStyleMode.textContent,'--');
 assert.equal(dom.privacyMaskedRatio.textContent,'-- %');
 for(const key of Object.keys(values))assert.equal(report[key],null,key);
}
''')

    def test_precision_is_clipped_and_never_duplicates_burned_tracks_or_contours(self):
        self.run_app(r'''
const calls=[];
const ctx={measureText:text=>({width:text.length*6}),globalAlpha:1,
 fillRect(...args){calls.push(['fillRect',this.globalAlpha,this.fillStyle,...args])}};
for(const method of ['save','restore','beginPath','closePath','clip','rect','arc','moveTo','lineTo','stroke',
 'fill','fillText','roundRect','strokeRect'])ctx[method]=(...args)=>calls.push([method,...args]);
const view=Object.create(VideoView.prototype);
const base={packet_bytes:501,privacy_mask_mode:1,hud_style_mode:0,osd_enabled:false,
 tracks:[{id:7,observed:true,conf:.875,box:[515,0,570,82]}],frame_index:4,primary_track_id:7,primary_track_measured:1,
 scale_calibrated:1,scale_mm_per_px:.1,forceps_span_mm:7,physical_diameter_mm:5.2,nice_type:2,
 calibrated_sweep_speed:225,withdrawal_status:1,blur_score:20};
const draw=(patch={})=>{calls.length=0;view.overlay={...base,...patch};view.drawOverlay(ctx,30,12,.5,560,480)};
const by=key=>calls.filter(call=>call[0]===key);
overlayState.fov=overlayState.flow=overlayState.kalman=false;
draw();
assert.equal(by('moveTo').length,4);assert.equal(by('lineTo').length,8);assert.equal(by('strokeRect').length,0);
assert.deepEqual(by('fillRect')[0],['fillRect',.08,COLOR.optimizedBright,287.5,12,22.5,41]);
const [,x,y,w,h,radius]=by('roundRect')[0];
assert.ok(radius>0 && x>=30 && x+w<=310 && y>=12+41 && y+h<=252);
assert.deepEqual(by('fillRect')[1],['fillRect',1,COLOR.optimizedBright,x+4,y+4,3,h-8]);
assert.deepEqual(by('fillText').map(c=>c[1]),['ID 07 POLYP NICE 2 5.2 mm 88%','SWP','CLR']);
assert.equal(by('arc').filter(([,x,y,r,a,b])=>Math.abs(b-a-.75*Math.PI)<1e-6).length,2);
for(const patch of [{primary_track_id:9},{scale_calibrated:0}]){
 draw(patch);assert.match(by('fillText')[0][1],/-- mm/);assert.doesNotMatch(by('fillText')[0][1],/5\.2 mm/);
}
draw({hud_style_mode:1});assert.deepEqual(by('strokeRect'),[['strokeRect',287.5,12,22.5,41]]);
assert.equal(by('arc').length,0);assert.equal(by('fillRect').length,0);
draw({tracks:[]});assert.deepEqual(by('fillText').map(c=>c[1]),['SWP','CLR']);
for(const osd_enabled of [true,1]){
 draw({osd_enabled,mask_track_id:7,mask_frame_index:4,contour:[[0,0],[.3,.6],[.2,.4]]});assert.deepEqual(calls,[]);
}
''')


if __name__ == "__main__":
    unittest.main()
