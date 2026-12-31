"""P26 native HUD, session timeline and offline cockpit snapshots."""
import shutil
import unittest

import test_av4_web


@unittest.skipUnless(shutil.which("node"), "Node required for cockpit consumers")
class Av19BrowserTests(unittest.TestCase):
    run_app = staticmethod(test_av4_web.Av4JavascriptTests.run_app)

    def test_independent_next_frame_switches_and_telemetry_exports(self):
        self.run_app(r'''
rightView={update(){},updatePacket(){},reset(){}};socketConnected=true;appState='paused';
clearTelemetry();bindEvents();echartsSourceReady=Promise.resolve('');
const trail=dom.hudTrailSelect,radar=dom.hudRadarSelect;
const choose=(node,value)=>{node.value=value;return node.listeners.change()};
const frame=(frame_index,patch={})=>handlePacket(envelope({protocol:'RTFR',legacy:true,patch:{frame_index,
  telemetry:{hud_style_mode:1,e2e_latency_ms:8,eqi_score:71},...patch}}));
frame(0);assert.ok(trail.disabled && radar.disabled);
const health={available:true,native:true,schema_version:26,hud_trail_active:1,hud_radar_active:1,
 active_track_trail_len:16,eqi_score:40,hud_style_mode:0};
const response={ok:true,json:async()=>health};globalThis.fetch=async()=>response;
await refreshAv8Health();frame(1);
assert.equal(trail.value,'on');assert.equal(radar.value,'on');assert.equal(dom.hudStyleSelect.value,'classic');
assert.equal(dom.activeTrackTrailLen.textContent,'16');
const requests=[];let resolve;
globalThis.fetch=(url,opts)=>{requests.push([url,opts.method,JSON.parse(opts.body)]);
 return requests.length===1 ? new Promise(done=>resolve=done) : {ok:false,json:async()=>({detail:'radar rejected'})};};
const pending=choose(trail,'off');assert.ok(trail.disabled);assert.ok(!radar.disabled);
await choose(radar,'off');assert.match(dom.notice.textContent,/radar rejected/);assert.equal(radar.value,'on');
resolve({ok:true,json:async()=>({status:'applied'})});await pending;
assert.deepEqual(requests,[['http://localhost:2001/api/config','POST',{hud_trail:'off'}],
 ['http://localhost:2001/api/config','POST',{hud_radar:'off'}]]);
assert.equal(trail.value,'off');assert.equal(dom.hudTrailActive.textContent,'on');
assert.equal(buildDicomSr(latest.right,[]).active_track_trail_len,16);
let reply;globalThis.fetch=()=>new Promise(done=>reply=done);
const poll=refreshAv8Health();
const values={hud_trail_active:0,hud_radar_active:1,active_track_trail_len:0};
frame(2,values);reply(response);await poll;
assert.equal(dom.hudTrailActive.textContent,'off');assert.equal(dom.hudRadarActive.textContent,'on');
assert.equal(dom.activeTrackTrailLen.textContent,'0');assert.equal(dom.eqiScore.textContent,'71.0');
await dom.dicomSrBtn.click();await dom.exportBtn.click();
const sr=JSON.parse(await blobs[0].text()),html=await blobs[1].text();
for(const [key,value] of Object.entries(values))assert.equal(sr[key],value,key);
const items=sr.ContentSequence[1].ContentSequence.find(g=>g.ConceptName==='Optical privacy and HUD').ContentSequence;
for(const [name,n] of [['Trajectory Trail',0],['Quadrant Radar',1],['Active track trail length',0]]){
 const item=items.find(i=>i.ConceptName===name);assert.equal(item.NumericValue,n);assert.equal(item.Unit,'1');
}
for(const text of ['Trajectory Trail: off','Quadrant Radar: on','Active track trail length: 0',"connect-src 'none'"])
 assert.ok(html.includes(text),text);
frame(3);assert.ok(trail.disabled && radar.disabled);assert.equal(dom.activeTrackTrailLen.textContent,'--');
for(const bad of [{},{hud_trail_active:true,hud_radar_active:'0',active_track_trail_len:17},
 {hud_trail_active:2,hud_radar_active:-1,active_track_trail_len:-1},
 {hud_trail_active:'off',hud_radar_active:.5,active_track_trail_len:1.5}]){
 const report=buildDicomSr(bad,[]);
 for(const key of Object.keys(values))assert.equal(report[key],null,key);
}
''')

    def test_unburned_hud_filtered_tracks_order_clipping_motion_and_radar(self):
        self.run_app(r'''
const calls=[],stack=[];
const ctx={globalAlpha:1,measureText:()=>({width:20}),save(){stack.push(this.globalAlpha)},restore(){this.globalAlpha=stack.pop()},
 stroke(){calls.push(['stroke',this.globalAlpha,this.lineWidth])}};
for(const op of ['beginPath','rect','clip','moveTo','lineTo','strokeRect','fillRect','fillText','arc','fill','roundRect'])
 ctx[op]=(...args)=>calls.push([op,...args]);
rightView=Object.create(VideoView.prototype);rightView.update=(_,overlay)=>rightView.overlay=overlay;
clearTelemetry();overlayState.fov=overlayState.flow=overlayState.kalman=false;
const track=(id,x)=>({id,state:1,observed:true,box:[x,30,x+20,50],trajectory:[[5,5],[6,6]]});
const frame=(frame_index,tracks,extra={})=>handleFrame({right:{frame_index,tracks,hud_style_mode:1,hud_trail_active:1,
 hud_radar_active:1,osd_enabled:0,quadrant_coverage:[10,20,30,40],eqi_score:75,eqi_stability_score:50,...extra}});
const draw=(w=560,h=480)=>{calls.length=0;rightView.drawOverlay(ctx,10,20,.5,w,h)};
const by=op=>calls.filter(c=>c[0]===op);
frame(0,[track(3,300),track(7,100)]);frame(1,[track(7,104),track(3,310)]);draw();
assert.deepEqual(by('moveTo').filter((_,i)=>i%3===0),[['moveTo',65,40],['moveTo',165,40]]);
assert.deepEqual(by('lineTo')[0],['lineTo',67,40]);assert.ok(by('lineTo')[1][1]>67,'arrow points forward');
assert.deepEqual(by('rect')[0],['rect',10,20,280,240]);assert.ok(by('clip').length);
const arcs=by('arc');assert.equal(arcs.length,13);
for(const [,x,y,r] of arcs)assert.ok(x-r>=10 && y-r>=20 && x+r<=290 && y+r<=260);
assert.ok(by('fillText').some(c=>c[1]==='75'));
assert.ok(arcs.some(([,x,y,r,start,end])=>Math.abs(end-start-Math.PI)<1e-6));
assert.ok(arcs.some(([,x,y,r,start,end])=>Math.abs(end-start-1.5*Math.PI)<1e-6));
const saved=rightView.overlay;
for(let i=2;i<=20;i++)frame(i,[track(7,100+i*4)],{hud_radar_active:0});
draw();assert.equal(by('arc').length,0);
const segments=by('stroke').filter(c=>c[2]===1.6);
assert.equal(segments.length,16,'15 segments plus arrow');assert.ok(segments[0][1]<segments[14][1]);
assert.deepEqual(by('moveTo')[0],['moveTo',75,40]);
rightView.overlay=saved;draw();assert.deepEqual(by('lineTo')[0],['lineTo',67,40],'older frame keeps its own trail');
frame(21,[track(3,150)]);draw();assert.equal(by('moveTo').length,0,'no bridge across a missing track');
frame(22,[track(3,160)],{hud_trail_active:0});draw();assert.equal(by('lineTo').length,0);assert.ok(by('arc').length);
frame(23,[]);draw(15,9);assert.deepEqual(calls,[]);draw();assert.ok(by('arc').length);
frame(24,[track(7,180)],{osd_enabled:true});draw();assert.deepEqual(calls,[]);
clearTelemetry();frame(0,[track(7,200)]);draw();assert.equal(by('lineTo').length,0);
''')

    def test_timeline_pts_event_edges_gaps_manual_actions_and_reset(self):
        self.run_app(r'''
rightView={update(){},reset(){}};socketConnected=true;appState='running';clearTelemetry();bindEvents();
const canvas=dom.sessionTimeline,tip=dom.timelineTooltip,paints=[];
const ctx={};for(const op of ['setTransform','clearRect','fillRect','fillText','beginPath','moveTo','lineTo','stroke'])
 ctx[op]=(...args)=>paints.push([op,...args]);
canvas.getContext=()=>ctx;canvas.getBoundingClientRect=()=>({left:10,top:5,width:436,height:84});
const hover=x=>{canvas.listeners.pointermove({clientX:x+10,clientY:12});assert.ok(!tip.hidden);return tip.textContent};
const frame=(frame_index,pts_us,eqi_score,patch={})=>handleFrame({right:{frame_index,pts_us,eqi_score,
 active_conf_threshold:.5,confirmed_tracks:1,artifact_suppressed_frames:1,clip_triggered:false,clips_saved_count:0,...patch}});
frame(0,1000000,0,{confirmed_tracks:0,artifact_suppressed_frames:0});
frame(1,1250000,85,{clip_triggered:true});frame(1,1250000,85,{clip_triggered:true});
frame(2,1500000,null,{clips_saved_count:1});frame(3,2000000,100,{clips_saved_count:1});
drawTimeline();assert.equal(paints.filter(c=>c[0]==='lineTo').length,1,'do not bridge missing scores');
assert.equal(paints.filter(c=>c[0]==='fillRect' && c[3]===5).length,3,'coincident event lanes');
assert.match(hover(28),/Frame 0000 .*PTS 1.000 s\nEQI 0.0 .*\nNo events/);
assert.match(hover(128),/Frame 0001 .*PTS 1.250 s\nEQI 85.0 .*\nTracking lock .*Artifact suppression .*Event clip trigger/);
assert.match(hover(228),/EQI -- .*\nNo events/,'a completed file is not another trigger');
canvas.listeners.keydown({key:'ArrowRight',preventDefault(){},stopPropagation(){}});assert.match(tip.textContent,/Frame 0003/);
let reply;globalThis.fetch=()=>new Promise(done=>reply=done);
const request=dom.saveClipBtn.click();frame(4,3000000,60);
reply({ok:true,json:async()=>({accepted:true,status:'queued'})});await request;
globalThis.fetch=async url=>url.endsWith('/api/cases')?{ok:true,json:async()=>({active_case_id:'',cases:[]})}:
 {ok:true,headers:{get:()=> 'application/dicom'},blob:async()=>new Blob(['sample'])};
await dom.dicomExportBtn.click();drawTimeline();
assert.match(hover(228),/Frame 0003 .*\n.*\nEvent clip trigger/,'mark the requesting frame');
assert.match(hover(428),/Frame 0004 .*\n.*\nManual snapshot/);
canvas.listeners.pointerleave();assert.ok(tip.hidden);
clearTelemetry();frame(0,undefined,undefined,{confirmed_tracks:0,artifact_suppressed_frames:0,clip_triggered:undefined});
frame(1,undefined,undefined,{confirmed_tracks:0,artifact_suppressed_frames:0,clip_triggered:undefined,clips_saved_count:1});
drawTimeline();assert.match(hover(28),/PTS -- s\nEQI -- .*\nNo events/);
assert.match(hover(428),/Clip saved \(legacy\)/);
clearTelemetry();canvas.listeners.pointermove({clientX:28});assert.ok(tip.hidden);
''')


if __name__ == "__main__":
    unittest.main()
