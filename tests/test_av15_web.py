"""AV-15 queue timing, fallback inference and ORT scheduling in the cockpit."""
import shutil
import unittest

import test_av4_web


@unittest.skipUnless(shutil.which("node"), "Node required for cockpit consumers")
class Av15BrowserTests(unittest.TestCase):
    run_app = staticmethod(test_av4_web.Av4JavascriptTests.run_app)

    def test_operator_matrix_and_queue_wait_remain_distinct_in_both_downloads(self):
        self.run_app(r'''
rightView={update(){},reset(){}};clearTelemetry();bindEvents();echartsSourceReady=Promise.resolve('');
const stages=['decode','preprocess','infer','track','osd','encode','e2e'];
const latency_ms=Object.fromEntries(stages.map((key,i)=>[key,{p50:i+.125,p95:i+.25,p99:i+.875}]));
dom.latencyRows=stages.map(()=>({cells:Array.from({length:4},()=>new Element())}));
const data={queue_wait_p50_ms:.0625,queue_wait_p95_ms:18.75,extrapolation_aborted_frames:3,ort_spinning_enabled:false};
handleFrame({right:{...data,latency_ms,queue_wait_p99_ms:999,frame_index:18,e2e_latency_ms:21}});
assert.deepEqual(dom.latencyRows[2].cells.slice(1).map(cell=>cell.textContent),['2.125','2.250','2.875']);
assert.equal(dom.queueWaitP50.textContent,'0.063');assert.equal(dom.queueWaitP95.textContent,'18.750');
assert.equal(dom.extrapolationAbortedFrames.textContent,'3');assert.equal(dom.ortSpinningEnabled.textContent,'OFF');
await dom.dicomSrBtn.click();await dom.exportBtn.click();
const sr=JSON.parse(await blobs[0].text()),html=await blobs[1].text();
assert.deepEqual(sr.latency_ms,latency_ms);assert.ok(!('queue_wait_p99_ms' in sr));
for(const [field,value] of Object.entries(data))assert.equal(sr[field],value,field);
const items=sr.ContentSequence[1].ContentSequence.find(g=>g.ConceptName==='Native scheduling').ContentSequence;
assert.deepEqual(Object.fromEntries(items.map(i=>[i.ConceptName,[i.NumericValue,i.Unit]])),{
 'Queue Wait P50':[.0625,'ms'],'Queue Wait P95':[18.75,'ms'],
 'Extrapolation aborted frames':[3,'1'],'ORT spinning enabled':[0,'1']});
const row=html.match(/Queue Wait<\/th>(.*?)<\/tr>/)[1];
assert.deepEqual([...row.matchAll(/<td[^>]*>(.*?)<\/td>/g)].map(m=>m[1]),['0.063','18.750','--']);
for(const text of ['2.875','Extrapolation aborted frames: 3','ORT spinning: OFF',"connect-src 'none'"]){
 assert.ok(html.includes(text),text);
}
''')

    def test_legacy_and_invalid_measurements_are_not_zeros_or_configuration_defaults(self):
        self.run_app(r'''
rightView={update(){},reset(){}};clearTelemetry();
const zero={queue_wait_p50_ms:0,queue_wait_p95_ms:0,extrapolation_aborted_frames:0,ort_spinning_enabled:1};
handleFrame({right:{...zero,frame_index:5,e2e_latency_ms:2}});
assert.equal(dom.queueWaitP50.textContent,'0.000');assert.equal(dom.extrapolationAbortedFrames.textContent,'0');
assert.equal(dom.ortSpinningEnabled.textContent,'ON');assert.equal(buildDicomSr(zero,[]).ort_spinning_enabled,true);
const legacy={detect_interval:'auto',infer_skipped_frames:4,latency_ms:{infer:{p50:3,p95:6,p99:7}}};
handleFrame({right:{...legacy,frame_index:6,e2e_latency_ms:3}});
assert.equal(dom.inferSkippedFrames.textContent,'4');assert.equal(dom.activeDetectInterval.textContent,'Auto');
assert.ok(buildAv13Report(legacy).includes('7.000'));
for(const data of [legacy,
 {queue_wait_p50_ms:-1,queue_wait_p95_ms:Infinity,extrapolation_aborted_frames:2.5,ort_spinning_enabled:'false'},
 {queue_wait_p50_ms:'<img>',queue_wait_p95_ms:NaN,extrapolation_aborted_frames:-1,ort_spinning_enabled:2}]){
 updateInspectorMetrics(data);
 for(const key of ['queueWaitP50','queueWaitP95','extrapolationAbortedFrames','ortSpinningEnabled']){
  assert.equal(dom[key].textContent,'--',key);
 }
 const sr=buildDicomSr(data,[]);for(const key of Object.keys(zero))assert.equal(sr[key],null,key);
 assert.match(buildAv13Report(data),/Queue Wait<\/th><td>--<\/td><td>--<\/td>/);
 assert.match(buildAv14Report(data),/Extrapolation aborted frames: -- .*ORT spinning: --/);
}
''')

    def test_health_only_transport_refreshes_until_same_frame_data_takes_precedence(self):
        self.run_app(r'''
rightView={update(){},reset(){}};socketConnected=true;appState='running';clearTelemetry();
const frame=(frame_index,data={})=>handleFrame({right:{frame_index,e2e_latency_ms:10,...data}});
const health={native:true,available:true,queue_wait_p50_ms:1,queue_wait_p95_ms:5,
 extrapolation_aborted_frames:2,ort_spinning_enabled:0};
const response={ok:true,json:async()=>health};globalThis.fetch=async()=>response;
frame(0);await refreshAv8Health();frame(1);
assert.equal(dom.queueWaitP95.textContent,'5.000');assert.equal(dom.ortSpinningEnabled.textContent,'OFF');
assert.equal(buildDicomSr(latest.right,[]).extrapolation_aborted_frames,2);
health.queue_wait_p95_ms=8;await refreshAv8Health();assert.equal(dom.queueWaitP95.textContent,'8.000');
let reply;globalThis.fetch=()=>new Promise(resolve=>reply=resolve);
const pending=refreshAv8Health();
frame(2,{queue_wait_p50_ms:2,queue_wait_p95_ms:11,extrapolation_aborted_frames:4,ort_spinning_enabled:true});
reply(response);await pending;
assert.equal(dom.queueWaitP95.textContent,'11.000');assert.equal(dom.ortSpinningEnabled.textContent,'ON');
assert.equal(buildDicomSr(latest.right,[]).extrapolation_aborted_frames,4);
frame(3);assert.equal(dom.queueWaitP50.textContent,'--');
globalThis.fetch=async()=>response;await refreshAv8Health();clearTelemetry();frame(0);
assert.equal(dom.ortSpinningEnabled.textContent,'--');assert.equal(dom.queueWaitP95.textContent,'--');
''')


if __name__ == "__main__":
    unittest.main()
