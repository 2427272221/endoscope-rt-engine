"""AV-16 artifact, recovery and active bitrate displays and offline downloads."""
import shutil
import unittest

import test_av4_web


@unittest.skipUnless(shutil.which("node"), "Node required for cockpit consumers")
class Av16BrowserTests(unittest.TestCase):
    run_app = staticmethod(test_av4_web.Av4JavascriptTests.run_app)

    def test_live_and_exported_values_distinguish_target_and_recovered_packets(self):
        self.run_app(r'''
rightView={updatePacket(blob,right){assert.equal(right.protocol,'RTFR');assert.equal(right.glare_ratio,.125)},reset(){}};
clearTelemetry();bindEvents();echartsSourceReady=Promise.resolve('');
const data={glare_ratio:.125,artifact_suppressed_frames:7,fec_recovered_packets:2**35+9,current_target_bitrate_kbps:1830};
handlePacket(envelope({protocol:'RTFR',legacy:true,patch:{...data,telemetry:{e2e_latency_ms:12,
 abr_target_bitrate_kbps:2200,stream_bitrate_kbps:1992,rtp_retransmitted_packets:31,rtp_packets_sent:257}}}));
assert.equal(dom.glareRatio.textContent,'12.50 %');assert.equal(dom.artifactSuppressedFrames.textContent,'7');
assert.equal(dom.fecRecoveredPackets.textContent,String(2**35+9));assert.equal(dom.currentTargetBitrateKbps.textContent,'1830 kbps');
await dom.dicomSrBtn.click();await dom.exportBtn.click();
const sr=JSON.parse(await blobs[0].text()),html=await blobs[1].text();
for(const [field,value] of Object.entries(data))assert.equal(sr[field],value,field);
const items=sr.ContentSequence[1].ContentSequence.find(g=>g.ConceptName==='Image artifacts and RTP recovery').ContentSequence;
assert.deepEqual(Object.fromEntries(items.map(i=>[i.ConceptName,[i.NumericValue,i.Unit]])),{
 'Specular glare ratio':[.125,'1'],'Artifact-suppressed frames':[7,'1'],
 'FEC recovered packets':[2**35+9,'1'],'Current ABR target':[1830,'kbit/s']});
for(const text of ['Specular glare: 12.50 %','Artifact-suppressed frames: 7',`FEC recovered packets: ${2**35+9}`,
 'Current ABR target: 1830 kbps',"connect-src 'none'"])assert.ok(html.includes(text),text);
assert.doesNotMatch(html,/<(?:script|img|link)\b[^>]*(?:src|href)=["']https?:/i);
''')

    def test_zero_missing_legacy_and_invalid_values_do_not_alias_each_other(self):
        self.run_app(r'''
rightView={update(){},reset(){}};clearTelemetry();
const zero={glare_ratio:0,artifact_suppressed_frames:0,fec_recovered_packets:0,current_target_bitrate_kbps:0};
updateInspectorMetrics(zero);
assert.equal(dom.glareRatio.textContent,'0.00 %');assert.equal(dom.artifactSuppressedFrames.textContent,'0');
assert.equal(dom.fecRecoveredPackets.textContent,'0');assert.equal(dom.currentTargetBitrateKbps.textContent,'0 kbps');
const sr=buildDicomSr(zero,[]);for(const key of Object.keys(zero))assert.equal(sr[key],0,key);
for(const data of [{glare_ratio:.4,abr_target_bitrate_kbps:1800,rtp_retransmitted_packets:72},
 {glare_ratio:1.01,artifact_suppressed_frames:1.5,fec_recovered_packets:-1,current_target_bitrate_kbps:2**31},
 {glare_ratio:-.01,artifact_suppressed_frames:Infinity,fec_recovered_packets:2**53,current_target_bitrate_kbps:-1},
 {glare_ratio:'<img>',artifact_suppressed_frames:'3',fec_recovered_packets:true,current_target_bitrate_kbps:'<img>'}]){
 updateInspectorMetrics(data);
 assert.equal(dom.glareRatio.textContent,'-- %');assert.equal(dom.artifactSuppressedFrames.textContent,'--');
 assert.equal(dom.fecRecoveredPackets.textContent,'--');assert.equal(dom.currentTargetBitrateKbps.textContent,'-- kbps');
 const sr=buildDicomSr(data,[]);for(const key of Object.keys(zero))assert.equal(sr[key],null,key);
 const html=buildAv16Report(data);assert.doesNotMatch(html,/<img|1800|NaN|Infinity/);
 assert.match(html,/Specular glare: -- % .*Artifact-suppressed frames: --/);
}
''')

    def test_health_fills_legacy_frames_but_never_replaces_newer_packet_values(self):
        self.run_app(r'''
rightView={update(){},reset(){}};socketConnected=true;appState='running';clearTelemetry();
const frame=(frame_index,data={})=>handleFrame({right:{frame_index,e2e_latency_ms:10,glare_ratio:.4,...data}});
const health={native:true,available:true,glare_ratio:.25,artifact_suppressed_frames:4,
 fec_recovered_packets:3,current_target_bitrate_kbps:1210};
const response={ok:true,json:async()=>health};globalThis.fetch=async()=>response;
frame(0);await refreshAv8Health();frame(1);
assert.equal(dom.glareRatio.textContent,'25.00 %');assert.equal(dom.fecRecoveredPackets.textContent,'3');
health.fec_recovered_packets=5;await refreshAv8Health();assert.equal(dom.fecRecoveredPackets.textContent,'5');
let reply;globalThis.fetch=()=>new Promise(resolve=>reply=resolve);
const pending=refreshAv8Health();
frame(2,{glare_ratio:1,artifact_suppressed_frames:7,fec_recovered_packets:6,current_target_bitrate_kbps:1910});
reply(response);await pending;
assert.equal(dom.glareRatio.textContent,'100.00 %');assert.equal(dom.currentTargetBitrateKbps.textContent,'1910 kbps');
assert.equal(buildDicomSr(latest.right,[]).fec_recovered_packets,6);
frame(3);assert.equal(dom.fecRecoveredPackets.textContent,'--');
globalThis.fetch=async()=>response;await refreshAv8Health();clearTelemetry();frame(0);
assert.equal(dom.currentTargetBitrateKbps.textContent,'-- kbps');assert.equal(dom.glareRatio.textContent,'-- %');
''')


if __name__ == "__main__":
    unittest.main()
