import ctypes
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from engine import cpp_bridge as bridge
from engine.phi_masker import mask_phi
from experiments.benchmark_chaos import START, false_events, sustained, perturb, summarize
from experiments.benchmark_p6 import CLI, ROOT
from experiments.eval_segmentation import fixture_detector


LEGACY_IDS = """
statePill backendBadge videoSelect engineSelect precisionSelect modalitySelect startBtn
startBtnText pauseBtn stepBtn resetBtn exportBtn traceExportBtn baselinePanel leftFpsVal
leftLatencyVal leftViewport leftFrameCanvas leftFooter leftFrameVal leftBacklogVal
optimizedPanel rightFpsVal rightLatencyVal rightViewport rightFrameCanvas rightFooter
rightFrameVal rightDwellVal rightAreaVal radarHudVal fovToggle flowToggle kalmanToggle
contourToggle packetSize base64Saving legendBaselineVal legendOptimizedVal latencyChart
chartTooltip latencyTableBody rightTrackVal legendAreaVal legendMaskVal areaChart
areaChartTooltip areaTableBody e2eFreshnessVal effectiveFpsVal staleDropVal rightDroppedVal
switchesVal reidCount e2eDetailVal waterfall scanStatus scanSpeed scanDepth governorLevel
stage2Runs physicalSize scaleStatus segBackend scaleValue maskShape bboxExcess maskDiameter
maskFrame opticalModalityVal niceTypeVal niceConfidenceVal jpegEncodeVal mucosalRadarTitle
blindSpotStatus mucosalRadar mucosalRadarDescription mucosalRadarArea mucosalRadarOutline
coverageSuperior coverageInferior coverageLeft coverageRight blindSpotReadout eventCount
engineReadout eventStream connection connectionText transportStatus captureReadout
pipelineStatus notice eventStatus
""".split()


def fixture(directory, frames=9):
    detector = directory / 'test.onnx'
    fixture_detector(detector, channels=5)
    video = directory / 'test.avi'
    image = np.zeros((480, 560, 3), np.uint8)
    cv2.circle(image, (280, 240), 240, (32, 80, 115), -1)
    for x in (4, 474):
        for y in (28, 470):
            cv2.putText(image, 'TEST', (x,y), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,255,255), 2)
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'FFV1'), 25, (560,480))
    if not writer.isOpened():
        raise RuntimeError('FFV1 required')
    try:
        for _ in range(frames):
            writer.write(image)
    finally:
        writer.release()
    return detector, video, image


class P7Contracts(unittest.TestCase):
    def test_exact_center_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, _, image = fixture(Path(tmp), 1)
        original = image.copy()
        self.assertEqual(mask_phi(image, 'off'), 0)
        np.testing.assert_array_equal(image, original)
        self.assertEqual(mask_phi(image), 4)
        y,x = np.ogrid[:480,:560]
        inside = (x-280)**2 + (y-240)**2 <= 240**2
        np.testing.assert_array_equal(image[inside], original[inside])
        self.assertLess(int(image[:32,:80].max()), 128)
        self.assertEqual(mask_phi(image), 0)
        with self.assertRaises(ValueError):
            mask_phi(image, 'unknown')

    def test_abi_offsets(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP6), 616)
        self.assertTrue(issubclass(bridge.RtTelemetryP7, bridge.RtTelemetryP6))
        for index, name in enumerate(('phi_masked_regions', 'hard_cases_mined', 'hard_cases_dropped',
                                      'hard_case_errors', 'gallery_recoveries', 'phi_mode')):
            self.assertEqual(getattr(bridge.RtTelemetryP7, name).offset, 616 + 4 * index)
        self.assertEqual(bridge.RtTelemetryP7.phi_mask_ms.offset, 640)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP7), 648)

    def test_no_imputed_negatives_or_recovery(self):
        rows = [{'ids': ids} for ids in ([1], [1], [], [1], [1])]
        self.assertIsNone(false_events(rows, [], 25)['fpm'])
        self.assertEqual(false_events(rows, [0,1,3,4], 25),
                         {'seconds': .16, 'events': 2, 'fpm': 750})
        self.assertIsNone(sustained(rows, 0, lambda r: r['ids']))
        self.assertEqual(sustained(rows, 1, lambda r: True), 0)
        image = np.zeros((96,128,3), np.uint8)
        np.testing.assert_array_equal(perturb(image, 'wash', 16, 3),
                                      perturb(image+255, 'wash', 16, 3))

    def test_negative_episodes_do_not_bridge_unlabeled_time(self):
        rows = [{'ids': [7]} for _ in range(5)]
        self.assertEqual(false_events(rows, [0, 1, 3, 4], 25),
                         {'seconds': .16, 'events': 2, 'fpm': 750})
        rows[1]['ids'] = []
        self.assertEqual(false_events(rows, [0, 1, 2], 25),
                         {'seconds': .12, 'events': 2, 'fpm': 1000})
        self.assertEqual(false_events(rows, [], 25),
                         {'seconds': 0, 'events': None, 'fpm': None})

    def test_recovery_requires_observed_original_identity(self):
        end = START + 2
        rows = [dict(primary=7, ids=[7], gallery_ids=[], level=0, phi_ms=.01, bad=False,
                     noise=0, hsv=0, gallery=0, matched=False, ms=2, masked=0)
                for _ in range(end + 4)]
        rows[START - 1]['ids'] = [8]  # Predicted primary is not an observed original.
        rows[end]['gallery_ids'] = [7]
        rows[-1].update(gallery=1, hsv=1)
        result = summarize(rows, end, 25, {}, False)
        self.assertIsNone(result['original'])
        self.assertFalse(result['lost'])
        self.assertIsNone(result['gallery_delay'])
        self.assertIsNone(result['same_id_delay'])
        self.assertIsNone(result['real_negative']['fpm'])
        rows[START - 1]['ids'] = [7]
        rows[START]['ids'] = []
        result = summarize(rows, end, 25, {}, False)
        self.assertTrue(result['lost'])
        self.assertEqual(result['gallery_delay'], 0)
        self.assertEqual(result['same_id_delay'], 0)
        rows[end]['gallery_ids'] = [8]
        for row in rows[end:]:
            row['ids'] = [8]
        result = summarize(rows, end, 25, {}, False)
        self.assertIsNone(result['gallery_delay'])
        self.assertIsNone(result['same_id_delay'])
        self.assertEqual(result['measured_delay'], 0)

    def test_chaos_rejects_invalid_target_before_writing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'should-not-exist.jsonl'
            for target in ('0', '-1', 'nan', 'inf', '-inf'):
                with self.subTest(target=target):
                    result = subprocess.run(
                        [sys.executable, str(ROOT/'experiments/benchmark_chaos.py'),
                         '--target-ms=' + target, '--output', str(path)],
                        capture_output=True, timeout=15)
                    self.assertEqual(result.returncode, 2)
                    self.assertIn(b'--target-ms must be positive and finite', result.stderr)
                    self.assertFalse(path.exists())

    def test_all_p6_ids_retained(self):
        html = (ROOT/'web/index.html').read_text('utf8')
        ids = re.findall(r'\bid="([^"]+)"', html)
        self.assertEqual(len(LEGACY_IDS), 94)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(set(LEGACY_IDS + ['phiMaskedRegions', 'hardCasesMined', 'dicomSrBtn']) - set(ids))
        self.assertIn('Export DICOM-SR', html)
        self.assertIn('not a conformant dicom dataset', html.lower())
        for name in ('app.js', 'index.html', 'style.css'):
            with self.subTest(file=name):
                self.assertIsNone(re.search(r'[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]',
                                            (ROOT/'web'/name).read_text('utf8')))

    @unittest.skipUnless(shutil.which('node'), 'JS behavior requires Node')
    def test_sr_download_and_missing_measurements(self):
        js = (ROOT/'web/app.js').read_text('utf8')
        names = 'isFiniteNumber|radarCoverage|pairedMask|validContour|lesionMeasurement|safeDeviceLabel|av6Snapshot|av7Snapshot|av8Snapshot|av9Snapshot|av10Snapshot|av11Snapshot|av12Snapshot|av13Snapshot|av14Snapshot|av15Snapshot|hasAv16Telemetry|av16Snapshot|av17Snapshot|av18Snapshot|nativeCount|nativeFlag|latencyValue|eqiDecomposition|buildDicomSr|exportDicomSr'
        names += '|safetySnapshot|sweepSnapshot|sweepProjection'
        source = '\n'.join(re.findall(r'  const (?:LATENCY_STAGES|LATENCY_PERCENTILES|EQI_COMPONENTS|PRIVACY_MODES|HUD_STYLES) = .*?;', js)) + '\n'
        source += '\n'.join(js[m.start():js.index('\n  }', m.start())+4] for m in
                           re.finditer(r'  function (?:' + names + r')\(',js))
        source += """
const r={primary_track_id:7,mask_track_id:7,frame_index:9,mask_frame_index:8,primary_track_measured:true,
  scale_calibrated:true,scale_mm_per_px:.1,forceps_span_mm:7,physical_diameter_mm:6,physical_area_mm2:28,
  contour:[[0,.2],[1,.3],[.4,.5]],ep_device_label:'CPU:AVX2',video:'SECRET.mp4',PatientID:'SECRET',
  phi_mode:1,phi_masked_regions:2,hard_cases_mined:3,quadrant_coverage:[0,75,80,99],caution_frames:1,rapid_frames:2,
  frame_width:560,frame_height:480};
let blob, clicked=false;
const latest={right:r}, lesionGroups=new Map([[7,lesionMeasurement(r)]]), sweepPath=[];
const link={click:()=>{clicked=true},remove:()=>{}},
  document={createElement:()=>link,body:{appendChild:()=>{}}},window={setTimeout:()=>{}};
const URL={createObjectURL:b=>{blob=b;return 'blob:test'}};
exportDicomSr();
const missing={...r,ep_device_label:'SECRET/path',scale_calibrated:false,rapid_frames:null,contour:[]};
blob.text().then(text=>console.log(JSON.stringify([clicked,link.download,JSON.parse(text),
  buildDicomSr(missing,[lesionMeasurement(missing)]),lesionMeasurement({...r,mask_track_id:9})])));
"""
        raw = subprocess.check_output(['node','-'], input=source.encode())
        self.assertNotIn(b'SECRET', raw)
        clicked, filename, report, missing, mismatch = json.loads(raw)
        self.assertTrue(clicked)
        self.assertIsNone(mismatch)
        self.assertEqual(filename, 'research-dicom-sr.json')
        self.assertEqual((report['TemplateIdentifier'], report['Code']), ('1500', 'DCM:126000'))
        self.assertIn('semantic research JSON', report['Disclaimer'])
        self.assertIn('not a conformant DICOM dataset', report['Disclaimer'])
        device, measurements = report['ContentSequence']
        self.assertEqual(device['ContentSequence'][0]['TextValue'], 'CPU:AVX2')
        groups_by_name = {group['ConceptName']: group['ContentSequence']
                          for group in measurements['ContentSequence']}
        qc = groups_by_name['Withdrawal QC']
        coverage = groups_by_name['Mucosal coverage']
        privacy = groups_by_name['Privacy at latest snapshot']
        lesion = groups_by_name['Measurement Group']
        self.assertEqual(qc[0]['NumericValue'], 70)
        self.assertEqual([v['NumericValue'] for v in coverage], [0,75,80,99])
        self.assertEqual([v['NumericValue'] for v in privacy[1:3]], [2,3])
        self.assertEqual([(v['NumericValue'], v['Unit']) for v in lesion[4:6]], [(6,'mm'),(28,'mm2')])
        self.assertEqual(lesion[-1]['GraphicData'], [[0,.2],[1,.3],[.4,.5]])
        self.assertEqual([v['NumericValue'] for v in lesion[6:9]], [7,560,480])
        self.assertEqual(privacy[0]['TextValue'], 'corners')
        self.assertEqual(privacy[1]['ConceptName'], 'Masked regions this frame')
        groups = missing['ContentSequence'][1]['ContentSequence']
        self.assertIsNone(groups[0]['ContentSequence'][0]['NumericValue'])
        self.assertIsNone(groups[-1]['ContentSequence'][4]['NumericValue'])
        self.assertIsNone(groups[-1]['ContentSequence'][-1]['GraphicData'])

    @unittest.skipUnless(shutil.which('node'), 'JS behavior requires Node')
    def test_measurement_and_unknown_value_boundaries(self):
        js = (ROOT/'web/app.js').read_text('utf8')
        names = 'isFiniteNumber|radarCoverage|pairedMask|validContour|lesionMeasurement|safeDeviceLabel|av6Snapshot|av7Snapshot|av8Snapshot|av9Snapshot|av10Snapshot|av11Snapshot|av12Snapshot|av13Snapshot|av14Snapshot|av15Snapshot|hasAv16Telemetry|av16Snapshot|av17Snapshot|av18Snapshot|nativeCount|nativeFlag|latencyValue|eqiDecomposition|buildDicomSr'
        names += '|safetySnapshot|sweepSnapshot'
        source = '\n'.join(re.findall(r'  const (?:LATENCY_STAGES|LATENCY_PERCENTILES|EQI_COMPONENTS|PRIVACY_MODES|HUD_STYLES) = .*?;', js)) + '\n'
        source += '\n'.join(js[m.start():js.index('\n  }', m.start())+4] for m in
                           re.finditer(r'  function (?:' + names + r')\(', js))
        source += r'''
const r={primary_track_id:7,mask_track_id:7,frame_index:9,mask_frame_index:8,primary_track_measured:1,
  scale_calibrated:1,scale_mm_per_px:.1,forceps_span_mm:7,physical_diameter_mm:6,physical_area_mm2:28,
  contour:[[0,.2],[1,.3],[.4,.5]]};
const invalidPair=[{primary_track_measured:0},{primary_track_measured:'true'},{mask_track_id:8},
  {primary_track_id:null,mask_track_id:null},{primary_track_id:0,mask_track_id:0},
  {primary_track_id:1.5,mask_track_id:1.5},{mask_frame_index:-1},{mask_frame_index:10},
  {frame_index:-1},{frame_index:null},{mask_frame_index:'8'}];
const badContours=[[],[[0,0],[1,1]],Array(25).fill([0,0]),[[0,0],[1,1],[NaN,.2]],
  [[0,0],[1,1],[-.1,.2]],[[0,0],[1,1],[1.1,.2]],[[0,0],[1,1],['.1',.2]],
  [[0,0],[1,1],[null,.2]],[[0,0],[1,1],[.1,.2,0]]];
const uncalibrated=[{scale_calibrated:0},{scale_calibrated:'true'},{scale_mm_per_px:0},
  {scale_mm_per_px:NaN},{forceps_span_mm:-1}].map(x=>lesionMeasurement({...r,...x}));
const missing=buildDicomSr({frame_index:0,frame_width:0,frame_height:-1,caution_frames:null,
  rapid_frames:null,phi_mode:99,phi_masked_regions:null,quadrant_coverage:[0,25,null,90]},[]);
const qc=[{frame_index:0,caution_frames:0,rapid_frames:0},
  {frame_index:0,caution_frames:1,rapid_frames:1},
  {frame_index:9,caution_frames:-1,rapid_frames:0},
  {frame_index:9,caution_frames:'1',rapid_frames:0}].map(x=>
    buildDicomSr(x,[]).ContentSequence[1].ContentSequence[0].ContentSequence[0].NumericValue);
console.log(JSON.stringify({valid:lesionMeasurement(r),pairs:invalidPair.map(x=>lesionMeasurement({...r,...x})),
  contours:badContours.map(contour=>lesionMeasurement({...r,contour}).points),uncalibrated,missing,qc,
  invalidCoverage:radarCoverage({quadrant_coverage:[-1,25,80,99]})}));
'''
        result = json.loads(subprocess.check_output(['node', '-'], input=source.encode(), timeout=10))
        self.assertEqual((result['valid']['scale'], result['valid']['diameter'], result['valid']['area']),
                         (.1, 6, 28))
        self.assertTrue(all(value is None for value in result['pairs']))
        self.assertTrue(all(value is None for value in result['contours']))
        for measurement in result['uncalibrated']:
            self.assertTrue(all(measurement[key] is None for key in ('scale', 'forceps', 'diameter', 'area')))
        self.assertIsNone(result['invalidCoverage'])
        self.assertEqual(result['qc'], [100, None, None, None])
        observer, measurements = result['missing']['ContentSequence']
        self.assertTrue(all(value.get('TextValue', value.get('NumericValue')) is None
                            for value in observer['ContentSequence']))
        self.assertTrue(all(value['NumericValue'] is None
                            for value in measurements['ContentSequence'][1]['ContentSequence']))
        self.assertIsNone(measurements['ContentSequence'][2]['ContentSequence'][1]['NumericValue'])

    @unittest.skipUnless(shutil.which('node'), 'JS behavior requires Node')
    def test_live_frame_export_keeps_track_pairs_and_resets(self):
        js = (ROOT/'web/app.js').read_text('utf8')
        setup = r'''
const elements=new Map(), downloads=[], timers=[];
class Element {
  constructor(){this.checked=true;this.value='cpp';this.dataset={};this.style={setProperty(){}};
    this.children=[];this.listeners={};this.textContent='';this.disabled=false;}
  get parentElement(){return this;}
  get previousElementSibling(){return this;}
  get firstChild(){return this.children[0];}
  addEventListener(name,callback){this.listeners[name]=callback;}
  querySelector(){return new Element();}
  querySelectorAll(){return [];}
  setAttribute(){}
  toggleAttribute(){}
  append(...values){this.children.push(...values);}
  appendChild(value){value.attached=true;this.children.push(value);}
  removeChild(value){this.children.splice(this.children.indexOf(value),1);}
  remove(){this.attached=false;}
  replaceChildren(){this.children=[];}
  insertRow(){return {insertCell:()=>new Element()};}
  click(){if(this.download)downloads.push({name:this.download,attached:this.attached});
    else if(!this.disabled)return this.listeners.click?.();}
}
const document={getElementById:id=>{if(!elements.has(id))elements.set(id,new Element());return elements.get(id);},
  querySelectorAll:()=>[],createElement:()=>new Element(),addEventListener(){},body:new Element()};
const window={location:{origin:'http://localhost:1001'},requestAnimationFrame(){},addEventListener(){},
  setTimeout:callback=>{timers.push(callback);return timers.length;},clearTimeout(){}};
const blobs=[],revoked=[];
URL.createObjectURL=blob=>{blobs.push(blob);return 'blob:'+blobs.length;};
URL.revokeObjectURL=url=>revoked.push(url);
'''
        body = r'''
  echartsSourceReady=Promise.resolve('');
  rightView={update(){},reset(){}};
  clearTelemetry();
  bindEvents();
  const initiallyDisabled=dom.dicomSrBtn.disabled;
  const r={frame_index:9,mask_frame_index:8,primary_track_id:7,mask_track_id:7,primary_track_measured:1,
    scale_calibrated:1,scale_mm_per_px:.1,forceps_span_mm:7,physical_diameter_mm:6,physical_area_mm2:28,
    frame_width:560,frame_height:480,contour:[[0,.2],[1,.3],[.4,.5]],
    PatientName:'SYNTHETIC_PRIVATE_MARKER',video:'SYNTHETIC_PRIVATE_MARKER.mp4',
    ep_device_label:'D:/SYNTHETIC_PRIVATE_MARKER',seg_backend:'SYNTHETIC_PRIVATE_MARKER',
    depth_backend:'SYNTHETIC_PRIVATE_MARKER',active_ep:'SYNTHETIC_PRIVATE_MARKER',
    phi_mode:0,phi_masked_regions:2,hard_cases_mined:3,e2e_latency_ms:12};
  overlayState.fov=overlayState.flow=overlayState.kalman=false;
  const contourPaints=[r,{...r,mask_track_id:8},{...r,mask_frame_index:10},
    {...r,primary_track_measured:0},{...r,contour:Array(25).fill([0,0])}].map(overlay=>{
      let painted=0;
      const ctx={save(){},restore(){},beginPath(){},moveTo(){},lineTo(){},closePath(){},
        fill(){painted++;},stroke(){}};
      VideoView.prototype.drawOverlay.call({overlay},ctx,0,0,1,560,480);
      return painted;
    });
  handleFrame({right:r});
  handleFrame({right:{...r,frame_index:10,primary_track_id:8}});
  dom.dicomSrBtn.click();
  const second={...r,frame_index:11,mask_frame_index:11,primary_track_id:8,mask_track_id:8,
    physical_diameter_mm:8,physical_area_mm2:50,frame_width:800,frame_height:600,
    contour:[[.1,.1],[.5,.2],[.6,.6]]};
  handleFrame({right:second});
  second.contour[0][0]=.9;
  handleFrame({right:{...r,frame_index:12,mask_frame_index:12,scale_calibrated:0,
    physical_diameter_mm:0,physical_area_mm2:0,contour:[[.2,.2],[.4,.2],[.4,.4]]}});
  dom.dicomSrBtn.click();
  latest.video='SYNTHETIC_PRIVATE_MARKER.mp4';
  actualEngine=modelPrecision='SYNTHETIC_PRIVATE_MARKER';
  addEvent('SYNTHETIC_PRIVATE_MARKER');
  await dom.exportBtn.click();
  clearTelemetry();
  const resetDisabled=dom.dicomSrBtn.disabled;
  handleFrame({right:{...r,frame_index:0,mask_frame_index:0,primary_track_id:9,mask_track_id:9,
    scale_calibrated:0}});
  dom.dicomSrBtn.click();
  timers.forEach(callback=>callback());
  Promise.all(blobs.map(blob=>blob.text())).then(texts=>console.log(JSON.stringify({initiallyDisabled,
    resetDisabled,downloads,revoked,contourPaints,html:texts[2],
    reports:texts.filter((_,i)=>blobs[i].type==='application/json').map(text=>JSON.parse(text))})));
'''
        self.assertIn('\n  init();\n})();', js)
        script = setup + js.replace('\n  init();\n})();', '\n(async()=>{' + body + '\n})();\n})();')
        raw = subprocess.check_output(['node', '-'], input=script.encode(), timeout=10)
        self.assertNotIn(b'SYNTHETIC_PRIVATE_MARKER', raw)
        result = json.loads(raw)
        self.assertTrue(result['initiallyDisabled'])
        self.assertTrue(result['resetDisabled'])
        self.assertEqual(result['contourPaints'], [1, 0, 0, 0, 0])
        sr_download = {'name': 'research-dicom-sr.json', 'attached': True}
        self.assertEqual(result['downloads'], [sr_download, sr_download,
                         {'name': 'endoscope-summary.html', 'attached': True}, sr_download])
        self.assertEqual(result['revoked'], ['blob:1', 'blob:2', 'blob:3', 'blob:4'])
        self.assertIn('Source filenames and free-text events are omitted for privacy', result['html'])
        groups = [[{v['ConceptName']: v for v in g['ContentSequence']}
                   for g in report['ContentSequence'][1]['ContentSequence']
                   if g['ConceptName'] == 'Measurement Group'] for report in result['reports']]
        self.assertEqual([g['Session track']['NumericValue'] for g in groups[0]], [7])
        self.assertEqual([g['Session track']['NumericValue'] for g in groups[1]], [7, 8])
        self.assertEqual([g['Estimated area']['NumericValue'] for g in groups[1]], [28, 50])
        self.assertEqual([g['Display frame width']['NumericValue'] for g in groups[1]], [560, 800])
        self.assertEqual(groups[1][0]['Lesion contour']['GraphicData'], [[0,.2],[1,.3],[.4,.5]])
        self.assertEqual(groups[1][1]['Lesion contour']['GraphicData'], [[.1,.1],[.5,.2],[.6,.6]])
        self.assertEqual([g['Session track']['NumericValue'] for g in groups[2]], [9])
        self.assertIsNone(groups[2][0]['Estimated area']['NumericValue'])

@unittest.skipUnless(bridge.DEFAULT_DLL_PATH.exists(), 'Build rt_core first')
class NativeP7(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.model, self.video, self.source = fixture(self.dir)

    def test_shared_cursor_and_canaries(self):
        with bridge.CppCoreEngine(self.model,560,480) as core:
            core.start(self.video)
            for i, (suffix, size) in enumerate(zip(('', '_ex','_p2','_p4','_p5','_p6','_p7'),
                                                  (216,264,512,536,560,616,648))):
                core.step()
                raw = (ctypes.c_ubyte * (size + 64))(*([0xBB] * (size + 64)))
                poll = getattr(core._lib, 'rt_engine_poll_latest_view' + suffix)
                view = bridge.RtFrameView()
                self.assertEqual(poll(core._handle,ctypes.cast(raw,poll.argtypes[1]), None,0,None,
                                      None,0,None,ctypes.byref(view)),1)
                self.assertEqual(raw[size:], [0xBB]*64)
                self.assertEqual(bridge.RtTelemetry.from_buffer(raw).frame_index, i)
                self.assertIsNone(core.poll_latest_view())

    def test_packet_and_view_privacy(self):
        expected = self.source.copy()
        mask_phi(expected)
        with bridge.CppCoreEngine(self.model,560,480,render_annotations=False,stream_codec='mjpeg') as core:
            core.start(self.video)
            core.step()
            view = core.poll_latest_view()
            data = core.telemetry()
            self.assertIsInstance(data, bridge.RtTelemetryP7)
            self.assertEqual(data.phi_masked_regions, 4)
            np.testing.assert_array_equal(np.frombuffer(view.readonly_bytes(),np.uint8),expected.ravel())
            packet = core.poll_latest_packet()
            magic, length = struct.unpack_from('<4sI',packet)
            self.assertEqual(magic,b'RTFR')
            meta = json.loads(bytes(packet[8:8+length]))['telemetry']
            for key, _ in bridge.RtTelemetryP7._fields_:
                self.assertAlmostEqual(meta[key],getattr(data,key),places=6)
            image = cv2.imdecode(np.frombuffer(packet[8+length:],np.uint8),1)
            self.assertLess(int(image[:32,:80].max()),128)
            core.stop()
            self.assertEqual(core.mining_stats(), (0,0,0))

    def test_explicit_off_and_restart(self):
        with bridge.CppCoreEngine(self.model,560,480,render_annotations=False,phi_mask='off',
                                  mine_dir=self.dir/'unused') as core:
            for _ in range(2):
                core.start(self.video)
                self.assertLess(core._lib.rt_engine_configure_p7(core._handle,b'auto',b''),0)
                core.step()
                frame = core.poll_latest_view()
                self.assertEqual(bytes(frame.readonly_bytes()), self.source.tobytes())
                self.assertEqual(core.telemetry().phi_masked_regions,0)
                core.stop()
                self.assertEqual(core.mining_stats(), (0,0,0))
            self.assertFalse((self.dir/'unused').exists())

    def test_recording_before_ring(self):
        path = self.dir/'sample.rtrec'
        subprocess.run([str(CLI),'--model', str(self.model), '--video', str(self.video), '--mode','ring',
                        '--metrics',str(self.dir/'metrics.csv'),'--trace',str(self.dir/'trace.json'),
                        '--record',str(path)], cwd=ROOT, check=True, capture_output=True)
        expected = self.source.copy()
        mask_phi(expected)
        with path.open('rb') as file:
            file.seek(40)
            for _ in range(9):
                _,size,_ = struct.unpack('<QII',file.read(16))
                self.assertEqual(file.read(size),expected.tobytes())
