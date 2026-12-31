import csv
import ctypes
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
import time
import unittest

import cv2
import numpy as np

from engine import cpp_bridge as bridge
from experiments.eval_segmentation import (BUILD, MODEL, ROOT, boundary, fixture_detector,
                                           fixture_video, mask_metrics, synthetic_cases)


class PixelMetricsTests(unittest.TestCase):
    def test_known_overlap_and_empty_masks(self):
        a = np.zeros((8, 8), np.uint8)
        b = a.copy()
        self.assertEqual(mask_metrics(a, b), (1., 1., 1.))
        a[1:5, 1:5] = 255
        self.assertEqual(mask_metrics(a, b), (0., 0., 0.))
        b[1:5, 3:7] = 1
        dice, iou, biou = mask_metrics(a, b)
        self.assertAlmostEqual(dice, .5)
        self.assertAlmostEqual(iou, 1/3)
        self.assertAlmostEqual(biou, 4/20)
        with self.assertRaises(ValueError):
            mask_metrics(a, b[:2])

    def test_boundary_includes_image_edge_and_ignores_intensity(self):
        mask = np.ones((6, 6), bool)
        self.assertEqual(boundary(mask, 1).sum(), 20)
        self.assertEqual(mask_metrics(mask, mask.astype(np.uint8)*255), (1., 1., 1.))
        for image, (x, y, w, h), truth in synthetic_cases(8):
            self.assertEqual(truth.shape, image.shape[:2])
            self.assertEqual(truth.sum(), truth[y:y+h, x:x+w].sum())
            self.assertLess(truth.sum(), w*h)

    @unittest.skipUnless(MODEL.exists(), 'Run tools/export_lite_seg_onnx.py first')
    def test_lite_model_contract(self):
        import onnx
        graph = onnx.load(MODEL).graph
        self.assertLess(MODEL.stat().st_size, 1_500_000)
        self.assertEqual(graph.output[0].name, 'logits')
        for tensor, channels in ((graph.input[0], 3), (graph.output[0], 1)):
            self.assertEqual([d.dim_value for d in tensor.type.tensor_type.shape.dim],
                             [1, channels, 128, 128])
        self.assertTrue(any(node.op_type == 'Conv' and any(
            a.name == 'group' and a.i > 1 for a in node.attribute) for node in graph.node))


@unittest.skipUnless(bridge.DEFAULT_DLL_PATH.exists(), 'Build rt_core.dll first')
class P5IntegrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.detector = self.directory / 'detector.onnx'
        self.video = self.directory / 'clip.avi'
        fixture_detector(self.detector)

    def step(self, core):
        self.assertEqual(core.step(), bridge.RT_RC_OK)
        core.poll_latest_view()
        view = core.telemetry()
        packet = core.poll_latest_packet()
        magic, size = struct.unpack_from('<4sI', packet)
        self.assertEqual(magic, b'RTFR')
        data = json.loads(bytes(packet[8:8+size]))['telemetry']
        self.assertEqual(data['seg_backend'], view.seg_backend_name)
        self.assertEqual(data['scale_calibrated'], bool(view.scale_calibrated))
        for key in ('scale_mm_per_px', 'forceps_span_mm', 'physical_diameter_mm', 'physical_area_mm2'):
            self.assertAlmostEqual(data[key] or 0, getattr(view, key), delta=.0001)
        return view, data

    def test_p5_poll_matches_rtfr_and_only_tracks_lesion(self):
        self.assertEqual(bridge.RtTelemetryP5.seg_backend.offset, ctypes.sizeof(bridge.RtTelemetryP4))
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP5), 560)
        # Exercise measurement, not governor load shedding on a busy test host.
        pixels = fixture_video(self.video, frames=48)
        with bridge.CppCoreEngine(self.detector, 416, 416, forceps_span_mm=8.4,
                                  latency_target_ms=1000, stream_codec="mjpeg") as core:
            core.start(self.video)
            for _ in range(48):
                view, data = self.step(core)
                if view.contour_count:
                    break
                time.sleep(.025)
            else:
                self.fail(f'No mask: runs={view.stage2_runs}, level={view.governor_level}, '
                          f'measured={view.primary_track_measured}, scale={view.scale_mm_per_px}')
            self.assertEqual(view.track_count, 1)
            self.assertEqual(data['seg_backend'], 'HEURISTIC_ROI')
            self.assertAlmostEqual(view.scale_mm_per_px, .12, delta=.006)
            self.assertAlmostEqual(view.physical_area_mm2, pixels*.12**2, delta=10)
            self.assertAlmostEqual(view.physical_diameter_mm, math.sqrt(4*view.physical_area_mm2/math.pi), places=4)
            self.assertAlmostEqual(view.physical_area_mm2,
                                   view.mask_raw_area_pct*view.fov_area/100*view.scale_mm_per_px**2, places=3)

    @unittest.skipUnless(MODEL.exists(), 'Export LitePolypUNet first')
    def test_hot_swap_replay_expiry_and_restart(self):
        fixture_video(self.video, span=0, frames=110)
        with bridge.CppCoreEngine(self.detector, 416, 416, stream_codec="mjpeg") as core:
            core.start(self.video)
            for _ in range(6):
                view, data = self.step(core)
            self.assertFalse(view.scale_calibrated)
            self.assertIsNone(data['physical_diameter_mm'])
            core.configure_stage2(MODEL, 1000)
            with self.assertRaises(bridge.CppCoreError):
                core.configure_stage2(self.detector)
            with self.assertRaises(bridge.CppCoreError):
                core.inject_forceps_span_px(float('nan'))
            core.inject_forceps_span_px(70)
            view, data = self.step(core)
            first = view.frame_index
            self.assertEqual(data['seg_backend'], 'ONNX_SEG')
            self.assertTrue(view.scale_calibrated)
            self.assertIsNone(data['physical_area_mm2'])
            time.sleep(.05)
            got_mask = False
            for age in range(1, 77):
                view, data = self.step(core)
                self.assertEqual(view.frame_index, first + age)
                self.assertEqual(bool(view.scale_calibrated), age <= 75)
                got_mask |= view.physical_diameter_mm > 0
            self.assertTrue(got_mask)
            self.assertIsNone(data['physical_area_mm2'])
            core.inject_forceps_span_px(70)
            self.assertTrue(self.step(core)[0].scale_calibrated)
            core.stop()
            core.start(self.video)
            self.assertFalse(self.step(core)[0].scale_calibrated)
            core.configure_stage2(None)
            self.assertEqual(self.step(core)[1]['seg_backend'], 'HEURISTIC_ROI')

    @unittest.skipUnless((BUILD / 'rt_engine_cli.exe').exists(), 'Build the native CLI first')
    def test_offline_multiclass_binding_and_frame_indexed_reference(self):
        fixture_detector(self.detector, channels=7)
        video = self.directory / 'offline.avi'
        image = np.full((480, 560, 3), (50, 80, 150), np.uint8)
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'FFV1'), 25, (560, 480))
        self.assertTrue(writer.isOpened())
        for _ in range(12):
            writer.write(image)
        writer.release()
        refs = self.directory / 'refs.csv'
        refs.write_text('frame_index,span_px\n7,60\n')
        metrics = self.directory / 'metrics.csv'
        subprocess.run([BUILD / 'rt_engine_cli.exe', '--model', self.detector, '--video', video,
                        '--mode', 'fifo', '--threads', '1', '--forceps-span-mm', '6',
                        '--forceps-replay', refs, '--metrics', metrics, '--trace', self.directory / 'trace.json'],
                       capture_output=True, check=True, timeout=30)
        with metrics.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(row['detections'] == '1' for row in rows))
        self.assertEqual(float(rows[6]['scale_mm_per_px']), 0)
        self.assertAlmostEqual(float(rows[7]['scale_mm_per_px']), .1)
        self.assertAlmostEqual(float(rows[-1]['scale_mm_per_px']), .1)


class CockpitTests(unittest.TestCase):
    def test_physical_panel_and_summary(self):
        html = (ROOT / 'web/index.html').read_text(encoding='utf-8')
        js = (ROOT / 'web/app.js').read_text(encoding='utf-8')
        ids = re.findall(r'\bid="([^"]+)"', html)
        self.assertEqual(len(set(ids)), len(ids))
        self.assertGreaterEqual(len(ids), 93)
        for name in ('scaleStatus', 'scaleValue', 'segBackend', 'physicalSize'):
            self.assertIn(name, ids)
            self.assertIn(f'dom.{name}.textContent', js)
        report = js[js.index('function exportSummary()'):]
        for token in ('Physical Size (mm)', 'Stage 2 Backend', 'item.physical.size', 'item.physical.status'):
            self.assertIn(token, report)

    @unittest.skipUnless(shutil.which('node'), 'Node required for JS behavior test')
    def test_readout_hides_missing_or_expired_measurements(self):
        js = (ROOT / 'web/app.js').read_text(encoding='utf-8')
        source = '\n'.join(js[js.index('  function ' + name):js.index('\n  }', js.index('  function ' + name))+4]
                           for name in ('isFiniteNumber(', 'nativeFlag(', 'hasPhysicalScale(', 'physicalReadout('))
        script = source + '''
const row = {seg_backend:'ONNX_SEG', scale_calibrated:true, scale_mm_per_px:.1,
             forceps_span_mm:7, physical_diameter_mm:5.02, physical_area_mm2:19.77};
console.log(JSON.stringify([physicalReadout(row), physicalReadout({...row, scale_calibrated:false}),
  physicalReadout({...row, physical_area_mm2:null}), physicalReadout(null)]));'''
        results = json.loads(subprocess.check_output(['node', '-'], input=script.encode('utf-8')))
        self.assertEqual(results[0]['size'], 'Est. Ø 5.0 mm · 19.8 mm²')
        self.assertEqual(results[0]['status'], 'CALIBRATED 7.0mm Forceps')
        self.assertEqual(results[1]['status'], 'UNCALIBRATED')
        self.assertTrue(all(row['size'] == '--' for row in results[1:]))
