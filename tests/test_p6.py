import csv
import ctypes
import json
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from engine import cpp_bridge as bridge
from experiments.benchmark_p6 import CLI, DEPTH, ROOT, synthetic_video
from experiments.eval_segmentation import fixture_detector, fixture_video


class DepthContractTests(unittest.TestCase):
    def test_p6_appends_to_unmodified_prefix(self):
        types = (bridge.RtTelemetry, bridge.RtTelemetryEx, bridge.RtTelemetryP2,
                 bridge.RtTelemetryP4, bridge.RtTelemetryP5, bridge.RtTelemetryP6)
        self.assertEqual(list(map(ctypes.sizeof, types)), [216, 264, 512, 536, 560, 616])
        self.assertEqual(bridge.RtTelemetryP6.ep_device_label.offset, 560)
        self.assertEqual(bridge.RtTelemetryP6.relative_depth.offset, 592)

    @unittest.skipUnless(DEPTH.is_file(), 'Run tools/export_lite_depth_onnx.py')
    def test_depth_map_range_and_photometric_order(self):
        import onnxruntime as ort
        self.assertLess(DEPTH.stat().st_size, 1_500_000)
        session = ort.InferenceSession(str(DEPTH), providers=['CPUExecutionProvider'])
        self.assertEqual(session.get_inputs()[0].shape, [1, 3, 128, 128])
        image = np.full((1, 3, 128, 128), .15, dtype=np.float32)
        image[:, :, :, 64:] = .8
        depth, = session.run(None, {'rgb': image})
        self.assertEqual(depth.shape, (1, 1, 128, 128))
        self.assertTrue(np.all((depth >= 0) & (depth <= 1)))
        self.assertGreater(depth[:, :, :, :56].mean(), depth[:, :, :, 72:].mean() + .3)


@unittest.skipUnless(bridge.DEFAULT_DLL_PATH.exists(), 'Build rt_core first')
class P6NativeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.detector = self.directory / 'detector.onnx'
        self.video = self.directory / 'sample.avi'
        fixture_detector(self.detector, channels=5)

    def test_cpu_device_and_packet_agree_after_model_swap(self):
        fixture_video(self.video, frames=4)
        with bridge.CppCoreEngine(self.detector, 416, 416, ep='cpu', io_binding=False,
                                  stream_codec='mjpeg') as core:
            self.assertEqual(core.active_ep, 'CPUExecutionProvider')
            self.assertTrue(core.ep_device_label.startswith('CPU:'))
            core.start(self.video)
            for i in range(3):
                if i == 1:
                    core.set_model(self.detector)
                core.step()
                self.assertEqual(core.poll_latest_view().frame_index, i)
                view = core.telemetry()
                self.assertIsInstance(view, bridge.RtTelemetryP6)
                packet = core.poll_latest_packet()
                magic, size = struct.unpack_from('<4sI', packet)
                self.assertEqual(magic, b'RTFR')
                head = json.loads(bytes(packet[8:8+size]))
                self.assertEqual(head['frame_index'], i)
                self.assertEqual(head['ep_device_label'], view.ep_device_label.decode())
                self.assertEqual(head['ep_device_label'], core.ep_device_label)
                self.assertFalse(head['io_binding'] or head['io_binding_fallback'] or head['ep_fallback'])
                self.assertEqual(head['telemetry']['depth_backend'], 'PROXY')
                for key in ('relative_depth', 'calibrated_sweep_speed', 'axial_motion_score'):
                    self.assertAlmostEqual(head['telemetry'][key], getattr(view, key), delta=.0001)
                self.assertIsNone(core.poll_latest_view())

    def test_legacy_p5_poll_respects_buffer_and_cursor(self):
        fixture_video(self.video, frames=2)
        with bridge.CppCoreEngine(self.detector, 416, 416) as core:
            core.start(self.video)
            core.step()
            guard = (ctypes.c_ubyte * 624)(*([0xAA] * 624))
            old = ctypes.cast(guard, ctypes.POINTER(bridge.RtTelemetryP5))
            view = bridge.RtFrameView()
            self.assertEqual(core._lib.rt_engine_poll_latest_view_p5(
                core._handle, old, None, 0, None, None, 0, None, ctypes.byref(view)), 1)
            self.assertEqual(guard[560:], [0xAA] * 64)
            self.assertIsNone(core.poll_latest_view())
            core.step()
            self.assertEqual(core.poll_latest_view().frame_index, 1)

    def test_unavailable_ep_reports_cpu_not_request(self):
        fixture_video(self.video, frames=1)
        # A constant-output graph cannot provide any assigned accelerator nodes.
        for ep in ('openvino', 'dml', 'auto'):
            with bridge.CppCoreEngine(self.detector, 416, 416, ep=ep, gpu_id=9999) as core:
                core.start(self.video)
                core.step()
                core.poll_latest_view()
                self.assertEqual(core.active_ep, 'CPUExecutionProvider')
                self.assertTrue(core.telemetry().ep_fallback)
                self.assertTrue(core.ep_device_label.startswith('CPU:'))
                self.assertFalse(core.telemetry().io_binding_fallback)

    def test_bad_provider_or_adapter(self):
        with self.assertRaises(bridge.CppCoreError):
            bridge.CppCoreEngine(self.detector, 416, 416, ep='invalid')
        for value in (-1, 2**32):
            with self.assertRaises(ValueError):
                bridge.CppCoreEngine(self.detector, 416, 416, gpu_id=value)

    def test_wrong_depth_contract_is_not_silently_accepted(self):
        fixture_video(self.video, frames=2)
        with bridge.CppCoreEngine(self.detector, 416, 416, depth_model=self.detector) as core:
            with self.assertRaisesRegex(bridge.CppCoreError, 'depth'):
                core.start(self.video)

    @unittest.skipUnless(DEPTH.is_file(), 'Export depth model first')
    def test_onnx_calibration_and_restart(self):
        synthetic_video(self.video, far=True, seed=607, count=15)
        with bridge.CppCoreEngine(self.detector, 560, 480, depth_model=DEPTH,
                                  latency_target_ms=1000) as core:
            core.start(self.video)
            for _ in range(15):
                core.step()
                core.poll_latest_view()
                t = core.telemetry()
                self.assertEqual(t.depth_model_active, 1)
                self.assertTrue(1 < t.relative_depth <= 2.201)
                self.assertAlmostEqual(t.calibrated_sweep_speed,
                                       t.camera_sweep_px_s * t.relative_depth, delta=.0001)
            self.assertGreater(t.axial_motion_score, 0)
            self.assertGreater(t.rapid_frames, 0)
            core.stop()
            core.start(self.video)
            core.step()
            core.poll_latest_view()
            self.assertEqual((t.rapid_frames, t.axial_motion_score, t.calibrated_sweep_speed), (0, 0, 0))

    @unittest.skipUnless(CLI.is_file(), 'Build CLI first')
    def test_offline_near_wall_uses_calibrated_speed(self):
        synthetic_video(self.video, far=False, seed=608, count=16)
        metrics = self.directory / 'metrics.csv'
        cmd = [CLI, '--model', self.detector, '--video', self.video, '--mode', 'fifo',
               '--ep', 'cpu', '--no-governor', '--threads', '1', '--metrics', metrics,
               '--trace', self.directory / 'trace.json', '--gpu-id']
        bad = subprocess.run([*cmd, '-1'], capture_output=True, timeout=15)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn(b'--gpu-id', bad.stderr)
        subprocess.run([*cmd, '0'], capture_output=True, timeout=30, check=True)
        with metrics.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 16)
        self.assertTrue(all(r['io_binding'] == '1' and r['ep_device_label'].startswith('CPU:') for r in rows))
        self.assertTrue(any(r['raw_withdrawal_status'] == '2' for r in rows))
        self.assertTrue(all(r['withdrawal_status'] != '2' and float(r['relative_depth']) < 1 for r in rows))


class P6CockpitTests(unittest.TestCase):
    def test_hardware_and_qc_export(self):
        html = (ROOT / 'web/index.html').read_text('utf-8')
        js = (ROOT / 'web/app.js').read_text('utf-8')
        ids = re.findall(r'\bid="([^"]+)"', html)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertTrue({'scanDepth', 'scanSpeed', 'scanStatus', 'backendBadge'} <= set(ids))
        self.assertIn('dom.scanDepth.textContent = sweep.depth', js)
        report = js[js.index('function exportSummary()'):]
        for token in ('item.device', 'item.sweep.speed', 'item.sweep.depth', 'item.sweep.axial',
                      'escapeHtml(qc?.ep_device_label', 'Not a physical withdrawal speed'):
            self.assertIn(token, report)

    @unittest.skipUnless(shutil.which('node'), 'Node required for JS behavior test')
    def test_calibrated_readout_and_legacy_packet(self):
        js = (ROOT / 'web/app.js').read_text('utf-8')
        source = '\n'.join(js[m.start():js.index('\n  }', m.start())+4] for m in
                           re.finditer(r'  function (?:isFiniteNumber|formatFixed|sweepReadout|showBackend)\(', js))
        script = source + '''
const dom = {backendBadge:{}};
showBackend('DmlExecutionProvider',false,'BIN','DML:GPU2');
console.log(JSON.stringify([dom.backendBadge.textContent, sweepReadout({camera_sweep_px_s:350,
  calibrated_sweep_speed:287, relative_depth:.82, axial_motion_score:0}),
  sweepReadout({camera_sweep_px_s:350}), sweepReadout(null)]));'''
        label, new, old, empty = json.loads(subprocess.check_output(['node', '-'], input=script.encode()))
        self.assertIn('DML:GPU2', label)
        self.assertEqual((new['speed'], new['depth'], new['axial']), ('287.0 px/s', 'Depth 0.82x', '0.00'))
        self.assertEqual(old['speed'], '350.0 px/s raw')
        self.assertEqual(empty['depth'], 'Depth --')
