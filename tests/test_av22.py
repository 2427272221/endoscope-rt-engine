import ctypes
from pathlib import Path
import tempfile
import time
import unittest

import cv2
from fastapi.testclient import TestClient
import numpy as np

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, create_app
from experiments.benchmark_av22 import FRAMES, STAGES, analyze
from experiments.eval_segmentation import fixture_detector
import test_av4_web


class BenchmarkTraceTests(unittest.TestCase):
    def test_injected_window_is_distinct_from_later_trips(self):
        events = []
        for frame in range(FRAMES):
            tick = (frame + 1) * 100_000
            bypass = 4 <= frame < 11 or 21 <= frame < 26
            decision = tick + {4: 150_000, 5: 60_000}.get(frame, 0)
            base = dict(pid=1, tid=1, args={'frame': frame})
            for name in STAGES:
                if bypass and name not in ('Decode', 'Encode') and not (frame == 4 and name in ('Preprocess', 'Infer')):
                    continue
                duration = 625_000 if frame == 4 and name == 'Infer' else 100
                start = decision + 3000 if name == 'Encode' else tick + (2000 if name == 'Track' else 0)
                events.append(dict(base, ph='X', name=name, ts=start, dur=duration))
            if bypass:
                events.append(dict(base, ph='i', name='Bypass', ts=decision))
            if frame in (6, 21):
                events.append(dict(base, ph='i', name='OPEN_BYPASS', ts=tick))
            if frame in (11, 26):
                events.append(dict(base, ph='i', name='HALF_OPEN', ts=tick))
                events.append(dict(base, ph='i', name='CLOSED', ts=tick + 1000))
        row = analyze({'traceEvents': events}, True)
        self.assertEqual((row['first_bypass_ms'], row['trip_latency_ms']), (150, 200))
        self.assertEqual((row['injected_bypass_frames'], row['additional_bypass_frames']), (7, 5))
        self.assertEqual((row['probe_frame'], row['recovery_ms'], row['additional_trips']), (11, 76, 1))
        with self.assertRaises(ValueError):
            analyze({'traceEvents': [e for e in events if e['name'] != 'CLOSED' or e['args']['frame'] != 26]}, True)


class SafetyTests(unittest.TestCase):
    def test_layout_and_idle(self):
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP29), 2528)
        self.assertEqual([getattr(bridge.RtTelemetryP29, k).offset for k in bridge.AV22_FIELDS],
                         [2488, 2496, 2504, 2508, 2512, 2520])
        with TestClient(create_app()) as client:
            self.assertEqual(client.get('/api/health').json()['schema_version'], 36)
            self.assertEqual(client.get('/api/trace/chrome').json(), {'traceEvents': []})

    def test_bypass_bytes_recovery_and_trace(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as directory:
            root = Path(directory)
            model, video, store = root / 'model.onnx', root / 'raw.avi', root / 'cases.jsonl'
            fixture_detector(model, channels=5)
            frames = np.random.default_rng(29).integers(25, 195, (12, 240, 320, 3), dtype=np.uint8)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'FFV1'), 25, (320, 240))
            self.assertTrue(writer.isOpened())
            try:
                for frame in frames:
                    writer.write(frame)
            finally:
                writer.release()
            gateway = CompareEngine(case_store=store)
            # Isolate the injected 150 ms watchdog stall from the separate
            # end-to-end latency interlock on busy hosts.
            with bridge.CppCoreEngine.create(model, 320, 240, ep='cpu', threads=1, gpu_preprocess='cpu',
                    render_annotations=True, burn_osd=True, async_media=False, audio_source='off', latency_target_ms=1000,
                    stream_codec='mjpeg', phi_mask='off', case_store=store) as core, TestClient(
                    create_app(case_store=store)) as client:
                gateway._ctx.native_engine = core
                gateway._ctx.active_engine, gateway._ctx.state = 'cpp', 'paused'
                client.app.state.active_engine = gateway
                with self.assertRaises(ValueError):
                    core.configure_watchdog(0)
                core.configure_watchdog(150, 3)
                core.start(video)
                for index in range(10):
                    if index == 9:
                        time.sleep(0.65)
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    frame = core.poll_latest_view()
                    self.assertEqual(frame.frame_index, index)
                    stats = core.av22_telemetry()
                    self.assertEqual(core.av23_telemetry()['clinical_interlock_active'], 4 <= index < 9)
                    self.assertEqual(stats['hotpath_alloc_count'], 0)
                    if 4 <= index < 9:
                        self.assertTrue(stats['bypass_active'])
                        self.assertEqual(frame.readonly_bytes(), frames[index].tobytes())
                        self.assertEqual(core.telemetry().track_count, 0)
                    if index == 7:
                        self.assertEqual(stats['watchdog_state'], 1)
                health = client.get('/api/health').json()
                self.assertEqual(health['watchdog_state'], 0)
                self.assertEqual(health['watchdog_trip_count'], 1)
                self.assertEqual(health['bypass_frames'], 5)
                self.assertGreater(health['peak_working_set_mb'], 0)
                response = client.get('/api/trace/chrome')
                self.assertIn('trace_event.json', response.headers['content-disposition'])
                events = response.json()['traceEvents']
                self.assertTrue(all(e['ts'] > 0 and e['tid'] and e['pid'] for e in events))
                stages = {e['name'] for e in events if e['ph'] == 'X' and e['dur'] >= 0}
                self.assertEqual(stages, {'Decode', 'Preprocess', 'Infer', 'Track', 'OSD', 'Encode'})
                self.assertEqual([e['name'] for e in events if e['ph'] == 'i' and e['name'] != 'Bypass'],
                                 ['OPEN_BYPASS', 'HALF_OPEN', 'CLOSED'])
                blocked = next(e for e in events if e['name'] == 'Infer' and e['args']['frame'] == 4)
                self.assertTrue(any(e['name'] == 'Encode' and e['args']['frame'] > 4 and
                                    e['ts'] < blocked['ts'] + blocked['dur'] for e in events))

    def test_reports_and_readout(self):
        test_av4_web.Av4JavascriptTests.run_app(r'''
const s = {watchdog_state:1,watchdog_trip_count:3,bypass_active:true,bypass_frames:12,
           hotpath_alloc_count:0,peak_working_set_mb:99.75};
assert.match(safetyReport(s),/安全直通旁路/);
assert.match(safetyReport(s),/99.8 MB/);
assert.equal(safetyReadout({watchdog_state:2}).label,'半开探测');
assert.equal(safetyReadout({watchdog_state:0}).label,'正常闭环');
const sr=buildDicomSr(s,[]);
for(const key of Object.keys(s)) assert.equal(sr[key],s[key]);
assert.equal(safetySnapshot({watchdog_state:4}).watchdog_state,null);
assert.equal(safetySnapshot({hotpath_alloc_count:-1}).hotpath_alloc_count,null);
''')
