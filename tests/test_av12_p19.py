"""AV12 ABI negotiation, null health and executable cockpit export consumers."""
import ctypes
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import cv2
import numpy as np
from fastapi.testclient import TestClient

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, HEALTH_SCHEMA_VERSION, create_app
from experiments.eval_segmentation import fixture_detector
from test_av10_p17 import P17Library
import test_av4_web


VALUES = {
    "srtcp_protected_packets": 2**40 + 11, "srtcp_auth_failures": 3,
    "gpu_preprocess_active": True, "gpu_adapter_name": 'Research GPU <local> "adapter"',
    "eqi_score": 73.25, "eqi_stability_score": 91.5, "eqi_coverage_score": 62.0,
    "eqi_duration_score": 30.5, "eqi_modality_score": 88.0,
    "eqi_measurement_score": 100.0, "eqi_effective_seconds": 12.75,
}


class P19Library(P17Library):
    def __init__(self):
        super().__init__()
        self.gpu_modes = []
        previous_poll = self.lib.rt_engine_poll_latest_view_p17
        tail = self.lib.rt_engine_poll_latest_view.argtypes[2:]

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(bridge.RtTelemetryP18), *tail)
        def poll18(handle, telemetry, *args):
            result = previous_poll(handle, ctypes.cast(telemetry, ctypes.POINTER(bridge.RtTelemetryP17)), *args)
            telemetry.contents.srtp_active = 1
            telemetry.contents.hls_variant_count = 2
            telemetry.contents.srtp_protected_packets = 2**40 + 5
            return result

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(bridge.RtTelemetryP19), *tail)
        def poll19(handle, telemetry, *args):
            result = poll18(handle, ctypes.cast(telemetry, ctypes.POINTER(bridge.RtTelemetryP18)), *args)
            for name, value in VALUES.items():
                setattr(telemetry.contents, name, value.encode() if isinstance(value, str) else value)
            return result

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.c_char_p)
        def configure(handle, mode):
            if self.running:
                return bridge.RT_RC_ERR_STATE
            self.gpu_modes.append(mode)
            return bridge.RT_RC_OK

        @ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p)
        def health(handle):
            self.health_buffer.value = json.dumps({"schema_version": 19, "state": self.state,
                "healthy": True, "srtp_active": True, **VALUES}).encode()
            return ctypes.addressof(self.health_buffer)

        self.lib.rt_engine_poll_latest_view_p18 = poll18
        self.lib.rt_engine_poll_latest_view_p19 = poll19
        self.lib.rt_engine_configure_gpu_preprocess = configure
        self.lib.rt_engine_get_health_json = health
        self.bound._bind()


class P19BridgeTests(unittest.TestCase):
    def test_layout_prefix_and_full_width_ctypes_poll(self):
        self.assertTrue(issubclass(bridge.RtTelemetryP19, bridge.RtTelemetryP18))
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP18), 1824)
        self.assertEqual(ctypes.sizeof(bridge.RtTelemetryP19), 2032)
        expected = {"srtcp_protected_packets": 1824, "srtcp_auth_failures": 1832,
            "gpu_preprocess_active": 1840, "gpu_adapter_name": 1844, "eqi_score": 1976,
            "eqi_stability_score": 1984, "eqi_coverage_score": 1992, "eqi_duration_score": 2000,
            "eqi_modality_score": 2008, "eqi_measurement_score": 2016, "eqi_effective_seconds": 2024}
        for name, offset in expected.items():
            self.assertEqual(getattr(bridge.RtTelemetryP19, name).offset, offset, name)
        fixture = P19Library()
        with fixture.create() as core:
            self.assertEqual(fixture.gpu_modes, [b"auto"])
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP19)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            self.assertEqual(core.av12_telemetry(), VALUES)
            prefix = bridge.RtTelemetryP18.from_buffer_copy(bytes(core.telemetry())[:1824])
            self.assertEqual(prefix.av11_dict(), core.av11_telemetry())
            for mode in ("cpu", "d3d11", "auto"):
                core.configure_gpu_preprocess(mode)
                self.assertEqual(fixture.gpu_modes[-1], mode.encode())
            fixture.running = True
            with self.assertRaises(bridge.CppCoreStateError):
                core.configure_gpu_preprocess("cpu")

    def test_legacy_p18_negotiation_and_explicit_configuration_never_silently_falls_back(self):
        fixture = P19Library()
        del fixture.lib.rt_engine_poll_latest_view_p19
        del fixture.lib.rt_engine_configure_gpu_preprocess
        with fixture.create() as core:
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP18)
            self.assertFalse(core.supports_gpu_preprocess)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            self.assertEqual(core.av11_telemetry()["srtp_protected_packets"], 2**40 + 5)
            self.assertEqual(core.configure_gpu_preprocess("auto"), bridge.RT_RC_OK)
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                core.av12_telemetry()
            for mode in ("cpu", "d3d11"):
                with self.assertRaises(bridge.CppCoreUnsupportedError):
                    core.configure_gpu_preprocess(mode)
        for mode in ("cpu", "d3d11"):
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                fixture.create(gpu_preprocess=mode)
        for mode in (None, True, 0, "", "GPU", "cpu\0", [], {}):
            for factory in (fixture.create, CompareEngine, create_app):
                with self.subTest(mode=mode, factory=factory), self.assertRaises(ValueError):
                    factory(gpu_preprocess=mode)
        with self.assertRaises(bridge.CppCoreError):
            core.configure_gpu_preprocess("auto")

    def test_gateway_native_health_preserves_values_and_python_or_legacy_remains_null(self):
        engine = CompareEngine(gpu_preprocess="cpu")
        fixture = P19Library()
        with fixture.create(gpu_preprocess="cpu") as core:
            engine._ctx.native_engine = core
            engine._ctx.active_engine = "cpp"
            app = create_app(engine_factory=lambda: engine)
            app.state.active_engine = engine
            with TestClient(app) as client:
                health = client.get("/api/health").json()
            self.assertTrue(health["native"])
            self.assertEqual(core.health()["schema_version"], 19)
            self.assertEqual(health["schema_version"], HEALTH_SCHEMA_VERSION)
            self.assertEqual({key: health[key] for key in bridge.AV13_FIELDS}, dict.fromkeys(bridge.AV13_FIELDS))
            self.assertEqual({key: health[key] for key in VALUES}, VALUES)
        for backend in (None, "python"):
            unavailable = CompareEngine()
            unavailable._ctx.active_engine = backend
            health = unavailable.health()
            self.assertFalse(health["available"])
            self.assertEqual({key: health[key] for key in VALUES}, dict.fromkeys(VALUES))
        with P17Library().create() as core:
            legacy = CompareEngine()
            legacy._ctx.native_engine = core
            self.assertTrue(legacy.health()["native"])
            self.assertEqual({key: legacy.health()[key] for key in VALUES}, dict.fromkeys(VALUES))


@unittest.skipUnless(bridge.DEFAULT_DLL_PATH.is_file() and os.name == "nt", "Built Windows native DLL required")
class P19NativeTests(unittest.TestCase):
    def test_actual_native_p18_and_p19_poll_canaries_and_stopped_gpu_configuration(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model, video = directory / "fixture.onnx", directory / "fixture.avi"
            fixture_detector(model)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5, (96, 80))
            self.assertTrue(writer.isOpened())
            try:
                for index in range(3):
                    writer.write(np.full((80, 96, 3), 30 + index * 30, np.uint8))
            finally:
                writer.release()
            with bridge.CppCoreEngine(model, 96, 80, ep="cpu", threads=1, gpu_preprocess="auto",
                                      audio_source="off", stream_codec="mjpeg", async_media=False) as core:
                core.start(video)
                with self.assertRaises(bridge.CppCoreStateError):
                    core.configure_gpu_preprocess("cpu")
                for suffix, telemetry_type in (("_p18", bridge.RtTelemetryP18), ("_p19", bridge.RtTelemetryP19)):
                    class Guarded(ctypes.Structure):
                        _fields_ = [("before", ctypes.c_uint64 * 4), ("telemetry", telemetry_type),
                                    ("after", ctypes.c_uint64 * 4)]
                    guarded = Guarded()
                    marker = 0xA5A5A5A5A5A5A5A5
                    guarded.before[:] = guarded.after[:] = [marker] * 4
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    view = bridge.RtFrameView()
                    rc = getattr(core._lib, "rt_engine_poll_latest_view" + suffix)(core._handle,
                        ctypes.byref(guarded.telemetry), None, 0, None, None, 0, None, ctypes.byref(view))
                    self.assertEqual(rc, bridge.RT_RC_NEW_FRAME)
                    self.assertEqual(list(guarded.before), [marker] * 4)
                    self.assertEqual(list(guarded.after), [marker] * 4)
                    if suffix == "_p19":
                        actual = guarded.telemetry.av12_dict()
                        self.assertFalse(actual["gpu_preprocess_active"])
                        self.assertEqual(actual["gpu_adapter_name"], "cpu")
                        for name in ("eqi_score", "eqi_stability_score", "eqi_coverage_score", "eqi_duration_score",
                                     "eqi_modality_score", "eqi_measurement_score"):
                            self.assertGreaterEqual(actual[name], 0)
                            self.assertLessEqual(actual[name], 100)
                        self.assertGreaterEqual(actual["eqi_effective_seconds"], 0)
                packet = bytes(core.poll_latest_packet())
                header = json.loads(packet[8:8 + int.from_bytes(packet[4:8], "little")])
                for key, value in actual.items():
                    if key.startswith("eqi_"):
                        self.assertAlmostEqual(header[key], value, places=6)
                    else:
                        self.assertEqual(header[key], value)
                core.stop()
                health = core.health()
                self.assertEqual(health["schema_version"], HEALTH_SCHEMA_VERSION)
                for key, value in actual.items():
                    if key.startswith("eqi_"):
                        self.assertAlmostEqual(health[key], value, places=6)
                    else:
                        self.assertEqual(health[key], value)
                core.configure_gpu_preprocess("auto")


@unittest.skipUnless(shutil.which("node"), "Node required for executable browser consumers")
class P19CockpitTests(unittest.TestCase):
    run_app = staticmethod(test_av4_web.Av4JavascriptTests.run_app)

    def test_ui_history_sr_and_offline_time_curve_preserve_actual_flat_values(self):
        self.run_app(r'''
echartsSourceReady=Promise.resolve('');rightView={update(){},reset(){}};clearTelemetry();bindEvents();
const values={srtcp_protected_packets:1099511627787,srtcp_auth_failures:3,gpu_preprocess_active:true,
 gpu_adapter_name:'GPU <local> "adapter"',eqi_score:73.25,eqi_stability_score:91.5,eqi_coverage_score:62,
 eqi_duration_score:30.5,eqi_modality_score:88,eqi_measurement_score:100,eqi_effective_seconds:12.75};
handleFrame({right:{...values,srtp_active:true,frame_index:0,e2e_latency_ms:12,pts_us:5000000}});
assert.equal(dom.eqiScore.textContent,'73.3');assert.equal(dom.eqiStabilityScore.textContent,'91.5');
assert.equal(dom.eqiCoverageScore.textContent,'62.0');assert.equal(dom.eqiDurationScore.textContent,'30.5');
assert.equal(dom.eqiModalityScore.textContent,'88.0');assert.equal(dom.eqiMeasurementScore.textContent,'100.0');
assert.equal(dom.eqiEffectiveSeconds.textContent,'12.8 s');assert.equal(dom.gpuPreprocess.textContent,'D3D11');
assert.equal(dom.gpuAdapterName.textContent,values.gpu_adapter_name);assert.equal(dom.srtcpStatus.textContent,'ON');
assert.equal(dom.srtcpProtectedPackets.textContent,'1099511627787');assert.equal(dom.srtcpAuthFailures.textContent,'3');
assert.deepEqual(sessionTelemetry[0].av12,values);
handleFrame({right:{...values,gpu_preprocess_active:false,eqi_score:81.5,frame_index:1,e2e_latency_ms:13,pts_us:6500000}});
assert.equal(dom.gpuPreprocess.textContent,'CPU');assert.equal(dom.eqiScore.textContent,'81.5');
await dom.dicomSrBtn.click();await dom.exportBtn.click();
const sr=JSON.parse(await blobs[0].text()),html=await blobs[1].text();
for(const [key,value] of Object.entries({...values,gpu_preprocess_active:false,eqi_score:81.5}))assert.equal(sr[key],value,key);
assert.equal(sr.EQI.score,81.5);assert.equal(sr.EQI.stability_score,91.5);assert.equal(sr.EQI.effective_seconds,12.75);
assert.equal(sr.EQI.validated_clinical_index,false);assert.equal(sr.EQI.heuristic,true);
assert.ok(html.includes('eqi_score: 81.5'));assert.ok(html.includes('srtcp_protected_packets: 1099511627787'));
assert.ok(html.includes('srtcp_auth_failures: 3'));assert.ok(html.includes('GPU &lt;local&gt; &quot;adapter&quot;'));
assert.ok(html.includes('5.000 s'));assert.ok(html.includes('6.500 s'));
assert.ok(html.includes('36.00,57.31 664.00,46.42'),'SVG plots actual media PTS and scores');
assert.ok(html.includes('<td>5</td><td>73.25</td>'));assert.ok(html.includes('<td>6.5</td><td>81.5</td>'));
assert.ok(html.includes("connect-src 'none'"));assert.ok(html.includes('unvalidated'));
handleFrame({right:{frame_index:2,e2e_latency_ms:14,pts_us:7000000}});
assert.equal(dom.eqiScore.textContent,'--');assert.equal(dom.gpuPreprocess.textContent,'--');
assert.equal(dom.srtcpStatus.textContent,'--');assert.equal(dom.srtcpAuthFailures.textContent,'--');
assert.deepEqual(sessionTelemetry[0].av12,values);
''')

    def test_invalid_legacy_values_remain_null_and_missing_samples_break_the_curve(self):
        self.run_app(r'''
for(const bad of [null,{}, {srtcp_protected_packets:-1,srtcp_auth_failures:1.5,gpu_preprocess_active:'yes',
 gpu_adapter_name:42,eqi_score:NaN,eqi_stability_score:101,eqi_coverage_score:-1,
 eqi_duration_score:Infinity,eqi_modality_score:'5',eqi_measurement_score:null,eqi_effective_seconds:-1}])
 assert.ok(Object.values(av12Snapshot(bad)).every(value=>value===null));
const empty=buildDicomSr({},[]);assert.equal(empty.eqi_score,null);assert.equal(empty.srtcp_auth_failures,null);
const unavailable=buildAv12Report({},[{pts:0,av12:{}}]);assert.ok(unavailable.includes('time curve unavailable'));
const html=buildAv12Report({},[{pts:1000000,av12:{eqi_score:10}},{pts:2000000,av12:{}},
 {pts:3000000,av12:{eqi_score:90}},{pts:null,av12:{eqi_score:100}}]);
const points=[...html.matchAll(/<circle cx="([^"]+)" cy="([^"]+)"/g)].map(match=>match.slice(1));
assert.deepEqual(points,[['36.00','140.80'],['664.00','35.20']]);
assert.ok(!html.includes('<polyline'),'Missing observations must not be connected');
assert.ok(!html.includes('<td>100</td>'),'No timestamp is invented for an otherwise valid score');
''')


if __name__ == "__main__":
    unittest.main()
