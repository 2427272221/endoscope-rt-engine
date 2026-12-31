"""AV-17 frame front end: append-only ABI, native counters and cockpit consumers."""
import ctypes
import os
from pathlib import Path
import shutil
import struct
import tempfile
import unittest

import cv2
from fastapi.testclient import TestClient
import numpy as np

from engine import cpp_bridge as bridge
from engine.web_server import CompareEngine, HEALTH_SCHEMA_VERSION, create_app
from experiments.benchmark_av4 import unpack_packet
from experiments.eval_segmentation import fixture_detector
from test_av12_p19 import P19Library
import test_av4_web


class P24BridgeTests(unittest.TestCase):
    def test_p8_to_p24_sizes_and_aligned_full_width_counters(self):
        sizes = (768, 832, 936, 952, 1080, 1136, 1176, 1720, 1768, 1800, 1824, 2032, 2272, 2296, 2328, 2360, 2384)
        for version, size in enumerate(sizes, 8):
            view = getattr(bridge, f"RtTelemetryP{version}")
            self.assertEqual(ctypes.sizeof(view), size, version)
            self.assertEqual(view.glare_ratio.offset, 124 if version < 23 else 2328, version)
        self.assertTrue(issubclass(bridge.RtTelemetryP24, bridge.RtTelemetryP23))
        raw = bytearray(2384)
        struct.pack_into("<dQQi", raw, 2328, 1 / 7, 2**63 + 7, 17, 1250)
        struct.pack_into("<i4xQQ", raw, 2360, 1, 2**63 + 10, 2**63 + 5)
        view = bridge.RtTelemetryP24.from_buffer(raw)
        self.assertEqual(view.av16_dict(), {"glare_ratio": 1 / 7, "artifact_suppressed_frames": 2**63 + 7,
            "fec_recovered_packets": 17, "current_target_bitrate_kbps": 1250})
        self.assertEqual(view.av17_dict(), {"fused_frontend_active": True,
            "gray_plane_reused_frames": 2**63 + 10, "blur_suppressed_frames": 2**63 + 5})
        self.assertIs(view.av17_dict()["fused_frontend_active"], True)

    def test_p23_legacy_poll_does_not_invent_frontend_state_or_accept_explicit_override(self):
        fixture = P19Library()
        poll19 = fixture.lib.rt_engine_poll_latest_view_p19
        tail = fixture.lib.rt_engine_poll_latest_view.argtypes[2:]

        @ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(bridge.RtTelemetryP23), *tail)
        def poll23(handle, telemetry, *args):
            rc = poll19(handle, ctypes.cast(telemetry, ctypes.POINTER(bridge.RtTelemetryP19)), *args)
            telemetry.contents.artifact_suppressed_frames = 11
            return rc

        fixture.lib.rt_engine_poll_latest_view_p23 = poll23
        fixture.bound._bind()
        with fixture.create() as core:
            self.assertIs(type(core.telemetry()), bridge.RtTelemetryP23)
            self.assertEqual(core.poll_latest_view().frame_index, 21)
            self.assertEqual(core.av16_telemetry()["artifact_suppressed_frames"], 11)
            with self.assertRaises(bridge.CppCoreUnsupportedError):
                core.av17_telemetry()
        with self.assertRaises(bridge.CppCoreUnsupportedError):
            fixture.create(fused_frontend=0)
        for factory in (fixture.create, create_app, CompareEngine):
            for value in (-1, 2, 2**32, 1.0, "0", None):
                with self.subTest(factory=factory, value=value), self.assertRaises(ValueError):
                    factory(fused_frontend=value)


@unittest.skipUnless(os.name == "nt" and bridge.DEFAULT_DLL_PATH.is_file(), "Built Windows native DLL required")
class P24NativeTests(unittest.TestCase):
    def test_p23_canary_and_distinct_blur_glare_and_reuse_counts_with_fusion_on_and_off(self):
        class Guarded(ctypes.Structure):
            _fields_ = [("prefix", bridge.RtTelemetryP23), ("guard", ctypes.c_ubyte * 32)]

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model, video, store = directory / "detector.onnx", directory / "artifacts.avi", directory / "cases.jsonl"
            fixture_detector(model)
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"FFV1"), 25, (160, 120))
            self.assertTrue(writer.isOpened())
            try:
                texture = np.random.default_rng(17).integers(40, 200, (120, 160, 3), dtype=np.uint8)
                blur = cv2.blur(texture, (81, 11))
                glare = texture.copy()
                glare[:, :80] = 255
                for image in (texture, blur, glare, blur):
                    writer.write(image)
            finally:
                writer.release()
            for enabled in (True, False):
                options = {} if enabled else {"fused_frontend": 0}
                with self.subTest(enabled=enabled), bridge.CppCoreEngine.create(model, 160, 120, ep="cpu", threads=1,
                        gpu_preprocess="cpu", async_media=False, audio_source="off", stream_codec="mjpeg",
                        phi_mask="off", case_store=store, **options) as core, TestClient(create_app(case_store=store)) as client:
                    self.assertIsInstance(core.telemetry(), bridge.RtTelemetryP24)
                    core.start(video)
                    with self.assertRaises(bridge.CppCoreStateError):
                        core.configure_p24(not enabled)
                    gateway = CompareEngine(case_store=store)
                    gateway._ctx.native_engine = core
                    gateway._ctx.active_engine, gateway._ctx.state = "cpp", "paused"
                    client.app.state.active_engine = gateway
                    self.assertEqual(core.step(), bridge.RT_RC_OK)
                    old, frame = Guarded(), bridge.RtFrameView()
                    old.guard[:] = [0xA5] * 32
                    rc = core._lib.rt_engine_poll_latest_view_p23(core._handle, ctypes.byref(old.prefix),
                        None, 0, None, None, 0, None, ctypes.byref(frame))
                    self.assertEqual(rc, bridge.RT_RC_NEW_FRAME)
                    self.assertEqual(old.prefix.frame_index, 0)
                    self.assertEqual(old.prefix.artifact_suppressed_frames, 0)
                    self.assertEqual(bytes(old.guard), b"\xa5" * 32)
                    for index, total in ((1, 1), (2, 2), (3, 2)):
                        if index == 3:
                            # Blur alone is not a suppression if no detection passed the threshold.
                            core.update_runtime_config(conf_threshold=1.0)
                        self.assertEqual(core.step(), bridge.RT_RC_OK)
                        self.assertEqual(core.poll_latest_view().frame_index, index)
                        expected = {"fused_frontend_active": enabled, "gray_plane_reused_frames": index + 1 if enabled else 0,
                                    "blur_suppressed_frames": 1}
                        self.assertEqual(core.av17_telemetry(), expected)
                        self.assertEqual(core.av16_telemetry()["artifact_suppressed_frames"], total)
                        packet = unpack_packet(core.poll_latest_packet())[0]
                        native, gateway_health = core.health(), client.get("/api/health").json()
                        for health in (native, gateway_health):
                            self.assertEqual(health["schema_version"], HEALTH_SCHEMA_VERSION)
                        for snapshot in (packet, native, gateway_health):
                            self.assertIs(snapshot["fused_frontend_active"], enabled)
                            self.assertEqual({key: snapshot[key] for key in expected}, expected)
                            self.assertEqual(snapshot["artifact_suppressed_frames"], total)


@unittest.skipUnless(shutil.which("node"), "Node required for cockpit consumers")
class Av17BrowserTests(unittest.TestCase):
    run_app = staticmethod(test_av4_web.Av4JavascriptTests.run_app)

    def test_live_frame_and_both_downloads_keep_blur_distinct_from_total_and_gray_from_feature_reuse(self):
        self.run_app(r'''
rightView={updatePacket(){},reset(){}};clearTelemetry();bindEvents();echartsSourceReady=Promise.resolve('');
const data={fused_frontend_active:true,gray_plane_reused_frames:2**35+9,blur_suppressed_frames:3};
handlePacket(envelope({protocol:'RTFR',legacy:true,patch:{...data,artifact_suppressed_frames:7,
 track_feature_reused_frames:5,telemetry:{e2e_latency_ms:12}}}));
assert.equal(dom.fusedFrontendActive.textContent,'ON');assert.equal(dom.grayPlaneReusedFrames.textContent,String(2**35+9));
assert.equal(dom.blurSuppressedFrames.textContent,'3');assert.equal(dom.artifactSuppressedFrames.textContent,'7');
await dom.dicomSrBtn.click();await dom.exportBtn.click();
const sr=JSON.parse(await blobs[0].text()),html=await blobs[1].text();
for(const [field,value] of Object.entries(data))assert.equal(sr[field],value,field);
const items=sr.ContentSequence[1].ContentSequence.find(g=>g.ConceptName==='Native frame front end').ContentSequence;
assert.deepEqual(Object.fromEntries(items.map(i=>[i.ConceptName,[i.NumericValue,i.Unit]])),{
 'Fused front end active':[1,'1'],'Gray plane reused frames':[2**35+9,'1'],'Blur-suppressed frames':[3,'1']});
for(const text of ['Fused front end: ON',`Gray plane reused frames: ${2**35+9}`,'Blur-suppressed frames: 3',
 'Artifact-suppressed frames: 7',"connect-src 'none'"])assert.ok(html.includes(text),text);
''')

    def test_health_fallback_yields_to_off_and_zero_then_reset_restores_missing_values(self):
        self.run_app(r'''
rightView={update(){},reset(){}};socketConnected=true;appState='running';clearTelemetry();
const frame=(frame_index,data={})=>handleFrame({right:{frame_index,e2e_latency_ms:10,artifact_suppressed_frames:8,...data}});
const health={native:true,available:true,fused_frontend_active:1,gray_plane_reused_frames:7,blur_suppressed_frames:3};
const response={ok:true,json:async()=>health};globalThis.fetch=async()=>response;
frame(0);await refreshAv8Health();frame(1);
assert.equal(dom.fusedFrontendActive.textContent,'ON');assert.equal(dom.grayPlaneReusedFrames.textContent,'7');
let reply;globalThis.fetch=()=>new Promise(resolve=>reply=resolve);
const pending=refreshAv8Health();
const zero={fused_frontend_active:false,gray_plane_reused_frames:0,blur_suppressed_frames:0};
frame(2,zero);reply(response);await pending;
assert.equal(dom.fusedFrontendActive.textContent,'OFF');assert.equal(dom.grayPlaneReusedFrames.textContent,'0');
assert.equal(dom.blurSuppressedFrames.textContent,'0');assert.match(buildAv16Report(latest.right),/Fused front end: OFF/);
const sr=buildDicomSr(latest.right,[]);for(const [field,value] of Object.entries(zero))assert.equal(sr[field],value,field);
clearTelemetry();frame(0);assert.equal(dom.fusedFrontendActive.textContent,'--');
for(const data of [{artifact_suppressed_frames:8,track_feature_reused_frames:20},
 {fused_frontend_active:'false',gray_plane_reused_frames:2**53,blur_suppressed_frames:-1},
 {fused_frontend_active:2,gray_plane_reused_frames:'<img>',blur_suppressed_frames:2.5}]){
 updateInspectorMetrics(data);
 for(const key of ['fusedFrontendActive','grayPlaneReusedFrames','blurSuppressedFrames'])assert.equal(dom[key].textContent,'--');
 const sr=buildDicomSr(data,[]);for(const key of Object.keys(zero))assert.equal(sr[key],null,key);
 const html=buildAv16Report(data);assert.match(html,/Fused front end: -- .*Gray plane reused frames: --/);
 assert.match(html,/Blur-suppressed frames: --/);assert.doesNotMatch(html,/<img|NaN|Infinity/);
}
''')


if __name__ == "__main__":
    unittest.main()
