"""AV10/P17 formal production-media experiment using the established AV9/AV1 CDP workflow.

Default: actual 102.mp4, all 242 frames. Only a completely successful default run
writes one exclusive timestamp JSON. --frames 4..241 is a development smoke and
never publishes a formal archive. It still exercises a separate full-source UI /
HTTP acceptance pass so that HLS segment boundaries and DVR playback are real.
No build, download, CDN, external browser service, or hardware-decoder assertion.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from engine.cpp_bridge import CppCoreEngine, RT_RC_OK
from experiments.benchmark_av1 import CDP, CLI, child, chrome_executable, free_port, wait_http
from experiments.benchmark_av7 import extract_sei
from experiments.benchmark_av8 import percentile
from experiments.benchmark_av9 import packet_parts, packet_server

VIDEO = ROOT / "data/test_videos/102.mp4"
MODEL = ROOT / "models/polyp_best_int8_qdq.onnx"
FFMPEG = ROOT / "third_party/ffmpeg/bin/ffmpeg.exe"
AV9_COLD_BASELINE_MS = 814.900


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def timing(values):
    return {"mean_ms": statistics.mean(values), "p95_ms": percentile(values),
            "max_ms": max(values), "samples_ms": values}


def image_metrics(before, after):
    """Objective image differences, not lesion visibility or clinical quality."""
    difference = cv2.absdiff(before, after)
    mse = float(np.mean(np.square(difference.astype(np.float32))))
    def chroma(image):
        # Red-minus-green variability is an explicitly named, uncalibrated proxy.
        return float(np.std(image[:, :, 2].astype(np.float32) - image[:, :, 1]))
    return {"mean_absolute_channel_error": float(np.mean(difference)),
            "changed_pixel_pct": float(np.mean(np.any(difference != 0, axis=2)) * 100),
            "psnr_db": None if mse == 0 else 10 * math.log10(255 * 255 / mse),
            "red_minus_green_stddev_off": chroma(before),
            "red_minus_green_stddev_on": chroma(after),
            "luma_stddev_off": float(np.std(cv2.cvtColor(before, cv2.COLOR_BGR2GRAY))),
            "luma_stddev_on": float(np.std(cv2.cvtColor(after, cv2.COLOR_BGR2GRAY)))}


def native_pass(frames, directory):
    capture = cv2.VideoCapture(str(VIDEO))
    try:
        if not capture.isOpened():
            raise RuntimeError("Cannot open actual 102.mp4")
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    packets, baseline, quality, modes, identifiers = [], {}, [], {}, {}
    packet_digest = hashlib.sha256()
    selected = {0, 1, frames // 2, frames - 1}
    for mode in ("off", "on"):
        durations, active, current_ids = [], [], []
        with CppCoreEngine(MODEL, width, height, ep="cpu", threads=2,
                           stream_codec="h264", audio_source="off", clock_domain="file",
                           render_annotations=True, burn_osd=False, pip_zoom=False,
                           enhance_vascular=mode, clip_dir=directory / ("native-" + mode),
                           latency_target_ms=1000000.) as core:
            core.start(VIDEO)
            for index in range(frames):
                started = time.perf_counter()
                if core.step() != RT_RC_OK:
                    raise AssertionError("Actual source ended before requested frame count")
                durations.append((time.perf_counter() - started) * 1000)
                view, packet_view = core.poll_latest_view(), core.poll_latest_packet()
                if view is None or packet_view is None:
                    raise AssertionError("Production step omitted frame or RTAV")
                packet = bytes(packet_view)
                header, _ = packet_parts(packet)
                current_ids.append((header["frame_index"], header["pts_us"]))
                health = core.health()
                active.append(int(health["vascular_enhance_active"]))
                if mode == "off":
                    packets.append(packet)
                    packet_digest.update(len(packet).to_bytes(4, "little"))
                    packet_digest.update(packet)
                if index in selected:
                    pixels = np.frombuffer(view.readonly_bytes(), np.uint8).reshape(height, width, 3)
                    if mode == "off":
                        baseline[index] = pixels.copy()
                    else:
                        quality.append({"frame_index": header["frame_index"],
                                        **image_metrics(baseline.pop(index), pixels)})
            if health["encode_dropped_frames"]:
                raise AssertionError("Production native media dropped encoded frames")
            modes[mode] = {"frames": frames, "step": timing(durations),
                           "cold_start_first_frame_ms": health["cold_start_first_frame_ms"],
                           "enhancement_active_frames": sum(bool(value) for value in active)}
            identifiers[mode] = current_ids
            core.stop()
    expected = identifiers["off"]
    if (identifiers["on"] != expected or
            [item[0] for item in expected] != list(range(expected[0][0], expected[0][0] + frames)) or
            [item[1] for item in expected] != sorted({item[1] for item in expected})):
        raise AssertionError("Paired production passes do not have identical sequential frame IDs / PTS")
    if modes["off"]["enhancement_active_frames"] or modes["on"]["enhancement_active_frames"] != frames:
        raise AssertionError("Actual enhancement activation disagrees with requested on/off modes")
    enhancement = {"modes": modes, "paired_pixel_samples": quality,
                   "on_minus_off_step_mean_ms": modes["on"]["step"]["mean_ms"] - modes["off"]["step"]["mean_ms"],
                   "off_over_on_step_mean_ratio": modes["off"]["step"]["mean_ms"] / modes["on"]["step"]["mean_ms"],
                   "quality_boundary": "Four or fewer paired actual rendered BGR previews; legacy annotation is enabled identically in both passes because the raw consumer view intentionally remains unenhanced. Burn OSD and PiP are disabled. Pixel difference, PSNR, luma and red-minus-green variability include those shared annotation pixels and are uncalibrated image statistics, not clinical benefit or lesion-detection accuracy.",
                   "timing_boundary": "Two sequential CPU2 production-DLL stepped passes; step includes inference and media, includes first frame, excludes model construction and pixel comparisons. Difference is whole-pipeline observational overhead, not isolated filter runtime or causal speedup."}
    return packets, {"frames": frames, "width": width, "height": height,
                     "cold_start_first_frame_ms": modes["off"]["cold_start_first_frame_ms"],
                     "cold_start_boundary": "Native P17 production health field from the off pass; native pipeline first-frame time, not browser decoder output latency.",
                     "first_frame_index": expected[0][0], "last_frame_index": expected[-1][0],
                     "first_pts_us": expected[0][1], "last_pts_us": expected[-1][1],
                     "avc_codec_string": packet_parts(packets[0])[0]["avc_codec_string"],
                     "rtav_sha256_length_prefixed": packet_digest.hexdigest()}, enhancement


# All binary HTTP transfer finishes BEFORE constructing the decoder. Only one
# asynchronous CDP start and condition polling cross CDP during decode. Source-PTS
# pacing and at most four pending frames prevent a transfer/submit-all/drain-all
# experiment from masquerading as streaming latency. No intermediate flush.
BROWSER_DECODE = r"""
(async () => {
  const count=__COUNT__, origin=__PACKET_ORIGIN__, packets=[];
  for(let index=0;index<count;++index){
    const response=await fetch(`${origin}/packet/${index}`,{cache:'no-store'});
    if(!response.ok)throw Error('Production packet HTTP preload failed');
    const packet=window.av2.parseStreamEnvelope(await response.arrayBuffer());
    if(packet.protocol!=='RTAV')throw Error('Unexpected non-RTAV packet');
    packets.push(packet);
  }
  const pending=new Map(),samples=[],fallbacks=[];
  let failure=null,pixelObserved=false,peakPending=0;
  const canvas=new OffscreenCanvas(1,1),context=canvas.getContext('2d',{willReadFrequently:true});
  const decoder=new window.av2.Av2StreamDecoder({
    onFrame(frame,metadata){
      const received=performance.now(),record=pending.get(frame.timestamp);
      if(!record){failure='Unmatched decoded timestamp';return;}
      const same=metadata.frame_index===record.header.frame_index && metadata.pts_us===frame.timestamp &&
        ['tracks','flow_vectors'].every(key=>JSON.stringify(metadata[key])===JSON.stringify(record.header[key]));
      samples.push({frame_index:metadata.frame_index,pts_us:frame.timestamp,
        submission_to_output_ms:received-record.at,exact_frame_sei_match:same});
      pending.delete(frame.timestamp);
      if(!pixelObserved){
        canvas.width=frame.displayWidth;canvas.height=frame.displayHeight;context.drawImage(frame,0,0);
        pixelObserved=context.getImageData(0,0,canvas.width,canvas.height).data.some((v,i)=>i%4!==3&&v!==0);
      }
    },onFallback(reason){fallbacks.push(reason)},onKeyframe(){failure='Unexpected recovery request'}
  });
  const start=performance.now(),firstPts=packets[0].header.pts_us;
  const yieldTask=()=>new Promise(resolve=>setTimeout(resolve,1));
  function assertHealthy(){if(failure||fallbacks.length)throw Error(failure||fallbacks.join(';'))}
  try{
    for(const packet of packets){
      while(performance.now()<start+(packet.header.pts_us-firstPts)/1000){assertHealthy();await yieldTask()}
      const deadline=performance.now()+10000;
      while(pending.size>=4){assertHealthy();if(performance.now()>deadline)throw Error('Decoder output stall');await yieldTask()}
      pending.set(packet.header.pts_us,{header:packet.header,at:performance.now()});
      decoder.accept({header:packet.header,payload:packet.video,packetBytes:packet.packetBytes});
      peakPending=Math.max(peakPending,pending.size);assertHealthy();
    }
    const flushStart=performance.now();
    if(decoder.decoder?.state==='configured')await decoder.decoder.flush();
    assertHealthy();
    return {samples,stats:decoder.snapshot(),pending:pending.size,peak_pending:peakPending,
      pixel_observed:pixelObserved,fallback_reasons:fallbacks,
      terminal_flush_ms:performance.now()-flushStart,preloaded_packets:packets.length,
      delivery:'All local HTTP preload before decoder construction; source-PTS paced accept, pending <=4; terminal flush only'};
  }finally{decoder.close()}
})()
"""


def http_request(origin, path, headers=None, method="GET", body=None):
    started = time.perf_counter()
    request = Request(origin + path, data=body, headers=headers or {}, method=method)
    try:
        response = urlopen(request, timeout=10)
    except HTTPError as error:
        response = error
    with response:
        data = response.read()
        return response.status, {key.lower(): value for key, value in response.headers.items()}, data, (time.perf_counter() - started) * 1000


def range_acceptance(origin, clip, directory):
    path = clip["url"]
    if urlsplit(path).scheme or not path.startswith("/api/clips/"):
        raise AssertionError("Clip API returned a non-local download URL")
    status, headers, body, elapsed = http_request(origin, path)
    if status != 200 or not body or len(body) != clip["size_bytes"] or headers.get("accept-ranges") != "bytes":
        raise AssertionError("Full clip download / size / Accept-Ranges mismatch")
    local = directory / "browser-clips" / clip["filename"]
    if local.read_bytes() != body:
        raise AssertionError("Downloaded clip differs from the exact native DVR file")
    raw = subprocess.run([str(FFMPEG), "-nostdin", "-v", "error", "-i", str(local),
                          "-map", "0:v:0", "-c:v", "copy", "-bsf:v", "h264_mp4toannexb",
                          "-f", "h264", "pipe:1"], cwd=ROOT, capture_output=True, timeout=20, check=True).stdout
    sei = extract_sei(raw)
    if not sei:
        raise AssertionError("Actual native DVR clip omitted project SEI metadata")
    observed_tracks = sorted({track["id"] for frame in sei for track in frame.get("tracks", [])
                              if track.get("observed") and track.get("id", 0) > 0})
    metadata = clip["metadata"]
    lesion_frames = sum(any(track.get("observed") for track in frame.get("tracks", [])) for frame in sei)
    if (metadata.get("available") is not True or metadata.get("sei_frames") != len(sei) or
            metadata.get("lesion_frames") != lesion_frames or metadata.get("track_ids") != observed_tracks):
        raise AssertionError("HTTP clip metadata disagrees with independent FFmpeg / SEI extraction")
    for api_key, telemetry_key in (("max_diameter_mm", "physical_diameter_mm"), ("max_area_mm2", "physical_area_mm2")):
        maximum = max((frame.get("telemetry", {}).get(telemetry_key, 0) or 0 for frame in sei), default=0)
        expected = maximum if maximum > 0 else None
        value = metadata.get(api_key)
        if (expected is None and value is not None or expected is not None and
                (not isinstance(value, (int, float)) or not math.isclose(value, expected, abs_tol=1e-5))):
            raise AssertionError("HTTP clip physical metadata differs from actual archived SEI")
    if len(body) <= 2048:
        raise AssertionError("Actual clip too small for distinct Range checks")
    middle = len(body) // 2
    cases = [("first_0_1023", "bytes=0-1023", 0, 1023),
             ("middle", f"bytes={middle}-{middle + 511}", middle, middle + 511),
             ("suffix", "bytes=-1024", len(body) - 1024, len(body) - 1),
             ("end_open", f"bytes={len(body) - 257}-", len(body) - 257, len(body) - 1)]
    observed = []
    for label, value, first, last in cases:
        code, fields, part, duration = http_request(origin, path, {"Range": value})
        expected_range = f"bytes {first}-{last}/{len(body)}"
        if (code != 206 or fields.get("content-range") != expected_range or
                fields.get("content-length") != str(last - first + 1) or part != body[first:last + 1]):
            raise AssertionError("Clip Range bytes / status / Content-Range mismatch: " + label)
        observed.append({"case": label, "request_range": value, "status": code,
                         "content_range": fields["content-range"], "bytes": len(part),
                         "exact_bytes": True, "elapsed_ms": duration})
    code, fields, part, duration = http_request(origin, path, {"Range": f"bytes={len(body)}-"})
    if code != 416 or fields.get("content-range") != f"bytes */{len(body)}":
        raise AssertionError("Unsatisfiable clip Range did not return 416 and exact total")
    observed.append({"case": "unsatisfiable", "status": code, "elapsed_ms": duration,
                     "content_range": fields["content-range"]})
    # The sentinel is inside this invocation's temporary directory, not a user file.
    sentinel = directory / "range-outside-secret.txt"
    sentinel.write_bytes(b"AV10 local traversal sentinel; not personal data")
    traversals = []
    for suffix in ("../" + sentinel.name, "%2e%2e%2f" + sentinel.name,
                   "%2e%2e%5c" + sentinel.name, "%252e%252e%252f" + sentinel.name):
        code, _, value, duration = http_request(origin, "/api/clips/" + suffix)
        if code not in (400, 403, 404) or sentinel.read_bytes() in value:
            raise AssertionError("Clip endpoint did not reject traversal safely")
        traversals.append({"path_suffix": suffix, "status": code, "elapsed_ms": duration})
    return {"filename": clip["filename"], "full_bytes": len(body), "full_elapsed_ms": elapsed,
            "full_sha256": hashlib.sha256(body).hexdigest(), "exact_native_file": True,
            "ranges": observed, "traversals": traversals, "metadata": metadata,
            "independent_metadata_sei_frames": len(sei), "independent_metadata_exact": True}


def parse_playlist(data):
    text = data.decode("utf-8")
    if not text.startswith("#EXTM3U") or '#EXT-X-MAP:URI="init.mp4"' not in text:
        raise AssertionError("Native HLS playlist omitted CMAF initialization map")
    sequence = re.search(r"^#EXT-X-MEDIA-SEQUENCE:(\d+)\s*$", text, re.M)
    names = [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]
    if not sequence or not names or any(not re.fullmatch(r"seg_\d+\.m4s", name) for name in names):
        raise AssertionError("Unexpected native HLS sequence / resource name")
    sequences = [int(name[4:-4]) for name in names]
    if sequences != list(range(int(sequence[1]), int(sequence[1]) + len(names))):
        raise AssertionError("Native HLS playlist media sequence has a gap")
    return names, "#EXT-X-ENDLIST" in text


def framehashes(data, expected_step_us=40000):
    """Normalize timestamps and validate this experiment's actual source cadence.

    FFmpeg's rawvideo encoder packet duration is diagnostic, not an independent
    source timestamp: an HLS demuxer can estimate a different nominal frame rate.
    The established 25fps102.mp4 source advances by40,000us; missing / duplicate
    media PTS must fail even if a guessed output duration happens to hide the gap.
    """
    text = data.decode("ascii")
    base = re.search(r"^#tb\s+0:\s*(\d+)/(\d+)\s*$", text, re.M)
    if not base or int(base[1]) == 0 or int(base[2]) == 0:
        raise AssertionError("Independent ffmpeg framemd5 time base missing or invalid")
    numerator, denominator = int(base[1]), int(base[2])
    lines = [line.strip() for line in text.splitlines() if line and not line.startswith("#")]
    records = []
    for line in lines:
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 6:
            raise AssertionError("Independent ffmpeg framemd5 output malformed")
        dts, pts, duration = (round(int(fields[index]) * numerator * 1000000 / denominator) for index in (1, 2, 3))
        records.append({"dts": dts, "pts": pts, "duration": duration,
                        "bytes": int(fields[4]), "md5": fields[5]})
    discontinuity = next(({"after_index": index + 1, "before": before, "after": after,
                           "expected_next_pts_us": before["pts"] + expected_step_us}
                          for index, (before, after) in enumerate(zip(records, records[1:]))
                          if after["pts"] != before["pts"] + expected_step_us), None)
    if not records or discontinuity is not None:
        raise AssertionError("Independent HLS decoder has missing / duplicated frame PTS: " +
                             json.dumps({"time_base": f"{numerator}/{denominator}", "decoded_frames": len(records),
                                         "first": records[0] if records else None,
                                         "last": records[-1] if records else None,
                                         "first_discontinuity": discontinuity}))
    return records


@contextmanager
def live_ffmpeg(origin, directory):
    """Independent executable consumes native HTTP directly, while source runs."""
    output, errors = directory / "http-hls.framemd5", directory / "http-hls.stderr"
    with output.open("wb") as out, errors.open("wb") as err:
        process = subprocess.Popen([str(FFMPEG), "-nostdin", "-hide_banner", "-v", "error",
                                   "-rw_timeout", "10000000", "-analyzeduration", "0", "-probesize", "32768", "-live_start_index", "0",
                                   "-i", origin + "/live/stream.m3u8", "-map", "0:v:0", "-an",
                                   "-fps_mode", "passthrough", "-enc_time_base:v", "1:1000000", "-f", "framemd5", "pipe:1"],
                                  cwd=ROOT, stdout=out, stderr=err)
        try:
            yield process, output, errors
        finally:
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


def click(cdp, selector):
    box = cdp.evaluate("(() => {const e=document.querySelector(" + json.dumps(selector) + ");"
                       "if(!e||e.disabled)throw Error('Native control missing/disabled');e.scrollIntoView({block:'center'});"
                       "const r=e.getBoundingClientRect();return {x:r.x+r.width/2,y:r.y+r.height/2}})()")
    cdp.call("Input.dispatchMouseEvent", {"type": "mousePressed", **box, "button": "left", "clickCount": 1})
    cdp.call("Input.dispatchMouseEvent", {"type": "mouseReleased", **box, "button": "left", "clickCount": 1})


def drawer_until(cdp, expression, stage, timeout=15):
    """Keep actual page/network failure evidence before child cleanup."""
    try:
        return cdp.until(expression, timeout=timeout)
    except (TimeoutError, RuntimeError) as error:
        state = cdp.evaluate("""(() => {
          const drawer=document.querySelector('#clipReviewDrawer'),list=document.querySelector('#clipReviewList'),
            refresh=document.querySelector('#clipReviewRefresh'),video=document.querySelector('#clipReviewVideo');
          return {url:location.href,readyState:document.readyState,
            drawer:drawer&&{open:drawer.open,hidden:drawer.hidden,display:getComputedStyle(drawer).display,ariaHidden:drawer.getAttribute('aria-hidden')},
            status:document.querySelector('#clipReviewStatus')?.textContent,
            listChildren:list?.children.length,listButtons:list?.querySelectorAll('button').length,
            listText:list?.textContent,listHtml:list?.innerHTML.slice(0,4000),refreshDisabled:refresh?.disabled,
            metadata:document.querySelector('#clipReviewMetadata')?.textContent,
            video:video&&{src:video.currentSrc,readyState:video.readyState,networkState:video.networkState,
              duration:Number.isFinite(video.duration)?video.duration:null,currentTime:video.currentTime,
              error:video.error&&{code:video.error.code,message:video.error.message}},
            appState:document.querySelector('#statePill')?.textContent};
        })()""")
        requests = {event['params']['requestId']: event['params']['request']['url'] for event in cdp.events
                    if event['method'] == 'Network.requestWillBeSent' and
                    urlsplit(event['params']['request']['url']).path == '/api/clips'}
        network = [{"method": event["method"], "params": event["params"]} for event in cdp.events
                   if event["method"] in ("Network.requestWillBeSent", "Network.responseReceived", "Network.loadingFinished", "Network.loadingFailed")
                   and event["params"].get("requestId") in requests]
        bodies = []
        completed = {event["params"]["requestId"] for event in cdp.events
                     if event["method"] == "Network.loadingFinished" and event["params"]["requestId"] in requests}
        for request_id in completed:
            try:
                response = cdp.call("Network.getResponseBody", {"requestId": request_id})
                bodies.append({"url": requests[request_id], "body": response.get("body", "")[:20000],
                               "base64Encoded": response.get("base64Encoded", False)})
            except (OSError, TimeoutError, RuntimeError) as diagnostic:
                bodies.append({"url": requests[request_id], "diagnostic_error": str(diagnostic)})
        exceptions = [event for event in cdp.events if event["method"] == "Runtime.exceptionThrown" or
                      event["method"] == "Runtime.consoleAPICalled" and event["params"].get("type") == "error" or
                      event["method"] == "Log.entryAdded" and event["params"]["entry"].get("level") == "error"]
        raise AssertionError("Native drawer stage failed: " + json.dumps({"stage": stage,
            "cause": str(error), "page": state, "clip_list_requests": network,
            "clip_list_response_bodies": bodies, "console_exceptions": exceptions},
            ensure_ascii=False, allow_nan=False)) from error


def drawer_acceptance(cdp, clip, screenshot=None):
    click(cdp, "#clipReviewBtn")
    drawer_until(cdp, "(() => {const e=document.querySelector('#clipReviewDrawer');return e && e.open && !e.hidden && getComputedStyle(e).display!=='none'})()", "open-dialog")
    drawer_until(cdp, "!document.querySelector('#clipReviewRefresh').disabled && Boolean(document.querySelector('#clipReviewList button'))", "initial-clip-list")
    click(cdp, "#clipReviewRefresh")
    drawer_until(cdp, "!document.querySelector('#clipReviewRefresh').disabled && Boolean(document.querySelector('#clipReviewList button'))", "refreshed-clip-list")
    click(cdp, "#clipReviewList button")
    drawer_until(cdp, "(() => {const v=document.querySelector('#clipReviewVideo');return v&&v.readyState>=2&&v.videoWidth>0&&Number.isFinite(v.duration)&&v.duration>0})()", "native-video-loaded", timeout=30)
    metadata = cdp.evaluate("document.querySelector('#clipReviewMetadata').textContent")
    video = cdp.evaluate("(() => {const v=document.querySelector('#clipReviewVideo');return {src:v.currentSrc,duration:v.duration,width:v.videoWidth,height:v.videoHeight,controls:v.controls}})()")
    shown_metadata = json.loads(metadata)
    if (urlsplit(video["src"]).path != urlsplit(clip["url"]).path or not video["controls"] or
            shown_metadata.get("filename") != clip["filename"] or shown_metadata.get("metadata") != clip["metadata"]):
        raise AssertionError("Native drawer did not expose actual local clip / controls / exact metadata")
    # Native HTMLMediaElement operations exercise the browser's demux, Range and
    # decoder. No app-state/counter/DOM injection or fake playback event.
    target = min(video["duration"] * .5, max(.05, video["duration"] - .25))
    cdp.evaluate("(() => {const v=document.querySelector('#clipReviewVideo');v.pause();v.currentTime=" + json.dumps(target) + ";return true})()")
    cdp.until("(() => {const v=document.querySelector('#clipReviewVideo');return !v.seeking && Math.abs(v.currentTime-" + json.dumps(target) + ")<.15})()")
    before = cdp.evaluate("(() => {const v=document.querySelector('#clipReviewVideo');v.muted=true;return {time:v.currentTime,frames:v.getVideoPlaybackQuality().totalVideoFrames}})()")
    cdp.evaluate("document.querySelector('#clipReviewVideo').play().then(()=>true)")
    playback = cdp.until("(() => {const v=document.querySelector('#clipReviewVideo');return v.currentTime>" + str(before["time"] + .1) + " && v.getVideoPlaybackQuality().totalVideoFrames>" + str(before["frames"]) + " && {time:v.currentTime,frames:v.getVideoPlaybackQuality().totalVideoFrames,paused:v.paused,error:v.error?.code||0}})()", timeout=15)
    cdp.evaluate("document.querySelector('#clipReviewVideo').pause();true")
    if playback["error"]:
        raise AssertionError("Native video element reported media error")
    screenshot_evidence = None
    if screenshot is not None:
        import base64
        image = cdp.call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": False})
        screenshot.write_bytes(base64.b64decode(image["data"]))
        screenshot_evidence = {"path": str(screenshot), "sha256": digest_file(screenshot),
                               "boundary": "Actual open native clip-review drawer after successful seek and decoded playback; no synthetic DOM or app state."}
    click(cdp, "#clipReviewClose")
    cdp.until("(() => {const e=document.querySelector('#clipReviewDrawer');return !e.open && getComputedStyle(e).display==='none'})()")
    cdp.until("(() => {const v=document.querySelector('#clipReviewVideo');return v.paused && !v.getAttribute('src') && v.readyState===0})()")
    return {"video": video, "metadata_text": metadata, "seek_target_seconds": target,
            "playback_start_seconds": before["time"], "playback_end_seconds": playback["time"],
            "decoded_frames_before": before["frames"], "decoded_frames_after": playback["frames"],
            "media_error": playback["error"], "drawer_closed": True, "video_released_on_close": True,
            "screenshot": screenshot_evidence}


def hls_failure(origin, message, *, resource, status, advertised_manifest, fetched_names, response=b"", elapsed_ms=None):
    """Capture original failure plus current producer state before cleanup."""
    evidence = {"resource": resource, "status": status, "request_elapsed_ms": elapsed_ms,
                "advertised_manifest": advertised_manifest.decode("utf-8", errors="replace"),
                "already_fetched_segments": list(fetched_names),
                "response_bytes": len(response), "response_prefix": response[:512].decode("utf-8", errors="replace")}
    for label, path in (("current_manifest", "/live/stream.m3u8"), ("health", "/api/health")):
        try:
            code, _, body, duration = http_request(origin, path)
            value = body.decode("utf-8", errors="replace")
            evidence[label] = {"status": code, "elapsed_ms": duration,
                               "body": json.loads(value) if label == "health" and code == 200 else value}
        except (OSError, TimeoutError, ValueError) as error:
            evidence[label] = {"diagnostic_error": str(error)}
    raise AssertionError(message + ": " + json.dumps(evidence, ensure_ascii=False, allow_nan=False))


def hls_acceptance(origin, cdp, directory):
    start = time.perf_counter()
    segments, snapshots, initialization = {}, [], None
    triggered = False
    # Source is already running. The native segmenter publishes complete GOPs.
    deadline = time.monotonic() + 60
    while True:
        status, _, body, elapsed = http_request(origin, "/live/stream.m3u8")
        if status == 200:
            names, endlist = parse_playlist(body)
            snapshots.append({"at_ms": (time.perf_counter() - start) * 1000,
                              "elapsed_ms": elapsed, "names": names, "endlist": endlist})
            if initialization is None:
                code, _, initialization, duration = http_request(origin, "/live/init.mp4")
                if code != 200 or b"ftyp" not in initialization or b"moov" not in initialization:
                    hls_failure(origin, "Native HTTP CMAF init is missing MP4 boxes",
                                resource="init.mp4", status=code, advertised_manifest=body,
                                fetched_names=segments, response=initialization, elapsed_ms=duration)
            for name in names:
                if name not in segments:
                    code, _, resource, duration = http_request(origin, "/live/" + name)
                    if code != 200 or b"moof" not in resource or b"mdat" not in resource:
                        hls_failure(origin, "Native HTTP CMAF segment missing complete moof/mdat",
                                    resource=name, status=code, advertised_manifest=body,
                                    fetched_names=segments, response=resource, elapsed_ms=duration)
                    segments[name] = resource
            break
        if status != 503 or time.monotonic() > deadline:
            raise AssertionError("Native HLS playlist did not become ready")
        time.sleep(.02)
    with live_ffmpeg(origin, directory) as (decoder, output, errors):
        while True:
            if not triggered:
                code, _, _, trigger_ms = http_request(origin, "/api/clip/trigger", method="POST", body=b"")
                if code != 202:
                    raise AssertionError("Actual native event clip trigger was rejected")
                triggered = True
            status, _, body, elapsed = http_request(origin, "/live/stream.m3u8")
            if status != 200:
                raise AssertionError("Live HLS playlist became unavailable")
            names, endlist = parse_playlist(body)
            if not snapshots or names != snapshots[-1]["names"] or endlist != snapshots[-1]["endlist"]:
                snapshots.append({"at_ms": (time.perf_counter() - start) * 1000,
                                  "elapsed_ms": elapsed, "names": names, "endlist": endlist})
            for name in names:
                if name not in segments:
                    code, _, resource, duration = http_request(origin, "/live/" + name)
                    if code != 200:
                        hls_failure(origin, "Published HLS segment could not be fetched",
                                    resource=name, status=code, advertised_manifest=body,
                                    fetched_names=segments, response=resource, elapsed_ms=duration)
                    segments[name] = resource
            finished = cdp.evaluate("document.querySelector('#statePill').textContent.includes('FINISHED')")
            if finished and endlist:
                break
            if decoder.poll() is not None and decoder.returncode:
                raise AssertionError("Independent HTTP HLS FFmpeg failed: " + errors.read_text(errors="replace")[-1200:])
            if time.monotonic() > deadline:
                raise TimeoutError("Native source / HLS ENDLIST did not finish")
            time.sleep(.025)
        decoder.wait(timeout=20)
        if decoder.returncode:
            raise AssertionError("Independent HTTP HLS decoder failed: " + errors.read_text(errors="replace")[-1200:])
        try:
            live = framehashes(output.read_bytes())
        except AssertionError as error:
            hls_failure(origin, str(error), resource="stream.m3u8", status=200,
                        advertised_manifest=body, fetched_names=segments,
                        response=errors.read_bytes())
    ordered = sorted(segments, key=lambda name: int(name[4:-4]))
    numbers = [int(name[4:-4]) for name in ordered]
    if len(ordered) < 2 or numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        raise AssertionError("Need multiple exact contiguous HLS segments")
    combined = directory / "http-hls-assembled.mp4"
    with combined.open("wb") as handle:
        handle.write(initialization)
        for name in ordered:
            handle.write(segments[name])
    result = subprocess.run([str(FFMPEG), "-nostdin", "-v", "error", "-err_detect", "explode",
                             "-i", str(combined), "-map", "0:v:0", "-an", "-fps_mode", "passthrough",
                             "-enc_time_base:v", "1:1000000", "-f", "framemd5", "pipe:1"], cwd=ROOT, capture_output=True, timeout=20, check=True)
    offline = framehashes(result.stdout)
    identity_fields = ("dts", "pts", "bytes", "md5")
    mismatch = next((index for index, (left, right) in enumerate(zip(live, offline))
                     if any(left[key] != right[key] for key in identity_fields)), None)
    if mismatch is not None or len(live) != len(offline) or len(live) != 242:
        comparison = {"http_decoded_frames": len(live), "assembled_decoded_frames": len(offline),
                      "first_mismatch_index": mismatch, "http_first": live[0], "http_last": live[-1],
                      "assembled_first": offline[0], "assembled_last": offline[-1],
                      "http_at_mismatch": None if mismatch is None else live[mismatch],
                      "assembled_at_mismatch": None if mismatch is None else offline[mismatch],
                      "collected_segments": ordered, "playlist_snapshots": snapshots}
        hls_failure(origin, "Live HTTP decode differs from exact collected CMAF frames " + json.dumps(comparison),
                    resource="stream.m3u8", status=200, advertised_manifest=body, fetched_names=segments)
    # Extract shipped per-frame SEI from the exact HTTP-fetched fragments, not
    # the producer's packet list, to detect gaps at actual segment boundaries.
    raw = subprocess.run([str(FFMPEG), "-nostdin", "-v", "error", "-i", str(combined),
                          "-map", "0:v:0", "-c:v", "copy", "-bsf:v", "h264_mp4toannexb",
                          "-f", "h264", "pipe:1"], cwd=ROOT, capture_output=True, timeout=20, check=True).stdout
    sei = extract_sei(raw)
    indices = [item["frame_index"] for item in sei]
    if len(indices) != len(live) or indices != list(range(indices[0], indices[0] + len(live))):
        raise AssertionError("Actual HTTP CMAF access units lost / duplicated source SEI frame IDs")
    return {"transport": "Independent third_party/ffmpeg/bin/ffmpeg.exe directly consumes native HTTP live playlist",
            "decoded_frames": len(live), "segments": [{"name": name, "bytes": len(segments[name]),
                       "sha256": hashlib.sha256(segments[name]).hexdigest()} for name in ordered],
            "playlist_snapshots": snapshots, "frame_sei_indices": indices,
            "decoded_frame_hashes": live, "assembled_byte_exact_decode_match": True,
            "source_frame_interval_us": 40000,
            "ffmpeg_timestamp_boundary": "Both rawvideo framemd5 outputs explicitly use1/1000000 encoder timebase with fps_mode passthrough. Exact decoded DTS/PTS, pixel hashes and sizes match; consecutive media PTS must advance by actual25fps source cadence40,000us. The archived duration field is FFmpeg's nominal rawvideo encoder packet duration, not trusted source timing and not used to hide gaps.",
            "continuous_pts": True, "endlist_observed": True,
            "clip_trigger_elapsed_ms": trigger_ms, "wall_ms": (time.perf_counter() - start) * 1000}


def browser_pass(packets, directory, executable=None, screenshot=None):
    origin, debug = f"http://127.0.0.1:{free_port()}", free_port()
    command = [CLI, "--serve", "--port", urlsplit(origin).port, "--web-dir", "web", "--model", MODEL,
               "--ep", "cpu", "--threads", "2", "--stream-codec", "h264", "--audio-source", "off",
               "--clip-dir", directory / "browser-clips", "--enhance-vascular", "auto"]
    browser_command = [chrome_executable(executable), "--headless=new", "--no-first-run",
        "--disable-background-networking", "--disable-component-update", "--disable-sync",
        "--disable-extensions", "--disable-default-apps", "--metrics-recording-only",
        "--disable-features=BackForwardCache,OptimizationHints,MediaRouter,AutofillServerCommunication",
        "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1",
        "--no-default-browser-check", f"--remote-debugging-port={debug}",
        f"--user-data-dir={directory / 'chromium-profile'}", "about:blank"]
    with packet_server(packets) as packet_origin, child(command) as server:
        wait_http(origin + "/api/videos", server)
        with child(browser_command, process_tree=True) as process:
            pages = json.loads(wait_http(f"http://127.0.0.1:{debug}/json/list", process))
            cdp = CDP(next(page["webSocketDebuggerUrl"] for page in pages if page["type"] == "page"))
            try:
                for method in ("Runtime.enable", "Log.enable", "Network.enable", "Page.enable"):
                    cdp.call(method)
                version = cdp.call("Browser.getVersion")["product"]
                cdp.call("Page.navigate", {"url": origin})
                cdp.until("window.av2?.Av2StreamDecoder && document.querySelector('#startBtn') && !document.querySelector('#startBtn').disabled")
                expression = BROWSER_DECODE.replace("__COUNT__", str(len(packets))).replace("__PACKET_ORIGIN__", json.dumps(packet_origin))
                cdp.evaluate("window.__av10Done=null;window.__av10Failure=null;(" + expression + ").then(r=>window.__av10Done=r).catch(e=>window.__av10Failure=String(e));true")
                observed = cdp.until("window.__av10Failure ? {failure:window.__av10Failure} : window.__av10Done", timeout=90)
                if "failure" in observed:
                    raise AssertionError("Real production WebCodecs decode failed: " + observed["failure"])
                samples, stats = observed["samples"], observed["stats"]
                expected = [packet_parts(packet)[0] for packet in packets]
                if (len(samples) != len(packets) or [(item["frame_index"], item["pts_us"]) for item in samples] !=
                        [(item["frame_index"], item["pts_us"]) for item in expected] or
                        not all(item["exact_frame_sei_match"] for item in samples) or
                        stats["seiMatched"] != len(packets) or stats["decoded"] != len(packets) or
                        stats["submitted"] != len(packets) or observed["pending"] or not observed["pixel_observed"] or
                        any(stats[key] for key in ("seiErrors", "decoderErrors", "recoveries", "dropped", "fallbackCount"))):
                    raise AssertionError("WebCodecs did not decode every exact source frame / SEI without fallback")
                cdp.evaluate("(() => {const s=document.querySelector('#videoSelect');s.value='102.mp4';s.dispatchEvent(new Event('change',{bubbles:true}));return true})()")
                click(cdp, "#startBtn")
                cdp.until("window.av1Performance && window.av1Performance().renderedVideoFrames>=4", timeout=30)
                # Hot configuration exercises the same production HTTP contract
                # independently of the paired native on/off timing passes.
                for mode in ("on", "off", "auto"):
                    code, _, body, _ = http_request(origin, "/api/config", {"Content-Type": "application/json"},
                                                    "POST", json.dumps({"enhance_vascular": mode}).encode())
                    if code != 200:
                        raise AssertionError("Native enhancement hot setter rejected valid mode")
                hls = hls_acceptance(origin, cdp, directory)
                deadline = time.monotonic() + 20
                while True:
                    code, _, body, _ = http_request(origin, "/api/clips")
                    listing = json.loads(body) if code == 200 else {}
                    if listing.get("clips"):
                        break
                    if time.monotonic() > deadline:
                        raise TimeoutError("Triggered actual DVR clip did not become available")
                    time.sleep(.05)
                clip = listing["clips"][0]
                ranges = range_acceptance(origin, clip, directory)
                drawer = drawer_acceptance(cdp, clip, screenshot)
                ui = cdp.evaluate("({media:window.av2Performance(),render:window.av1Performance()})")
                ui_pixels = cdp.evaluate("(() => {const c=document.querySelector('#rightFrameCanvas');return c.getContext('2d').getImageData(0,0,c.width,c.height).data.some((v,i)=>i%4!==3&&v!==0)})()")
                if (ui["media"]["protocol"] != "RTAV" or ui["media"]["fallbackCount"] or not ui_pixels or
                        not all(isinstance(ui["media"].get(key), (int, float)) and math.isfinite(ui["media"][key]) and ui["media"][key] >= 0
                                for key in ("firstFrameOutputMs", "firstFourOutputMaxMs"))):
                    raise AssertionError("Actual shipped live UI omitted H264 pixels or real cold-output diagnostics")
                external = [event["params"]["request"]["url"] for event in cdp.events
                            if event["method"] == "Network.requestWillBeSent" and
                            urlsplit(event["params"]["request"]["url"]).scheme in ("http", "https", "ws", "wss") and
                            urlsplit(event["params"]["request"]["url"]).hostname not in ("127.0.0.1", "localhost")]
                errors = [event for event in cdp.events if event["method"] == "Runtime.exceptionThrown" or
                          event["method"] == "Runtime.consoleAPICalled" and event["params"].get("type") == "error" or
                          event["method"] == "Log.entryAdded" and event["params"]["entry"].get("level") == "error"]
                if external or errors:
                    raise AssertionError("Actual browser emitted errors or external network requests")
                values = [sample["submission_to_output_ms"] for sample in samples]
                return {"browser": version, "workflow": "Project-established AV9/AV1 local Chromium CDP (benchmark_av1.CDP/child); no Orca browser",
                        "decoder_source": "Unmodified shipped window.av2.Av2StreamDecoder; hardwareAcceleration no-preference is not proof of GPU decoding",
                        "frames": len(samples), "exact_frame_sei_matches": len(samples), "samples": samples,
                        "submission_to_output_mean_ms": statistics.mean(values),
                        "submission_to_output_p95_ms": percentile(values), "submission_to_output_max_ms": max(values),
                        "first_frame_ms": values[0], "first_four_ms": values[:4], "first_four_max_ms": max(values[:4]),
                        "av9_historical_cold_max_ms": AV9_COLD_BASELINE_MS,
                        "max_minus_av9_historical_ms": max(values) - AV9_COLD_BASELINE_MS,
                        "stats": stats, "peak_pending": observed["peak_pending"], "delivery": observed["delivery"],
                        "terminal_flush_ms": observed["terminal_flush_ms"], "console_errors": len(errors),
                        "external_requests": len(external), "actual_ui": {"protocol": ui["media"]["protocol"],
                         "rendered_frames": ui["render"]["renderedVideoFrames"], "pixels": ui_pixels,
                         "first_frame_output_ms": ui["media"]["firstFrameOutputMs"],
                         "first_four_output_max_ms": ui["media"]["firstFourOutputMaxMs"],
                         "boundary": "Actual shipped WebSocket UI decoder callback timings; supplemental second decode in same browser after the independent cold decoder pass, not fresh-process hardware cold start."},
                        "hls": hls, "clips": ranges, "drawer": drawer}
            finally:
                try:
                    cdp.call("Browser.close")
                except (OSError, TimeoutError):
                    pass
                cdp.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=242)
    parser.add_argument("--browser-executable", type=Path)
    parser.add_argument("--screenshot", type=Path,
                        help="Intentional actual open-drawer PNG artifact outside the repository; absolute path recorded, not embedded")
    args = parser.parse_args()
    if args.screenshot is not None:
        args.screenshot = args.screenshot.resolve()
        if args.screenshot.is_relative_to(ROOT):
            parser.error("--screenshot must be outside the repository (for example D:/csproj/av10-preview.png)")
        if not args.screenshot.parent.is_dir():
            parser.error("--screenshot parent directory must already exist")
    if not 4 <= args.frames <= 242:
        parser.error("--frames must be 4..242; only all242 creates a formal archive")
    for required in (VIDEO, MODEL, CLI, FFMPEG):
        if not required.is_file():
            raise FileNotFoundError("Required local experiment input: " + str(required.relative_to(ROOT)))
    with tempfile.TemporaryDirectory(prefix="endoscope_av10_") as temporary:
        directory = Path(temporary)
        packets, native, enhancement = native_pass(args.frames, directory)
        browser = browser_pass(packets, directory, args.browser_executable, args.screenshot)
    checks = {"all_production_frames_decoded_exact_sei": browser["exact_frame_sei_matches"] == args.frames,
              "first_four_and_all_cold_latencies_retained": len(browser["first_four_ms"]) == 4 and len(browser["samples"]) == args.frames,
              "no_decoder_fallback_errors": not any(browser["stats"][key] for key in
                    ("seiErrors", "decoderErrors", "recoveries", "dropped", "fallbackCount")),
              "no_external_requests_or_browser_errors": browser["external_requests"] == browser["console_errors"] == 0,
              "actual_ui_h264_pixels": browser["actual_ui"]["protocol"] == "RTAV" and browser["actual_ui"]["pixels"],
              "independent_http_hls_all_frames_continuous": browser["hls"]["decoded_frames"] == 242 and browser["hls"]["continuous_pts"] and browser["hls"]["assembled_byte_exact_decode_match"],
              "exact_native_clip_http_ranges": browser["clips"]["exact_native_file"] and browser["clips"]["independent_metadata_exact"] and all(item.get("exact_bytes", True) for item in browser["clips"]["ranges"]),
              "native_drawer_seek_and_play": browser["drawer"]["decoded_frames_after"] > browser["drawer"]["decoded_frames_before"] and browser["drawer"]["media_error"] == 0 and browser["drawer"]["video_released_on_close"],
              "paired_enhancement_measured": bool(enhancement["paired_pixel_samples"]) and enhancement["modes"]["on"]["enhancement_active_frames"] == args.frames}
    if not all(checks.values()):
        raise AssertionError("AV10 objective checks failed")
    provenance = {label: {"path": path.relative_to(ROOT).as_posix(), "sha256": digest_file(path)}
                  for label, path in (("video", VIDEO), ("model", MODEL), ("production_dll", ROOT / "cpp_engine/build/rt_core.dll"),
                                      ("native_cli", CLI), ("independent_ffmpeg", FFMPEG), ("shipped_app_js", ROOT / "web/app.js"))}
    result = {"schema_version": 1, "experiment": "av10", "source_clip": "102", "requested_frames": args.frames,
              "measured_at_utc": datetime.now(timezone.utc).isoformat(), "artifacts": provenance,
              "checks": checks, "native": native, "browser": browser, "enhancement": enhancement,
              "boundaries": {
                  "source": "CPU2 QDQ production-DLL paired off/on passes over actual102.mp4; independent full242 source replay in the shipped UI for HTTP HLS / clip acceptance. Smoke changes only paired/native decoder frame count and is never formal.",
                  "browser": "Established project AV9/AV1 CDP workflow. All local HTTP binary packet preload finishes before constructing the shipped decoder; source-PTS paced submissions with max4 pending and actual task yields, no CDP packet-by-packet or submit-all/drain-all batching. Only one terminal flush. Every frame including first / first4 / global maximum remains archived. Accept-to-VideoFrame callback includes parser, configuration, decoder and scheduling, excludes packet fetch, inference and display. Fresh browser profile; no-preference does not verify GPU. Preloading before construction changes AV9's interleaved-fetch environment, so historical AV9 maximum814.900ms is not apples-to-apples or a controlled paired baseline or proof of an encoder fix; libx264 zerolatency/lookahead0/bframes0 already existed.",
                  "hls": "Independent repository ffmpeg.exe reads native localhost live HTTP while real source runs; full per-frame framemd5 / PTS compared with independently decoded exact HTTP-fetched init plus all segments, plus contiguous embedded SEI frame IDs. Localhost continuity only, not WAN / packet-loss / capacity / glass-to-glass latency.",
                  "clips": "Actual triggered native DVR file compared byte-for-byte with HTTP200 and closed/middle/suffix/open-end206 ranges;416 and encoded traversal rejected. End-to-end request timings include local transport and Python read. Real drawer controls select native video; actual HTMLMediaElement seek and decoded-frame playback, not mocked events.",
                  "enhancement": enhancement["timing_boundary"] + " " + enhancement["quality_boundary"]}}
    if args.frames != 242:
        print(json.dumps({"smoke_only_no_archive": True, **result}, indent=2, allow_nan=False))
        return
    archive_dir = ROOT / "experiments/results"
    if not archive_dir.is_dir():
        archive_dir = ROOT / "experiments"
    destination = archive_dir / ("av10_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        handle.write("\n")
    print(json.dumps({"archive": destination.relative_to(ROOT).as_posix(), "checks": checks,
                      "first_frame_ms": browser["first_frame_ms"], "first_four_ms": browser["first_four_ms"],
                      "all_frames_max_ms": browser["submission_to_output_max_ms"],
                      "hls_frames": browser["hls"]["decoded_frames"],
                      "native_cold_start_first_frame_ms": native["cold_start_first_frame_ms"],
                      "drawer_screenshot": browser["drawer"]["screenshot"]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
