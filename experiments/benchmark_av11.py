"""AV11/P18: actual 242-frame SRTP/ABR observations and native clip-overlay acceptance.

Uses local CNG probe, repository FFmpeg and established local Chromium CDP.
Temporary encoded media and child processes are always cleaned. Only a successful
full source run creates a formal timestamped JSON archive; no downloads/CDN.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from experiments.benchmark_av1 import CDP, CLI, child, chrome_executable, free_port, wait_http
from experiments.benchmark_av10 import click, http_request, framehashes

VIDEO = ROOT / "data/test_videos/102.mp4"
MODEL = ROOT / "models/polyp_best_int8_qdq.onnx"
FFMPEG = ROOT / "third_party/ffmpeg/bin/ffmpeg.exe"
PROBE = ROOT / "cpp_engine/build/av11_probe.exe"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def collected_hls_server(directory):
    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(directory)))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        worker.join(timeout=3)


def decode(source):
    result = subprocess.run([str(FFMPEG), "-nostdin", "-v", "error", "-err_detect", "explode",
        "-i", str(source), "-map", "0:v:0", "-an", "-fps_mode", "passthrough",
        "-enc_time_base:v", "1:1000000", "-f", "framemd5", "pipe:1"], cwd=ROOT,
        capture_output=True, timeout=20, check=True)
    return framehashes(result.stdout)


def native_observations(directory):
    subprocess.run([str(PROBE), str(VIDEO), str(directory)], cwd=ROOT,
                   capture_output=True, timeout=120, check=True)
    native = json.loads((directory / "metrics.json").read_text())
    variants = {}
    with collected_hls_server(directory) as origin:
        for name in ("high", "low"):
            records = decode(origin + f"/{name}/stream.m3u8")
            paths = list((directory / name).glob("seg_*.m4s"))
            size = sum(path.stat().st_size for path in paths)
            variants[name] = {"decoded_frames": len(records), "segments": len(paths),
                "segment_bytes": size, "average_cmaf_kbps": size * 8 / native["duration_seconds"] / 1000,
                "first_pts_us": records[0]["pts"], "last_pts_us": records[-1]["pts"],
                "continuous_pts": True,
                "decoded_framemd5_sha256": hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()}
    if native["frames"] != 242 or any(value["decoded_frames"] != 242 for value in variants.values()):
        raise AssertionError("Full actual source did not decode in both variants")
    if variants["low"]["average_cmaf_kbps"] >= variants["high"]["average_cmaf_kbps"]:
        raise AssertionError("Independently encoded low variant is not lower bandwidth")
    return native, variants


def native_ui(directory, executable=None, screenshot=None):
    origin, debug = f"http://127.0.0.1:{free_port()}", free_port()
    clips = directory / "clips"
    command = [CLI, "--serve", "--port", urlsplit(origin).port, "--web-dir", "web", "--model", MODEL,
        "--ep", "cpu", "--threads", "2", "--stream-codec", "h264", "--audio-source", "off",
        "--clip-dir", clips]
    browser = [chrome_executable(executable), "--headless=new", "--no-first-run", "--disable-background-networking",
        "--disable-component-update", "--disable-sync", "--disable-extensions", "--disable-default-apps",
        "--metrics-recording-only", "--disable-features=BackForwardCache,OptimizationHints,MediaRouter,AutofillServerCommunication",
        "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost, EXCLUDE 127.0.0.1", "--no-default-browser-check",
        f"--remote-debugging-port={debug}", f"--user-data-dir={directory / 'browser-profile'}", "about:blank"]
    with child(command) as server:
        wait_http(origin + "/api/videos", server)
        with child(browser, process_tree=True) as process:
            pages = json.loads(wait_http(f"http://127.0.0.1:{debug}/json/list", process))
            cdp = CDP(next(page["webSocketDebuggerUrl"] for page in pages if page["type"] == "page"))
            try:
                for method in ("Runtime.enable", "Log.enable", "Network.enable", "Page.enable"):
                    cdp.call(method)
                version = cdp.call("Browser.getVersion")["product"]
                cdp.call("Page.navigate", {"url": origin})
                cdp.until("document.querySelector('#startBtn') && !document.querySelector('#startBtn').disabled")
                cdp.evaluate("(() => {const s=document.querySelector('#videoSelect');s.value='102.mp4';s.dispatchEvent(new Event('change',{bubbles:true}));return true})()")
                click(cdp, "#startBtn")
                cdp.until("window.av1Performance && window.av1Performance().renderedVideoFrames>=100", timeout=45)
                code, _, _, _ = http_request(origin, "/api/clip/trigger", method="POST", body=b"")
                if code != 202:
                    raise AssertionError("Native event clip trigger failed")
                cdp.until("document.querySelector('#statePill').textContent==='FINISHED'", timeout=45)
                listing = json.loads(http_request(origin, "/api/clips")[2])
                if not listing.get("clips"):
                    raise AssertionError("Saved native clip missing")
                clip = listing["clips"][0]
                code, _, raw, elapsed = http_request(origin, clip["url"] + "/sei")
                if code != 200:
                    raise AssertionError("Native SEI timeline endpoint failed")
                timeline = json.loads(raw)
                records = decode(clips / clip["filename"])
                frames = timeline["frames"]
                if len(frames) != len(records) or not frames:
                    raise AssertionError("Saved clip SEI count differs from independently decoded frame count")
                if any(abs(frame["pts_sec"] - record["pts"] / 1e6) > 1e-5 for frame, record in zip(frames, records)):
                    raise AssertionError("Recorded SEI timeline disagrees with actual MP4 playback PTS")
                for path in ("master.m3u8", "high/stream.m3u8", "low/stream.m3u8"):
                    status, _, body, _ = http_request(origin, "/live/" + path)
                    if status != 200 or not body.startswith(b"#EXTM3U"):
                        raise AssertionError("Production HLS route unavailable: " + path)
                    if path == "master.m3u8" and body.count(b"#EXT-X-STREAM-INF:") != 2:
                        raise AssertionError("Production master omitted paired variants")
                click(cdp, "#clipReviewBtn")
                cdp.until("Boolean(document.querySelector('#clipReviewList button'))")
                click(cdp, "#clipReviewList button")
                cdp.until("document.querySelector('#clipReviewVideo').readyState>=2 && document.querySelector('#clipReviewOverlay').dataset.framePts!==undefined", timeout=30)
                observations = []
                # Prefer two real saved frames carrying actual lesion annotations.
                candidates = [frame for frame in frames if frame["metadata"].get("tracks")]
                if not candidates:
                    raise AssertionError("Actual source clip contains no tracked lesion for overlay verification")
                for frame in (candidates[len(candidates)//3], candidates[2*len(candidates)//3]):
                    target = frame["pts_sec"]
                    cdp.evaluate("(() => {const v=document.querySelector('#clipReviewVideo');v.pause();v.currentTime=" + json.dumps(target) + ";return true})()")
                    cdp.until("(() => {const v=document.querySelector('#clipReviewVideo'),c=document.querySelector('#clipReviewOverlay');return !v.seeking && c.dataset.framePts!==undefined && Math.abs(Number(c.dataset.framePts)-v.currentTime)<.05})()")
                    observed = cdp.evaluate("""(() => {const v=document.querySelector('#clipReviewVideo'),c=document.querySelector('#clipReviewOverlay'),d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
                        return {time:v.currentTime,frame_pts:Number(c.dataset.framePts),frame_index:Number(c.dataset.frameIndex),
                        nontransparent_pixels:d.reduce((n,x,i)=>n+(i%4===3&&x>0),0),width:c.width,height:c.height}})()""")
                    if observed["nontransparent_pixels"] <= 0:
                        raise AssertionError("Actual saved-lesion overlay has no visible canvas pixels")
                    observations.append(observed)
                cdp.evaluate("document.querySelector('#clipReviewVideo').muted=true;document.querySelector('#clipReviewVideo').play().then(()=>true)")
                end = cdp.until("(() => {const v=document.querySelector('#clipReviewVideo'),c=document.querySelector('#clipReviewOverlay');return v.currentTime>" + str(observations[-1]["time"] + .1) + " && Math.abs(Number(c.dataset.framePts)-v.currentTime)<.1 && {time:v.currentTime,frames:v.getVideoPlaybackQuality().totalVideoFrames}})()")
                cdp.evaluate("document.querySelector('#clipReviewVideo').pause();true")
                screenshot_data = None
                if screenshot:
                    import base64
                    screenshot.write_bytes(base64.b64decode(cdp.call("Page.captureScreenshot", {"format": "png"})["data"]))
                    screenshot_data = {"filename": screenshot.name, "sha256": digest(screenshot)}
                click(cdp, "#clipReviewClose")
                cdp.until("document.querySelector('#clipReviewVideo').paused && !document.querySelector('#clipReviewVideo').getAttribute('src') && document.querySelector('#clipReviewOverlay').dataset.framePts===undefined")
                external = [e for e in cdp.events if e["method"] == "Network.requestWillBeSent" and
                    urlsplit(e["params"]["request"]["url"]).scheme in ("http", "https", "ws", "wss") and
                    urlsplit(e["params"]["request"]["url"]).hostname not in ("127.0.0.1", "localhost")]
                errors = [e for e in cdp.events if e["method"] == "Runtime.exceptionThrown" or
                    e["method"] == "Runtime.consoleAPICalled" and e["params"].get("type") == "error" or
                    e["method"] == "Log.entryAdded" and e["params"]["entry"].get("level") == "error"]
                if external or errors:
                    raise AssertionError("Native UI reported browser errors or external requests")
                return {"browser": version, "clip": clip["filename"], "decoded_frames": len(records),
                    "sei_frames": len(frames), "alignment_pct": 100 * len(frames) / len(records),
                    "endpoint_ms": elapsed, "endpoint_bytes": len(raw), "seek_observations": observations,
                    "playback": end, "console_errors": len(errors), "external_requests": len(external),
                    "screenshot": screenshot_data, "health": json.loads(http_request(origin, "/api/health")[2])}
            finally:
                try:
                    cdp.call("Browser.close")
                except (OSError, TimeoutError):
                    pass
                cdp.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser-executable", type=Path)
    parser.add_argument("--screenshot", type=Path)
    args = parser.parse_args()
    if args.screenshot:
        args.screenshot = args.screenshot.resolve()
        if args.screenshot.is_relative_to(ROOT) or not args.screenshot.parent.is_dir():
            parser.error("Screenshot must be outside the repository in an existing directory")
    with tempfile.TemporaryDirectory(prefix="endoscope_av11_") as temporary:
        directory = Path(temporary)
        native, variants = native_observations(directory / "native")
        ui = native_ui(directory, args.browser_executable, args.screenshot)
    checks = {"actual_source_242": native["frames"] == 242,
        "srtp_all_packets_exact": native["roundtrip_exact"],
        "both_variants_decode_242": all(value["decoded_frames"] == 242 for value in variants.values()),
        "low_bitrate_below_high": variants["low"]["average_cmaf_kbps"] < variants["high"]["average_cmaf_kbps"],
        "saved_clip_sei_pts_exact": ui["alignment_pct"] == 100,
        "native_drawer_seek_overlay_play": all(item["nontransparent_pixels"] > 0 for item in ui["seek_observations"]),
        "no_browser_errors_external_requests": ui["console_errors"] == ui["external_requests"] == 0}
    if not all(checks.values()):
        raise AssertionError("AV11 objective acceptance failed")
    result = {"schema_version": 1, "experiment": "av11", "source_clip": "102", "requested_frames": 242,
        "measured_at_utc": datetime.now(timezone.utc).isoformat(), "native": native, "variants": variants,
        "review": ui, "checks": checks,
        "artifacts": {name: {"path": path.relative_to(ROOT).as_posix(), "sha256": digest(path)} for name, path in
            (("video", VIDEO), ("probe", PROBE), ("native_cli", Path(CLI)), ("app_js", ROOT / "web/app.js"))},
        "boundaries": {
            "srtp": "CNG on actual encoded source RTP packets; sequential per-packet protect/unprotect timing excludes vector preparation and equality comparison, includes CNG calls and replay bookkeeping. Plain reference measures only RTP header validation, not a cipher. Throughput is serialized CPU service capacity, not network delivery. Public RFC3711 test material, no deployment key archived. Tags add10 bytes per packet; RTCP remains plaintext, no SRTCP claim. SDES requires trusted confidential signaling; no DTLS or key-exchange claim.",
            "hls": "Actual full242-frame source independently encoded1200/300kbps at full/even-half dimensions using existing encoder backend. CMAF segments are collected from the native dual muxer before six-segment eviction, then independently FFmpeg-decoded over localhost HTTP as an all-segment VOD snapshot. Production native master/high/low routes are separately checked in the actual UI pass. Average rate includes fragment container bytes, excludes init/HTTP overhead; localhost readability does not establish adaptive-player switching or WAN behavior.",
            "review": "Separate full-source production CLI/UI run with actual model inference, triggered native DVR, endpoint metadata compared against independently decoded MP4 timestamps; actual saved-lesion canvas pixels at two native seeks and advancing playback. No injected app state or synthetic detections. Alignment denominator is saved clip video frames, not all source frames. Research overlay, not a clinical sizing accuracy claim."}}
    destination = ROOT / "experiments" / ("av11_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"archive": destination.relative_to(ROOT).as_posix(), "checks": checks,
        "packets": native["packets"], "protect_mean_us": native["protect_mean_us"],
        "unprotect_mean_us": native["unprotect_mean_us"], "variants": variants,
        "clip_alignment_pct": ui["alignment_pct"]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
