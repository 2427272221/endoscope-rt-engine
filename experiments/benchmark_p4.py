"""Sequential Windows loopback RTFR comparison and no-drop replay checks."""

import argparse
import csv
import filecmp
import json
import math
import os
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from contextlib import contextmanager
from http.client import HTTPConnection
from pathlib import Path

import psutil
from websockets.sync.client import connect


ROOT = Path(__file__).resolve().parents[1]
CLI = ROOT / "cpp_engine/build/rt_engine_cli.exe"
MODEL = ROOT / "models/polyp_best_int8_qdq.onnx"
VIDEO = "102.mp4"
FRAMES = 242
WARMUP = 10
ENV = dict(os.environ, OPENCV_FFMPEG_THREADS="1", OPENCV_FOR_THREADS_NUM="1",
           OPENBLAS_NUM_THREADS="1", NO_PROXY="localhost,127.0.0.1")


def wait_idle():
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        load = psutil.cpu_percent(interval=2)
        if load < 12:
            print(f"Pre-run host CPU: {load}%", flush=True)
            return
    raise RuntimeError("Host is busy; stop other workloads before benchmarking")


@contextmanager
def service(native):
    port = 2002 if native else 2001
    if any(c.laddr.port == port and c.status == "LISTEN" for c in psutil.net_connections("tcp")):
        raise RuntimeError(f"Port {port} in use")
    command = ([CLI, "--serve", "--port", str(port), "--web-dir", "web"] if native else
               [sys.executable, "engine/web_server.py", "--right-only"])
    proc = psutil.Popen(command, cwd=ROOT, env=ENV)
    try:
        deadline = time.monotonic() + 30
        while True:
            http = HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                http.request("GET", "/api/videos")
                if VIDEO not in json.loads(http.getresponse().read())["videos"]:
                    raise RuntimeError(f"Missing {VIDEO}")
                break
            except ConnectionRefusedError:
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise
                time.sleep(0.1)
            finally:
                http.close()
        # A Windows venv launcher can have a separate interpreter process.
        processes = [proc, *proc.children(recursive=True)]

        def cpu_seconds():
            times = [p.cpu_times() for p in processes]
            return sum(t.user + t.system for t in times)

        with connect(f"ws://127.0.0.1:{port}/ws/compare", compression=None, close_timeout=3) as ws:
            yield ws, cpu_seconds
    finally:
        if proc.poll() is None:
            for child in proc.children(recursive=True):
                child.terminate()
            proc.terminate()
        proc.wait(timeout=10)


def stream(native):
    wait_idle()
    samples = []
    with service(native) as (ws, cpu_seconds):
        hello = json.loads(ws.recv(timeout=10))
        assert hello["right_only"]
        ws.send(json.dumps(dict(type="start", video=VIDEO, right_engine="cpp", model_precision="int8_qdq")))
        index = 0
        while True:
            data = ws.recv(timeout=20)
            now = time.perf_counter_ns()
            if isinstance(data, str):
                msg = json.loads(data)
                if msg["type"] == "error" or msg.get("state") == "error":
                    raise RuntimeError(msg)
                if msg["type"] == "status" and msg["state"] == "running":
                    assert msg["model_precision"] == "int8_qdq" and msg["active_engine"] == "cpp"
                if msg.get("state") == "finished":
                    break
                continue
            magic, size = struct.unpack_from("<4sI", data)
            header = json.loads(data[8:8+size])
            assert magic == b"RTFR" and header["payload_bytes"] == len(data) - size - 8
            assert header["active_ep"] == "CPUExecutionProvider" and header["io_binding"]
            assert header["frame_index"] == index, (index, header["frame_index"])
            t = header["telemetry"]
            coverage = t["quadrant_coverage"]
            assert len(coverage) == 4 and all(0 <= value <= 100 for value in coverage)
            assert t["blind_spot_mask"] == sum(1 << i for i, v in enumerate(coverage)
                                               if t["withdrawal_status"] == 2 and v < 35)
            index += 1
            if index == WARMUP:
                start_cpu = cpu_seconds()
            if index > WARMUP:
                latency = (now - header["capture_ns"]) / 1e6
                residual = latency - t["e2e_latency_ms"] - header["pack_ms"]
                assert -0.01 <= residual < 10000, (latency, residual)
                samples.append((latency, t["e2e_latency_ms"], header["pack_ms"],
                                t["jpeg_encode_ms"], residual))
            if index == FRAMES:
                cpu = (cpu_seconds() - start_cpu) * 1000
        assert index == FRAMES
    return samples, cpu


def report(label, samples, cpu):
    means = map(statistics.mean, zip(*samples))
    p95 = sorted(s[0] for s in samples)[math.ceil(0.95 * len(samples)) - 1]
    print(label, len(samples), "mean/core/pack/jpeg/residual/p95/cpu_ms_per_frame:",
          *(f"{x:.3f}" for x in (*means, p95, cpu / len(samples))), flush=True)


def verify_replay():
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        source = base / "source.rtrec"

        def run(name, *args):
            wait_idle()
            metrics = base / f"{name}.csv"
            start = time.perf_counter()
            subprocess.run([CLI, "--model", MODEL, "--ep", "cpu", "--threads", "4", "--no-stage2",
                            "--no-governor", "--metrics", metrics, "--trace", base / f"{name}.json", *args],
                           cwd=ROOT, env=ENV, check=True, stdout=subprocess.DEVNULL, timeout=300)
            print(f"{name} CLI wall: {time.perf_counter() - start:.3f} s", flush=True)
            with metrics.open() as f:
                return list(csv.DictReader(f))

        run("record", "--video", ROOT / "data/test_videos" / VIDEO, "--record", source)
        timestamps = []
        with source.open("rb") as f:
            assert struct.unpack("<4sHHIIIQ12x", f.read(40)) == (b"RTRC", 1, 1, 560, 480, 25000, FRAMES)
            for _ in range(FRAMES):
                ts, n, crc = struct.unpack("<QII", f.read(16))
                assert n == 560 * 480 * 3 and zlib.crc32(f.read(n)) == crc
                timestamps.append(ts)
            assert not f.read(1) and timestamps == sorted(timestamps)
        span = (timestamps[-1] - timestamps[0]) / 1e6
        print(f"Recording: {FRAMES} frames, {source.stat().st_size} bytes, span {span:.3f} s", flush=True)
        fields = ("coverage_superior", "coverage_inferior", "coverage_left", "coverage_right")
        keys = ("frame_index", "detections", "primary_track_id", "cam_dx", "cam_dy", "cam_scale",
                "cam_dtheta", "withdrawal_status", *fields, "blind_spot_mask")
        reference = None
        for speed in (1.0, 0.25):
            target = base / f"{speed}.rtrec"
            rows = run(str(speed), "--replay", source, "--replay-speed", str(speed), "--record", target)
            assert filecmp.cmp(source, target, shallow=False)
            assert [int(r["frame_index"]) for r in rows] == list(range(FRAMES))
            values = [tuple(r[key] for key in keys) for r in rows]
            if reference is not None:
                assert values == reference, "replay telemetry changed"
            reference = values
            elapsed = (int(rows[-1]["capture_ns"]) - int(rows[0]["capture_ns"])) / 1e9
            assert abs(elapsed - span / speed) < 0.1, "replay clock missed target"
            coverage = [round(statistics.mean(float(r[k]) for r in rows), 3) for k in fields]
            alerts = sum(int(r["blind_spot_mask"]) != 0 for r in rows)
            print(f"{speed}x: {len(rows)} identical frames, span {elapsed:.3f} s, "
                  f"target {span/speed:.3f} s, mean S/I/L/R {coverage}, alerts {alerts}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=("stream", "replay"))
    args = parser.parse_args()
    if args.only != "replay":
        results = {"FastAPI": [], "C++": []}
        for label in ("FastAPI", "C++", "C++", "FastAPI"):
            result = stream(label == "C++")
            report(label, *result)
            results[label].append(result)
        for label, runs in results.items():
            report(label + " pooled", [s for data, _ in runs for s in data], sum(cpu for _, cpu in runs))
    if args.only != "stream":
        verify_replay()
