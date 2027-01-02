"""Paired AV-26 replay. Drain TCP during timing and validate buffered bodies afterwards."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.cpp_bridge import CppCoreEngine, RT_RC_OK
from experiments.benchmark_av24 import DEFAULT, MODEL, VIDEO_DIR
from experiments.igtl_client import connect, decode, receive, require, verify_landmarks, wait_clients

VIDEO = "102.mp4"
FRAMES = 242


def engine(directory, port=-1):
    return CppCoreEngine.create(
        MODEL, 560, 480, ep="cpu", threads=2, detect_interval=1, render_annotations=False,
        gpu_preprocess="cpu", async_media=False, stream_codec="mjpeg", audio_source="off",
        igtl_port=port, latency_target_ms=1000, case_store=directory / "cases.jsonl",
        privacy_mode="off", enhance_vascular="off")


def start(core, video=VIDEO):
    core.configure_watchdog(1000)
    core.update_runtime_config(conf_threshold=DEFAULT)
    core.start(VIDEO_DIR / video)
    return core.health()["igtl_port"]


def snapshot(core):
    t = core.telemetry()
    require(not t.bypass_active and not t.frame_infer_skipped and not t.governor_level, "degraded replay")
    memory = core.av25_telemetry()
    links = {a["track_id"]: a["unique_lesion_id"] for a in memory["lesion_links"]}
    ghosts = [a["unique_lesion_id"] for a in memory["ghost_anchors"]]
    centers = {}
    for track in core.tracks():
        if track.id in links:
            x = (max(0, track.x1) + min(560, track.x2) - 560) / 2
            y = (480 - max(0, track.y1) - min(480, track.y2)) / 2
            centers[links[track.id]] = (x, y)
    return t.sweep_depth_mm, centers, ghosts


def drain(sock):
    data = [receive(sock) for _ in range(FRAMES)]
    return data, perf_counter_ns()


def measurements(run):
    elapsed = run["elapsed_ns"] / 1e9
    return dict(variant=run["variant"], video=VIDEO, frames_captured=FRAMES,
                effective_fps=round(FRAMES / elapsed, 4),
                igtl_serialization_us_per_frame=round(run["serialization_ns"] / FRAMES / 1000, 4),
                igtl_crc_passed=run["crc_passed"], igtl_packets_sent=run["packets"],
                igtl_bytes_sent=run["bytes"], igtl_rx_mbps=round(run["received"] * 8 / elapsed / 1e6, 4),
                igtl_lock_points=run["locks"], igtl_ghost_points=run["ghosts"])


def replay(on):
    with tempfile.TemporaryDirectory(dir=ROOT) as temp, engine(Path(temp)) as core:
        port = start(core)
        require(port > 0, "no loopback port")
        with (connect(port) if on else nullcontext()) as sock, ThreadPoolExecutor(1) as pool:
            wait_clients(core, int(on))
            frames = []
            reader = pool.submit(drain, sock) if on else None
            begin = perf_counter_ns()
            for index in range(FRAMES):
                require(core.step() == RT_RC_OK and core.poll_latest_view().frame_index == index, "frame gap")
                frames.append(snapshot(core))
            end = perf_counter_ns()
            bundles, drained = reader.result(timeout=15) if reader else ([], end)
            elapsed = max(end, drained) - begin
            stats = core.health()
            require(stats["schema_version"] == 41, "native schema")
            require(stats["igtl_frames_serialized"] == len(bundles), "serialization count")
            require(stats["igtl_connected_clients"] == int(on), "client count")
    # The native session and sockets have been closed. No disk or CRC work in timed replay.
    received = crc = locks = ghosts = metadata_bytes = 0
    last = {}
    for index, bundle in enumerate(bundles):
        fields = {}
        rgb, spacing, matrix, points = decode(bundle, index, metadata=fields)
        metadata_bytes += sum(8 + len(k) + len(v) for k, v in fields.items())
        depth, observed, dormant = frames[index]
        require(math.isclose(matrix[2][3], depth, abs_tol=1e-4, rel_tol=1e-6), "depth")
        require(len(rgb) == 806400, "RGB size")
        verify_landmarks(matrix, spacing, points, observed, dormant, last)
        received += sum(58 + len(body) for _, body in bundle)
        locks += len(observed)
        ghosts += len(dormant)
        crc += len(bundle)
    return dict(variant="subscriber" if on else "idle", elapsed_ns=elapsed,
                serialization_ns=stats["igtl_serialization_ns"], packets=stats["igtl_packets_sent"],
                bytes=stats["igtl_bytes_sent"], received=received, crc_passed=crc,
                locks=locks, ghosts=ghosts, metadata_bytes=metadata_bytes, frames=len(frames))


def validate(data):
    require(data["video"] == VIDEO and data["model"] == MODEL.name and data["schema_version"] == 33
            and data["threshold"] == DEFAULT,
            "AV-26 metadata")
    require([r["variant"] for r in data["runs"]] == ["idle", "subscriber"], "invalid pair")
    for on, r in enumerate(data["runs"]):
        require(all(type(v) is int and v >= 0 for k, v in r.items() if k != "variant"), "invalid counter")
        require(r["frames"] == FRAMES and 0 <= r["serialization_ns"] < r["elapsed_ns"], "invalid time")
        require(bool(r["serialization_ns"]) == bool(on), "serialization timing")
        require(r["packets"] == r["crc_passed"] == on * FRAMES * 3, "incomplete stream")
        expected = on * FRAMES * (3 * (58 + 12 + 2) + 72 + 560 * 480 * 3 + 48)
        # Original P33 archives have an empty metadata index.
        if "metadata_bytes" in r:
            require(on * FRAMES * 100 <= r["metadata_bytes"] <= on * FRAMES * 160, "metadata bytes")
            expected += r["metadata_bytes"]
        require(on or r["locks"] + r["ghosts"] == 0, "unexpected landmarks")
        require(r["received"] == r["bytes"] == expected + 136 * (r["locks"] + r["ghosts"]), "wire size")
    require(data["results"] == list(map(measurements, data["runs"])), "derived metrics")


if __name__ == "__main__":
    runs = [replay(False), replay(True)]
    data = dict(schema_version=33, video=VIDEO, model=MODEL.name, threshold=DEFAULT, runs=runs,
                results=list(map(measurements, runs)))
    validate(data)
    archive = ROOT / "experiments" / datetime.now(timezone.utc).strftime("av26_%Y%m%dT%H%M%S%fZ.json")
    archive.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(archive.name, data["results"])
