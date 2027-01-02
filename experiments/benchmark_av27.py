"""AV-27. Counterbalanced synchronous CPU replay with native frame telemetry."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from queue import SimpleQueue
from statistics import fmean
from threading import Thread
import sys
import tempfile
from time import perf_counter_ns, sleep

import psutil

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.benchmark_av26 import DEFAULT, FRAMES, MODEL, RT_RC_OK, VIDEO, engine, start

FPS = 30
ROUNDS = 4
STRENGTH = 0.7
MODES = ("paced", "afap")
COLUMNS = ["dispatch_ns", "ready_ns", "optics_ms", "center_x", "center_y", "confidence", "feed_ns"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def schedule():
    # Reverse mode and feature order independently. Each pair uses fresh sessions.
    for trial in range(ROUNDS):
        for mode in MODES[::(-1 if trial % 2 else 1)]:
            first = bool((trial // 2 + MODES.index(mode)) % 2)
            for enabled in (first, not first):
                yield trial + 1, mode, enabled


def tick(index):
    return index * 1_000_000_000 // FPS


def wait_until(deadline):
    remaining = deadline - perf_counter_ns()
    if remaining > 600_000:
        sleep((remaining - 500_000) / 1e9)
    while perf_counter_ns() < deadline:
        pass


def feed(queue):
    # Release file-frame tickets independently of the consumer's inference rate.
    origin = perf_counter_ns()
    for i in range(FRAMES):
        wait_until(origin + tick(i))
        queue.put((origin, perf_counter_ns()))


def replay(trial, mode, enabled):
    process = psutil.Process()
    paced = mode == "paced"
    with tempfile.TemporaryDirectory(dir=ROOT) as directory, engine(Path(directory), 0) as core:
        core.configure_optics(enabled, STRENGTH)
        start(core)
        health = core.health()
        require(health["schema_version"] == 38 and health["optics_enabled"] is enabled, "wrong engine")
        samples = []
        rss_start = process.memory_info().rss
        if paced:
            queue = SimpleQueue()
            producer = Thread(target=feed, args=(queue,))
            producer.start()
        begin = perf_counter_ns()
        for i in range(FRAMES):
            if paced:
                begin, released = queue.get()
            sent = perf_counter_ns()
            require(core.step() == RT_RC_OK, "early EOF")
            frame = core.poll_latest_view()
            ready = perf_counter_ns()
            t = core.telemetry()
            require(frame.frame_index == i and not (t.bypass_active or t.frame_infer_skipped or t.governor_level),
                    f"gap or degraded inference at {trial}/{mode}/{enabled}/{i}")
            samples.append([sent - begin, ready - begin, t.optics_comp_ms,
                            t.lumen_center_x, t.lumen_center_y, t.lumen_confidence, released - begin if paced else sent - begin])
        if paced:
            producer.join()
        rss_end = process.memory_info().rss
    return dict(trial=trial, mode=mode, enabled=enabled, rss_start=rss_start, rss_end=rss_end, samples=samples)


def percentile(ordered, p):
    pos = p * (len(ordered) - 1)
    i = int(pos)
    return ordered[i] + (ordered[min(i + 1, len(ordered) - 1)] - ordered[i]) * (pos - i)


def measurements(runs, mode, enabled):
    selected = [r for r in runs if r["mode"] == mode and r["enabled"] == enabled]
    paced = mode == "paced"
    samples = [sample for run in selected for sample in run["samples"]]
    latency = sorted((row[1] - (tick(i % FRAMES) if paced else row[0])) / 1e6
                     for i, row in enumerate(samples))
    rates = [FRAMES * 1e9 / r["samples"][-1][1] for r in selected]
    drift = [(r["rss_end"] - r["rss_start"]) / 2**20 for r in selected]
    result = dict(variant=mode + ("_on" if enabled else "_off"), video=VIDEO, rounds=len(selected),
                  frames_captured=len(samples), effective_fps=round(fmean(rates), 4),
                  fps_min=round(min(rates), 4), fps_max=round(max(rates), 4),
                  optics_comp_ms=round(fmean(r[2] for r in samples), 5),
                  lumen_confident_frames=sum(s[5] >= 0.45 for s in samples),
                  working_set_delta_mib=round(fmean(drift), 4),
                  working_set_delta_max_mib=round(max(drift), 4))
    for label, p in (("p50", .5), ("p95", .95), ("p99", .99), ("p999", .999)):
        result[f"response_{label}_ms"] = round(percentile(latency, p), 4)
    service = sorted((r[1] - r[0]) / 1e6 for r in samples)
    result["service_p99_ms"] = round(percentile(service, .99), 4)
    if paced:
        result["feed_fps"] = round(fmean((FRAMES - 1) * 1e9 / (r["samples"][-1][6] - r["samples"][0][6])
                                           for r in selected), 4)
        result["feed_p99_ms"] = round(percentile(sorted((s[6] - tick(i % FRAMES)) / 1e6
                                                       for i, s in enumerate(samples)), .99), 4)
        result["on_time_frames"] = sum(s[1] <= tick(i % FRAMES + 1) for i, s in enumerate(samples))
        result["on_time_pct"] = round(result["on_time_frames"] * 100 / len(samples), 4)
        result["dispatch_p99_ms"] = round(percentile(sorted((s[0] - tick(i % FRAMES)) / 1e6
                                                           for i, s in enumerate(samples)), .99), 4)
    return result


def summarize(runs):
    return [measurements(runs, mode, on) for mode in MODES for on in (False, True)]


def metadata():
    return dict(experiment="av27", schema_version=34, video=VIDEO, frames=FRAMES, threshold=DEFAULT,
                model=MODEL.name, ep="cpu", threads=2, fps=FPS, strength=STRENGTH, rounds=ROUNDS,
                columns=COLUMNS)


def validate(data):
    require(all(data[k] == v for k, v in metadata().items()), "AV-27 metadata")
    for run, key in zip(data["runs"], schedule(), strict=True):
        require((run["trial"], run["mode"], run["enabled"]) == key and type(run["enabled"]) is bool,
                "unbalanced replay")
        require(len(run["samples"]) == FRAMES and all(type(run[k]) is int and run[k] > 0
                for k in ("rss_start", "rss_end")), "incomplete replay")
        previous = last_feed = 0
        for i, (sent, ready, ms, x, y, confidence, released) in enumerate(run["samples"]):
            require(type(sent) is type(ready) is int and previous <= sent < ready, "invalid clock")
            require(type(released) is int and last_feed <= released <= sent, "invalid feed order")
            require(released >= tick(i) if run["mode"] == "paced" else released == sent, "invalid release")
            last_feed = released
            require(all(type(v) in (int, float) and math.isfinite(v) for v in (ms, x, y, confidence))
                    and all(0 <= v <= 1 for v in (x, y, confidence)), "invalid optics")
            if run["enabled"]:
                require(0 < ms <= (ready - sent) / 1e6 + .001, "optics time")
            else:
                require((ms, x, y, confidence) == (0, .5, .5, 0), "disabled optics")
            previous = ready
    require(data["results"] == summarize(data["runs"]), "derived metrics")


if __name__ == "__main__":
    # Warm the file cache and provider before timing. Retain every measured first frame.
    for on in (False, True):
        with tempfile.TemporaryDirectory(dir=ROOT) as temp, engine(Path(temp), 0) as warm:
            warm.configure_optics(on, STRENGTH)
            start(warm)
            for index in range(12):
                require(warm.step() == RT_RC_OK and warm.poll_latest_view().frame_index == index, "warmup")
    target = ROOT / "experiments" / datetime.now(timezone.utc).strftime("av27_%Y%m%dT%H%M%S%fZ.json")
    checkpoint = target.with_suffix(".partial")
    runs = []
    with checkpoint.open("x", encoding="utf-8") as log:
        for args in schedule():
            run = replay(*args)
            runs.append(run)
            print(json.dumps(run, separators=(",", ":"), allow_nan=False), file=log, flush=True)
            print(*args, round(FRAMES * 1e9 / run["samples"][-1][1], 2), "fps", flush=True)
    data = dict(metadata(), runs=runs, results=summarize(runs))
    validate(data)
    with target.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(data, output, separators=(",", ":"), allow_nan=False)
        output.write("\n")
    checkpoint.unlink()
    print(target.name, data["results"])
