"""AV-32. Native four-video replay and paired, local edge degradation on 102.mp4."""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import fmean, median, pvariance
import sys
import tempfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.cpp_bridge import RT_RC_ENDED, RT_RC_OK
from experiments.benchmark_av26 import DEFAULT, MODEL, VIDEO_DIR, engine
from experiments.benchmark_av29 import CAMERA
from experiments.run_ablation import TEST_FRAMES
from experiments.validate_av23 import require

VIDEO = "102.mp4"
W, H = 560, 480
COLUMNS = ["frame", "track", "x", "y", "score", "half_mm", "tier", "diameter_mm", "ns", "frozen"]
META = dict(experiment="av32", schema_version=39, model=MODEL.name, threshold=DEFAULT,
            size=[W, H], fps=25, ep="cpu", threads=2, detect_interval=1, intrinsics=list(CAMERA),
            columns=COLUMNS, control="P23 base R vs same-track feedback, next observation",
            injection="102.mp4: original paired contour, sigma 5 px, 13 px half band, alternating side shadow, FFV1")


def replay(directory, source, count, adaptive, contours=None):
    samples = []
    with engine(directory, 0) as core:
        core.configure_camera_intrinsics(*CAMERA)
        core.configure_boundary_adaptation(adaptive)
        core.configure_stage2(latency_target_ms=5000)
        core.configure_watchdog(5000)
        core.update_runtime_config(conf_threshold=DEFAULT)
        core.start(source)
        for i in range(count):
            require(core.step() == RT_RC_OK and core.poll_latest_view().frame_index == i, "frame gap")
            t, h = core.telemetry(), core.health()
            require(h["schema_version"] == 40 and t.pts_us == 40000 * i and t.boundary_reserved == 0, "clock or ABI")
            require(not (t.bypass_active or t.frame_infer_skipped or t.governor_level), "degraded replay")
            require(all(math.isclose(h[k], v, abs_tol=1e-6) for k, v in core.av32_telemetry().items()), "health")
            track = next((a for a in core.tracks() if a.id == t.primary_track_id and a.observed), None)
            center = [(track.x1 + track.x2) / 2, (track.y1 + track.y2) / 2] if track else [None, None]
            samples.append([i, t.primary_track_id, *center, t.boundary_uncertainty_score,
                            t.contour_uncertainty_mm, t.size_risk_tier, t.lesion_diameter_mm,
                            h["boundary_estimator_ns"], t.tool_interaction_active])
            if contours is not None:
                contours.append(t.contour if t.boundary_uncertainty_score >= 0 and
                                t.primary_track_id == t.mask_track_id and not t.tool_interaction_active else [])
        require(core.step() == RT_RC_ENDED and core.poll_latest_view() is None, "EOF")
    return samples


def inject(path, contours):
    cap = cv2.VideoCapture(str(VIDEO_DIR / VIDEO))
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 25, (W, H))
    try:
        require(cap.isOpened() and out.isOpened(), "FFV1 or input unavailable")
        for i, contour in enumerate(contours):
            ok, frame = cap.read()
            require(ok and frame.shape == (H, W, 3), "source")
            if contour:
                points = np.rint(np.array(contour) * [W, H]).astype(np.int32)
                ring = np.zeros((H, W), np.uint8)
                cv2.polylines(ring, [points], True, 255, 26)
                alpha = cv2.GaussianBlur(ring, (0, 0), 3).astype(np.float32) / 255
                soft = cv2.GaussianBlur(frame, (0, 0), 5).astype(np.float32)
                # Vary only the edge neighborhood. The detector gets no synthetic box coordinates.
                cx = points[:, 0].mean()
                side = np.tanh((np.arange(W, dtype=np.float32) - cx) / 8)
                factor = .69 + (.23 if i % 2 else -.23) * side
                frame = np.rint(frame + alpha[:, :, None] * (soft * factor[None, :, None] - frame)).astype(np.uint8)
            out.write(frame)
    finally:
        cap.release()
        out.release()


def quantile(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1]


def summary(frames, video):
    scores = [r[4] for r in frames if r[4] >= 0]
    mm = [r[5] for r in frames if r[5] >= 0]
    ns = [r[8] for r in frames]
    stats = dict(variant="adaptive", scope="aggregate" if video == "all_4" else "video",
                 video=video, frames_captured=len(frames), boundary_valid_frames=len(scores),
                 size_valid_frames=len(mm), boundary_estimator_us=round(fmean(ns) / 1000, 4),
                 boundary_estimator_p95_us=round(quantile(ns, .95) / 1000, 4),
                 boundary_frozen_frames=sum(r[9] for r in frames))
    for tier in range(4):
        stats[f"size_tier_{tier}_frames"] = sum(r[6] == tier for r in frames)
    if scores:
        stats.update(boundary_score_mean=round(fmean(scores), 6), boundary_score_p95=round(quantile(scores, .95), 6))
    if mm:
        stats.update(half_mm_p05=round(quantile(mm, .05), 6), half_mm_median=round(median(mm), 6),
                     half_mm_p95=round(quantile(mm, .95), 6))
    return stats


def paired(original, fixed, adaptive, contours):
    # Match the observed primary centers spatially, never equate IDs from different replays.
    def common(i):
        rows = [run[i] for run in (original, fixed, adaptive)]
        return (bool(contours[i]) and all(r[2] is not None and r[4] >= 0 and not r[9] for r in rows)
                and all(math.dist(r[2:4], rows[0][2:4]) <= 40 for r in rows[1:]))

    support = [i for i in range(len(original)) if common(i)]
    pairs = [i for i in support if i - 1 in support and all(run[i - 1][1] == run[i][1]
             for run in (original, fixed, adaptive))]
    require(len(pairs) >= 2, "insufficient matched transitions")
    results = []
    for name, run in (("clean", original), ("fixed", fixed), ("adaptive", adaptive)):
        jitter = math.sqrt(sum(pvariance(run[i][axis] - run[i - 1][axis] for i in pairs) for axis in (2, 3)))
        results.append(dict(variant=name, scope="injected", video=VIDEO, frames_captured=len(run),
                            injected_frames=sum(map(bool, contours)), boundary_valid_frames=len(support),
                            boundary_pairs=len(pairs), center_jitter_px=round(jitter, 6),
                            boundary_score_mean=round(fmean(run[i][4] for i in support), 6),
                            half_mm_median=round(median(run[i][5] for i in support), 6)))
    require(results[1]["center_jitter_px"] > 0, "zero baseline")
    results[2]["jitter_suppression_pct"] = round(
        100 * (1 - results[2]["center_jitter_px"] / results[1]["center_jitter_px"]), 4)
    return results


def summarize(data):
    raw = data["original"]
    frames = [r for v in TEST_FRAMES for r in raw[v]]
    return [summary(raw[v], v) for v in TEST_FRAMES] + [summary(frames, "all_4")] + paired(
        raw[VIDEO], data["fixed"], data["adaptive"], data["contours"])


def validate(data):
    require(all(data[k] == v for k, v in META.items()), "metadata")
    raw = data["original"]
    require(list(raw) == list(TEST_FRAMES) and len(data["contours"]) == TEST_FRAMES[VIDEO], "sources")
    for name, rows in [*raw.items(), (VIDEO, data["fixed"]), (VIDEO, data["adaptive"])]:
        require(len(rows) == TEST_FRAMES[name], "frame count")
        for i, (idx, track, x, y, score, half, tier, d, ns, frozen) in enumerate(rows):
            require(idx == i and type(ns) is int and ns >= 0 and frozen in (0, 1), "frame or timing")
            require((x is None and y is None) or (track > 0 and 0 <= x <= W and 0 <= y <= H), "center")
            require(type(tier) is int and math.isfinite(d) and d >= 0, "diameter")
            if score == -1:
                require(half == -1 and tier == 0, "missing")
            else:
                require(track > 0 and 0 <= score <= 1 and math.isfinite(half) and half > 0 and d > 0
                        and tier == (1 if d < 5 else 2 if d < 10 else 3), "paired measurement")
        require(sum(r[8] for r in rows) > 0, "timer unavailable")
    for r, points in zip(raw[VIDEO], data["contours"], strict=True):
        require(bool(points) == (r[4] >= 0 and not r[9]) and (not points or 3 <= len(points) <= 24)
                and all(0 <= x <= 1 and 0 <= y <= 1 for x, y in points), "injection support")
    require(data["results"] == summarize(data), "derived metrics")


def main():
    cv2.setNumThreads(1)
    raw, contours = {}, []
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        for video, count in TEST_FRAMES.items():
            raw[video] = replay(directory, VIDEO_DIR / video, count, True, contours if video == VIDEO else None)
            print(summary(raw[video], video), flush=True)
        path = directory / "edge.avi"
        inject(path, contours)
        controls = {key: replay(directory, path, len(contours), key == "adaptive") for key in ("fixed", "adaptive")}
    data = dict(META, original=raw, contours=contours, **controls)
    data["results"] = summarize(data)
    validate(data)
    path = ROOT / "experiments" / datetime.now(timezone.utc).strftime("av32_%Y%m%dT%H%M%S%fZ.json")
    path.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(*data["results"][4:], path.name, sep="\n")


if __name__ == "__main__":
    main()
