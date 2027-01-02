"""AV-31 同帧配对。原生算子和 Frangi，Python 负责注入、逐帧比对和归档。"""
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import fmean
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_ablation import TEST_FRAMES
from experiments.validate_av23 import require

PROBE = ROOT / "cpp_engine/build/av31_probe.exe"
W, H = 560, 480
VIDEO = "102.mp4"
NATURAL = ["frame", "pixels", "ms", "vdi_off", "vdi_on"]
INJECTED = NATURAL + [
    "injected_pixels", "band_pixels", "sse_off", "sse_on", "sse_full_on",
    "frangi_false_off", "frangi_false_on", "lk_valid", "lk_outliers_off", "lk_outliers_on",
]
META = dict(experiment="av31", schema_version=38, size=[W, H], fps=25, cpu="AVX2", threads=1,
            roi="inscribed circle", threshold=0.20, band_px=6, lk_limit_px=3,
            injection="moving ellipses v1", video=VIDEO, columns=NATURAL, injection_columns=INJECTED)


def inject(bgr, index):
    """固定轨迹的三种椭圆，白色核心及两层混合晕圈，不对视频重新编码。"""
    mask = np.zeros((H, W), np.uint8)
    for j, (x, y, a, b) in enumerate(((186, 192, 15, 7), (345, 165, 9, 5), (285, 340, 6, 3))):
        t = 0.145 * index + j * 2.1
        center = (x + round(43 * math.sin(t)), y + round(29 * math.cos(1.3 * t)))
        cv2.ellipse(mask, center, (a, b), 45 * math.cos(t), 0, 360, 255, -1)
    output = bgr.copy()
    white = np.array([248, 252, 255])
    support = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    for zone, alpha in ((support, .54), (cv2.dilate(mask, None), .8), (mask, 1.0)):
        select = zone != 0
        output[select] = np.rint(bgr[select] * (1 - alpha) + white * alpha).astype(np.uint8)
    return output, support


def probe(proc, frame, images):
    proc.stdin.write(bytes([images]))
    proc.stdin.write(frame.tobytes())
    proc.stdin.flush()
    pixels, ms, off, on, simd = proc.stdout.readline().split()
    require(simd == b"1", "AVX2 required for this archive")
    row = [int(pixels), float(ms), float(off), float(on)]
    if not images:
        return row, None, None, None

    def read(channels):
        return np.frombuffer(proc.stdout.read(W * H * channels), np.uint8).reshape(H, W, channels).squeeze()

    return row, read(1), read(1), read(3)


def flow_errors(previous, current):
    # 以未注入序列上的 LK 作为参考，同一组点跟踪失败或偏差超过 3 px 均计为离群。
    if previous is None:
        return [0, 0, 0]
    points = cv2.goodFeaturesToTrack(previous[0], 100, .005, 3, mask=previous[3])
    if points is None:
        return [0, 0, 0]
    tracks = [cv2.calcOpticalFlowPyrLK(a, b, points, None, winSize=(15, 15), maxLevel=2)
              for a, b in zip(previous[:3], current[:3], strict=True)]
    ref, valid, _ = tracks[0]
    valid = valid.ravel().astype(bool)
    counts = [int(valid.sum())]
    for coords, ok, _ in tracks[1:]:
        errors = np.linalg.norm((coords - ref).reshape(-1, 2), axis=1)
        counts.append(int(np.count_nonzero(valid & ((ok.ravel() == 0) | ~(errors <= 3)))))
    return counts


def replay(proc, video, count, injected):
    source = cv2.VideoCapture(str(ROOT / "data/test_videos" / video))
    samples, previous = [], None
    try:
        require(source.isOpened() and source.get(cv2.CAP_PROP_FPS) == 25, "source format")
        for i in range(count):
            ok, bgr = source.read()
            require(ok and bgr.shape == (H, W, 3), "source dimensions or EOF")
            original, reference, _, _ = probe(proc, bgr, video == VIDEO)
            samples.append([i, *original])
            if video != VIDEO:
                continue
            raw, mask = inject(bgr, i)
            row, before, after, restored = probe(proc, raw, True)
            band = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
            candidate = (band != 0) & (reference == 0)
            errors = [int(round(cv2.norm(bgr, image, cv2.NORM_L2SQR, mask))) for image in (raw, restored)]
            full = int(round(cv2.norm(bgr, restored, cv2.NORM_L2SQR)))
            false = [int(np.count_nonzero(candidate & (image != 0))) for image in (before, after)]
            current = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (bgr, raw, restored)] + [band]
            injected.append([i, *row, cv2.countNonZero(mask), cv2.countNonZero(band), *errors, full,
                             *false, *flow_errors(previous, current)])
            previous = current
        require(not source.read()[0], "unexpected extra frame")
    finally:
        source.release()
    return samples


def psnr(sse, pixels):
    return round(10 * math.log10(255 ** 2 * 3 * pixels / sse), 5)


def summary(runs, injected):
    def measure(name, groups, enabled):
        column = 3 + enabled
        rows = [s for group in groups for s in group]
        cost = sorted(s[2] if enabled else 0 for s in rows)
        change = [abs(a[column] - b[column]) for g in groups for a, b in zip(g, g[1:])]
        n = len(rows)
        pixels = sum(r[1] for r in rows) if enabled else 0
        return dict(video=name, variant="restore_on" if enabled else "restore_off", frames_captured=n,
                    specular_restored_pixels=pixels, restored_px_per_frame=round(pixels / n, 4),
                    specular_restore_ms=round(fmean(cost), 6),
                    specular_restore_p95_ms=round(cost[math.ceil(n * .95) - 1], 6),
                    vdi_fov_mean=round(fmean(s[column] for s in rows), 8),
                    vdi_adjacent_pairs=len(change), vdi_fov_abs_delta=round(fmean(change), 8))

    results = []
    for enabled in (False, True):
        r = measure(VIDEO, [injected], enabled)
        sse = sum(s[7 + enabled] for s in injected)
        full = sum(s[9] for s in injected) if enabled else sse
        r.update(scope="injected", highlight_psnr_db=psnr(sse, sum(s[5] for s in injected)),
                 frame_psnr_db=psnr(full, W * H * len(injected)),
                 frangi_false_pixels=sum(s[10 + enabled] for s in injected),
                 lk_valid=sum(s[12] for s in injected), lk_outliers=sum(s[13 + enabled] for s in injected))
        results.append(r)
    for video in [*TEST_FRAMES, "all_4"]:
        groups = list(runs.values()) if video == "all_4" else [runs[video]]
        for enabled in (False, True):
            results.append(dict(measure(video, groups, enabled), scope="aggregate" if len(groups) > 1 else "video"))
    return results


def validate(data):
    require(all(data.get(k) == v for k, v in META.items()), "AV-31 metadata")
    runs, injected = data["runs"], data["injected"]
    require(list(runs) == list(TEST_FRAMES), "video order")
    for name, group in [*runs.items(), (VIDEO, injected)]:
        synthetic = group is injected
        require(len(group) == TEST_FRAMES[name], "frame count")
        for i, s in enumerate(group):
            require(len(s) == len(INJECTED if synthetic else NATURAL) and s[0] == i, "frame order")
            require(all(type(v) in (float, int) and math.isfinite(v) and v >= 0 for v in s), "numeric samples")
            require(type(s[1]) is int and s[1] <= W * H and s[2] > 0 and max(s[3:5]) <= 1, "native values")
            if not s[1]:
                require(s[3] == s[4], "unchanged VDI")
            if synthetic:
                require(all(type(v) is int for v in s[5:]) and 0 < s[5] <= s[6] <= W * H and
                        0 < s[7] <= s[5] * 3 * 255 ** 2 and 0 < s[8] <= s[9] <= W * H * 3 * 255 ** 2 and
                        max(s[10:12]) <= s[6] and max(s[13:15]) <= s[12] <= (100 if i else 0),
                        "injection statistics")
    require(data["results"] == summary(runs, injected), "AV-31 summary mismatch")


def main():
    cv2.setNumThreads(1)
    injected = []
    with subprocess.Popen([str(PROBE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            runs = {v: replay(proc, v, n, injected) for v, n in TEST_FRAMES.items()}
            proc.stdin.close()
            require(proc.wait(timeout=10) == 0, "native probe failed")
        finally:
            if proc.poll() is None:
                proc.kill()
    data = dict(META, runs=runs, injected=injected, results=summary(runs, injected))
    validate(data)
    path = ROOT / "experiments" / datetime.now(timezone.utc).strftime("av31_%Y%m%dT%H%M%S%fZ.json")
    path.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False) + "\n", encoding="utf-8")
    print(path.name)
    for row in data["results"]:
        print(row)


if __name__ == "__main__":
    main()
