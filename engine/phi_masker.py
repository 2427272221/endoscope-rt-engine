"""BGR ingress for the Python-only pipeline and the independent FIFO feed."""
from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=8)
def _exterior(h, w):
    y, x = np.ogrid[:h // 3, :w // 3]
    dx = (w - 1) // 2 - .5 - x
    dy = np.maximum(0., (h - 1) // 2 - .5 - y)
    return dx**2 + dy**2 > (min(w, h) * .5)**2


def mask_phi(frame, mode="auto"):
    if mode == "off":
        return 0
    if mode not in ("auto", "corners"):
        raise ValueError("invalid PHI mode")
    exterior = _exterior(*frame.shape[:2])
    h, w = exterior.shape
    if not exterior.any():
        return 0
    count = 0
    for sy in (1, -1):
        for sx in (1, -1):
            roi = frame[::sy, ::sx][:h, :w]
            if mode == "auto":
                hits = 0
                for a, b, valid in (
                    (roi[:, 1:], roi[:, :-1], exterior[:, 1:]),
                    (roi[1:], roi[:-1], exterior[1:]),
                ):
                    if a.size:
                        hits += np.count_nonzero((cv2.absdiff(a, b) >= 64) & valid[..., None])
                    if hits >= 6:
                        break
                if hits < 6:
                    continue
            level = int(roi[::8, ::8, 1][exterior[::8, ::8]].mean()) & 0xe0
            roi[exterior] = level
            count += 1
    return count
