"""Lightweight ByteTrack-style tracker and lesion geometry analyzer."""

from collections import deque

import numpy as np


DEFAULT_ROI = None
HIGH_CONF = 0.45
LOW_CONF = 0.15
MIN_IOU = 0.2
MAX_AGE = 15
MIN_HITS = 3
EMA_ALPHA = 0.3
TRAJECTORY_LENGTH = 30

_MIN_SIZE = 1.0
_STATE_DIM = 8
_INIT_COV = np.diag([100.0, 100.0, 400.0, 400.0, 25.0, 25.0, 25.0, 25.0])
_PROCESS_Q = np.array([9.0, 9.0, 16.0, 16.0, 4.0, 4.0, 4.0, 4.0], dtype=np.float64)
_MEASURE_COV = np.diag([4.0, 4.0, 16.0, 16.0])
_LOW_CONF_R = 4.0


def linear_sum_assignment(cost):
    """Minimum-cost assignment for a rectangular matrix (pure NumPy)."""
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError("cost must be a 2D array")
    n_rows, n_cols = cost.shape
    if n_rows == 0 or n_cols == 0:
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    transposed = n_rows > n_cols
    if transposed:
        cost = cost.T
        n_rows, n_cols = n_cols, n_rows

    inf = np.inf
    u = np.zeros(n_rows + 1, dtype=np.float64)
    v = np.zeros(n_cols + 1, dtype=np.float64)
    # p[j] is the 1-based row matched to column j; 0 means free column.
    p = np.zeros(n_cols + 1, dtype=int)
    way = np.zeros(n_cols + 1, dtype=int)
    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = np.full(n_cols + 1, inf, dtype=np.float64)
        used = np.zeros(n_cols + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            row = cost[i0 - 1]
            delta = inf
            j1 = 0
            for j in range(1, n_cols + 1):
                if used[j]:
                    continue
                cur = row[j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                elif j > 0:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    col_for_row = np.full(n_rows, -1, dtype=int)
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            col_for_row[p[j] - 1] = j - 1
    rows = np.flatnonzero(col_for_row >= 0)
    cols = col_for_row[rows]
    if transposed:
        order = np.argsort(cols)
        return cols[order], rows[order]
    return rows, cols


def box_iou(box_a, box_b):
    """IoU between two xyxy boxes."""
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(
        0.0, float(box_a[3]) - float(box_a[1])
    )
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(
        0.0, float(box_b[3]) - float(box_b[1])
    )
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _iou_matrix(boxes_a, boxes_b):
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(xx2 - xx1, 0.0, None) * np.clip(yy2 - yy1, 0.0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(
        a[:, 3] - a[:, 1], 0.0, None
    )
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(
        b[:, 3] - b[:, 1], 0.0, None
    )
    union = area_a[:, None] + area_b[None, :] - inter
    iou = np.zeros_like(inter)
    valid = union > 0.0
    iou[valid] = inter[valid] / union[valid]
    return iou


def _init_state(box):
    x1, y1, x2, y2 = (float(v) for v in box)
    width = max(x2 - x1, _MIN_SIZE)
    height = max(y2 - y1, _MIN_SIZE)
    return np.array(
        [(x1 + x2) / 2.0, (y1 + y2) / 2.0, width, height, 0.0, 0.0, 0.0, 0.0],
        dtype=np.float64,
    )


def _predict(state, cov, frame_gap):
    dt = float(max(1, int(frame_gap)))
    transition = np.eye(_STATE_DIM, dtype=np.float64)
    transition[0, 4] = dt
    transition[1, 5] = dt
    transition[2, 6] = dt
    transition[3, 7] = dt
    state = transition @ state
    state[2] = max(float(state[2]), _MIN_SIZE)
    state[3] = max(float(state[3]), _MIN_SIZE)
    cov = transition @ cov @ transition.T + np.diag(_PROCESS_Q * dt)
    return state, cov


def _update(state, cov, box, low_conf):
    x1, y1, x2, y2 = (float(v) for v in box)
    measurement = np.array(
        [
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0,
            max(x2 - x1, _MIN_SIZE),
            max(y2 - y1, _MIN_SIZE),
        ],
        dtype=np.float64,
    )
    h_matrix = np.zeros((4, _STATE_DIM), dtype=np.float64)
    h_matrix[:4, :4] = np.eye(4)
    r_matrix = _MEASURE_COV.copy()
    if low_conf:
        r_matrix = r_matrix * _LOW_CONF_R
    residual = measurement - h_matrix @ state
    innovation = h_matrix @ cov @ h_matrix.T + r_matrix
    gain = cov @ h_matrix.T @ np.linalg.inv(innovation)
    state = state + gain @ residual
    state[2] = max(float(state[2]), _MIN_SIZE)
    state[3] = max(float(state[3]), _MIN_SIZE)
    cov = (np.eye(_STATE_DIM) - gain @ h_matrix) @ cov
    cov = 0.5 * (cov + cov.T)
    return state, cov


def _state_to_box(state, width, height):
    center_x, center_y = float(state[0]), float(state[1])
    box_w = max(float(state[2]), _MIN_SIZE)
    box_h = max(float(state[3]), _MIN_SIZE)
    x1 = min(max(center_x - box_w / 2.0, 0.0), float(width))
    y1 = min(max(center_y - box_h / 2.0, 0.0), float(height))
    x2 = min(max(center_x + box_w / 2.0, 0.0), float(width))
    y2 = min(max(center_y + box_h / 2.0, 0.0), float(height))
    return np.array([x1, y1, max(x2, x1), max(y2, y1)], dtype=np.float64)


class PolypTrackerAnalyzer:
    """ByteTrack dual-stage tracker with trajectory and normalized area output."""

    def __init__(
        self,
        roi_box=None,
        fps=25.0,
        high_conf=HIGH_CONF,
        low_conf=LOW_CONF,
        min_iou=MIN_IOU,
        max_age=MAX_AGE,
        min_hits=MIN_HITS,
        ema_alpha=EMA_ALPHA,
        trajectory_length=TRAJECTORY_LENGTH,
    ):
        if fps <= 0:
            raise ValueError("fps must be positive")
        if roi_box is not None:
            x1, y1, x2, y2 = (float(v) for v in roi_box)
            if x2 <= x1 or y2 <= y1:
                raise ValueError("roi_box must have positive area")
            roi_box = (x1, y1, x2, y2)
        self.roi_box = roi_box
        self.roi_area = (
            (roi_box[2] - roi_box[0]) * (roi_box[3] - roi_box[1])
            if roi_box is not None
            else 0.0
        )
        self.fps = float(fps)
        self.high_conf = float(high_conf)
        self.low_conf = float(low_conf)
        self.min_iou = float(min_iou)
        self.max_age = int(max_age)
        self.min_hits = int(min_hits)
        self.ema_alpha = float(ema_alpha)
        self.trajectory_length = int(trajectory_length)
        self.tracks = []
        self.confirmed_tracks = 0
        self.id_switches = 0
        self._next_id = 1
        self._last_frame_index = None
        self._primary_id = None
        self._last_nonempty_primary_id = None

    def update(self, detections, frame_index, width, height):
        frame_index = int(frame_index)
        width = float(width)
        height = float(height)
        if width <= 0 or height <= 0:
            raise ValueError("frame size must be positive")
        if self.roi_box is None:
            self.roi_box = (0.0, 0.0, width, height)
            self.roi_area = width * height

        if self._last_frame_index is None:
            frame_gap = 1
        else:
            frame_gap = max(1, frame_index - self._last_frame_index)

        det = self._normalize_detections(detections, width, height)
        high = det[det[:, 4] >= self.high_conf] if len(det) else det
        low = (
            det[(det[:, 4] >= self.low_conf) & (det[:, 4] < self.high_conf)]
            if len(det)
            else det
        )

        for track in self.tracks:
            track["state"], track["cov"] = _predict(
                track["state"], track["cov"], frame_gap
            )
            track["box"] = _state_to_box(track["state"], width, height)
            track["predicted_box"] = track["box"].copy()
            track["observed"] = False
            track["low_conf"] = False

        matched_ids = set()
        matched_high = set()
        for track, det_index, _ in self._associate(self.tracks, high):
            self._apply_observation(
                track,
                high[det_index],
                frame_index,
                low_conf=False,
                width=width,
                height=height,
            )
            matched_ids.add(track["id"])
            matched_high.add(det_index)

        remaining = [
            track
            for track in self.tracks
            if track["id"] not in matched_ids and track["confirmed"]
        ]
        matched_low = set()
        for track, det_index, _ in self._associate(remaining, low):
            self._apply_observation(
                track,
                low[det_index],
                frame_index,
                low_conf=True,
                width=width,
                height=height,
            )
            matched_ids.add(track["id"])
            matched_low.add(det_index)

        survivors = []
        for track in self.tracks:
            if track["id"] in matched_ids:
                survivors.append(track)
                continue
            if not track["confirmed"]:
                continue
            track["missed"] += frame_gap
            if track["missed"] > self.max_age:
                continue
            track["box"] = _state_to_box(track["state"], width, height)
            survivors.append(track)
        self.tracks = survivors

        for det_index in range(len(high)):
            if det_index in matched_high:
                continue
            self._create_track(high[det_index], frame_index, width=width, height=height)

        for track in self.tracks:
            if not track["confirmed"] and track["hits"] >= self.min_hits:
                track["confirmed"] = True
                self.confirmed_tracks += 1

        confirmed_alive = [track for track in self.tracks if track["confirmed"]]
        primary = None
        if self._primary_id is not None:
            for track in confirmed_alive:
                if track["id"] == self._primary_id:
                    primary = track
                    break
        if primary is None and confirmed_alive:
            primary = max(
                confirmed_alive,
                key=lambda track: (track["smooth_area"], -track["id"]),
            )
        primary_id = primary["id"] if primary is not None else None
        if (
            primary_id is not None
            and self._last_nonempty_primary_id is not None
            and primary_id != self._last_nonempty_primary_id
        ):
            self.id_switches += 1
        if primary_id is not None:
            self._last_nonempty_primary_id = primary_id
        self._primary_id = primary_id

        snapshot = self._snapshot(primary, frame_index, frame_gap)
        self._last_frame_index = frame_index
        return snapshot

    def _normalize_detections(self, detections, width, height):
        if detections is None:
            return np.zeros((0, 5), dtype=np.float64)
        det = np.asarray(detections, dtype=np.float64)
        if det.size == 0:
            return np.zeros((0, 5), dtype=np.float64)
        if det.ndim == 1:
            det = det.reshape(1, -1)
        if det.ndim != 2 or det.shape[1] < 5:
            raise ValueError(
                "detections must have shape (N, 5) as x1, y1, x2, y2, confidence"
            )
        det = det[:, :5].copy()
        valid = np.isfinite(det).all(axis=1)
        det = det[valid]
        det[:, 0] = np.clip(det[:, 0], 0.0, width)
        det[:, 1] = np.clip(det[:, 1], 0.0, height)
        det[:, 2] = np.clip(det[:, 2], 0.0, width)
        det[:, 3] = np.clip(det[:, 3], 0.0, height)
        keep = (det[:, 2] > det[:, 0]) & (det[:, 3] > det[:, 1])
        return det[keep]

    def _associate(self, tracks, detections):
        if not tracks or len(detections) == 0:
            return []
        track_boxes = np.asarray([track["box"] for track in tracks], dtype=np.float64)
        ious = _iou_matrix(track_boxes, detections[:, :4])
        valid = ious >= self.min_iou
        cost = 1.0 - ious
        cost[~valid] = 1.0e6
        rows, cols = linear_sum_assignment(cost)
        pairs = []
        for row, col in zip(rows, cols):
            row = int(row)
            col = int(col)
            if not valid[row, col]:
                continue
            pairs.append((tracks[row], col, float(ious[row, col])))
        return pairs

    def _normalized_area(self, box):
        roi_box = self.roi_box
        if roi_box is None:
            x1, y1, x2, y2 = (float(v) for v in box)
        else:
            x1 = max(float(box[0]), roi_box[0])
            y1 = max(float(box[1]), roi_box[1])
            x2 = min(float(box[2]), roi_box[2])
            y2 = min(float(box[3]), roi_box[3])
        width = max(0.0, x2 - x1)
        height = max(0.0, y2 - y1)
        if self.roi_area <= 0.0:
            return 0.0
        return float(min(100.0, width * height / self.roi_area * 100.0))

    def _create_track(self, detection, frame_index, width, height):
        box = detection[:4]
        state = _init_state(box)
        track_box = _state_to_box(state, width, height)
        area = self._normalized_area(box)
        center = (
            (track_box[0] + track_box[2]) / 2.0,
            (track_box[1] + track_box[3]) / 2.0,
        )
        track = {
            "id": self._next_id,
            "state": state,
            "cov": _INIT_COV.copy(),
            "box": track_box,
            "predicted_box": track_box.copy(),
            "hits": 1,
            "missed": 0,
            "confirmed": self.min_hits <= 1,
            "conf": float(detection[4]),
            "observed": True,
            "low_conf": False,
            "start_frame": frame_index,
            "last_observed_frame": frame_index,
            "trajectory": deque([center], maxlen=self.trajectory_length),
            "raw_area": area,
            "smooth_area": area,
        }
        if track["confirmed"]:
            self.confirmed_tracks += 1
        self._next_id += 1
        self.tracks.append(track)
        return track

    def _apply_observation(
        self, track, detection, frame_index, low_conf, width, height
    ):
        box = detection[:4]
        track["state"], track["cov"] = _update(
            track["state"], track["cov"], box, low_conf
        )
        track["box"] = _state_to_box(track["state"], width, height)
        track["hits"] += 1
        track["missed"] = 0
        track["conf"] = float(detection[4])
        track["observed"] = True
        track["low_conf"] = bool(low_conf)
        track["last_observed_frame"] = frame_index

        raw_area = self._normalized_area(box)
        track["raw_area"] = raw_area
        previous = track["smooth_area"]
        if previous is None:
            track["smooth_area"] = raw_area
        else:
            track["smooth_area"] = (
                self.ema_alpha * raw_area + (1.0 - self.ema_alpha) * previous
            )

        center = (
            (track["box"][0] + track["box"][2]) / 2.0,
            (track["box"][1] + track["box"][3]) / 2.0,
        )
        track["trajectory"].append(center)

    def _duration(self, track, current_frame):
        return max(0, int(current_frame) - int(track["start_frame"])) / self.fps

    def _snapshot(self, primary, current_frame, frame_gap):
        track_views = []
        for track in self.tracks:
            if not track["confirmed"]:
                continue
            box = track["box"]
            track_views.append(
                {
                    "id": int(track["id"]),
                    "box": (
                        float(box[0]),
                        float(box[1]),
                        float(box[2]),
                        float(box[3]),
                    ),
                    "predicted_bbox": (
                        float(track["predicted_box"][0]),
                        float(track["predicted_box"][1]),
                        float(track["predicted_box"][2]),
                        float(track["predicted_box"][3]),
                    ),
                    "conf": float(track["conf"]),
                    "observed": bool(track["observed"]),
                    "low_conf": bool(track["low_conf"]),
                    "missed": int(track["missed"]),
                    "duration_sec": float(self._duration(track, current_frame)),
                    "norm_area_pct": float(track["smooth_area"]),
                    "raw_area_pct": float(track["raw_area"]),
                    "is_primary": primary is not None and track["id"] == primary["id"],
                    "trajectory": tuple(
                        (float(point[0]), float(point[1]))
                        for point in track["trajectory"]
                    ),
                }
            )
        return {
            "frame_index": int(current_frame),
            "tracks": tuple(track_views),
            "active_tracks": len(track_views),
            "confirmed_tracks": int(self.confirmed_tracks),
            "primary_track_id": int(primary["id"]) if primary is not None else None,
            "primary_track_measured": bool(primary["observed"])
            if primary is not None
            else False,
            "primary_low_conf": bool(primary["low_conf"])
            if primary is not None
            else False,
            "primary_norm_area_pct": float(primary["smooth_area"])
            if primary is not None
            else None,
            "primary_track_duration_sec": float(self._duration(primary, current_frame))
            if primary is not None
            else None,
            "id_switches": int(self.id_switches),
            "frame_gap": int(frame_gap),
            "roi_box": tuple(float(v) for v in self.roi_box)
            if self.roi_box is not None
            else None,
        }
