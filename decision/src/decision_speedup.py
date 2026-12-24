"""decision_speedup.py -- faster, output-identical replacements for decision-step hot spots (27 Nov 2026).

NEW CODE (path_v2). Nothing inherited or protected is edited. apply(layer) swaps the class of the layer's existing
PerceptionMonitor instance for FastPerceptionMonitor, a subclass that overrides four scoring methods only.

Why the results are identical (checked frame by frame by analysis/speed_harness.py --mode check --fast):
  * The masks are 0/1 uint8. Every original call builds (da > 0).astype(uint8) and then .sum() / .mean() over it.
    The fast versions build the boolean mask once per frame, view it as uint8 (no copy) for OpenCV, and count with
    np.count_nonzero. The counts are the same integers, so every float derived from them is bit-identical
    (a mean of 0/1 values is count / size; both are exact in float64 for these sizes).
  * Same OpenCV calls with the same inputs and parameters (connectedComponentsWithStats, dilate).
  * occlusion_ratio fills the same boxes into the same mask; only the final mean is computed as count / size.
Laptop profile (V6, road.mp4 frames 0-1199): perception monitor 2.46 ms/frame before.
"""
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from perception_state import PerceptionMonitor, _band_score       # inherited, unmodified


class FastPerceptionMonitor(PerceptionMonitor):
    """Same scores as PerceptionMonitor; the per-frame binary DA mask is computed once and counts use
    count_nonzero instead of astype + sum/mean."""

    def _bin(self, da: np.ndarray):
        c = self.__dict__.get("_fast_cache")
        if c is None or c[0] is not da:
            b = da > 0
            c = (da, b, b.view(np.uint8), int(np.count_nonzero(b)))
            self._fast_cache = c
        return c[1], c[2], c[3]

    def occlusion_ratio(self, shape: Tuple[int, int], detections: Optional[List[dict]]) -> float:
        cfg = self.config
        h, w = shape
        if not detections:
            return 0.0
        top = int(h * cfg.occlusion_region_top)
        cover = np.zeros((h, w), dtype=np.uint8)
        for det in detections:
            if det.get("confidence", 0.0) < cfg.occlusion_conf_min:
                continue
            x1 = int(np.clip(det["x1"], 0, w - 1))
            y1 = int(np.clip(det["y1"], 0, h - 1))
            x2 = int(np.clip(det["x2"], 0, w - 1))
            y2 = int(np.clip(det["y2"], 0, h - 1))
            cover[y1:y2 + 1, x1:x2 + 1] = 1
        sub = cover[top:]
        return float(np.count_nonzero(sub) / sub.size) if sub.size else float(sub.mean())

    def update(self, da_mask, ll_mask=None, detections=None, confidence=None):
        da = np.asarray(da_mask)
        if da.ndim == 2:
            self._bin(da)                     # prime the cache for this frame's mask
        try:
            return super().update(da_mask, ll_mask, detections, confidence)
        finally:
            self._fast_cache = None           # never carry a mask reference to the next frame

    def _geometry(self, da: np.ndarray, result) -> float:
        cfg = self.config
        h, w = da.shape
        _, binary, total = self._bin(da)
        result.area_ratio = total / float(h * w)
        if total == 0:
            result.fragment_ratio = 0.0
            result.bottom_contact = 0.0
            return 0.0
        area_score = _band_score(result.area_ratio, cfg.area_ratio_min, cfg.area_ratio_max, cfg.area_ratio_soft)
        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        if n_labels > 1:
            largest = int(stats[1:, cv2.CC_STAT_AREA].max())
            result.fragment_ratio = largest / float(total)
        else:
            result.fragment_ratio = 0.0
        frag_score = _band_score(result.fragment_ratio, cfg.min_fragment_ratio, 1.0, 0.30)
        band = binary[max(0, h - cfg.bottom_band_px):]
        result.bottom_contact = float(np.count_nonzero(band) / band.size) if band.size else 0.0
        contact_score = min(1.0, result.bottom_contact / max(cfg.min_bottom_contact, 1e-9))
        if result.occluded:
            return float(frag_score)
        return float(np.mean([area_score, frag_score, contact_score]))

    def _temporal(self, da: np.ndarray, result) -> float:
        cfg = self.config
        h, _ = da.shape
        b, _, total = self._bin(da)
        area = float(total)
        band = b[max(0, h - cfg.bottom_band_px):]
        cols = np.nonzero(band.any(axis=0))[0]
        centroid = float(cols.mean()) if len(cols) else None
        if self._prev_area is None:
            result.notes = "first frame, temporal score assumed"
            self._prev_area, self._prev_centroid = area, centroid
            return 1.0
        denom = max(self._prev_area, 1.0)
        result.area_change = abs(area - self._prev_area) / denom
        area_score = math.exp(-result.area_change / cfg.area_change_tolerance)
        if centroid is None or self._prev_centroid is None:
            centroid_score = 0.0 if centroid is None else 1.0
            result.centroid_shift_px = float("nan")
        else:
            result.centroid_shift_px = abs(centroid - self._prev_centroid)
            centroid_score = math.exp(-result.centroid_shift_px / cfg.centroid_shift_tolerance_px)
        self._prev_area = area
        if centroid is not None:
            self._prev_centroid = centroid
        return float(np.mean([area_score, centroid_score]))

    def _cross_modal(self, da: np.ndarray, ll, detections) -> float:
        cfg = self.config
        scores = []
        lane = None if ll is None else (ll > 0)
        n_lane = 0 if lane is None else int(np.count_nonzero(lane))
        if n_lane > 0:
            _, binary, _ = self._bin(da)
            k = np.ones((cfg.lane_proximity_px, cfg.lane_proximity_px), np.uint8)
            near_road = cv2.dilate(binary, k) > 0
            agreement = float(np.count_nonzero(lane & near_road)) / float(n_lane)
            scores.append(min(1.0, agreement))
        else:
            scores.append(cfg.no_lane_score)
        if detections and len(detections) >= cfg.min_detections_for_cross:
            h, w = da.shape
            on_road = 0
            for det in detections:
                u = int(np.clip((det["x1"] + det["x2"]) // 2, 0, w - 1))
                v = int(np.clip(det["y2"] - 2, 0, h - 1))
                on_road += int(da[v, u] > 0)
            scores.append(on_road / float(len(detections)))
        return float(np.mean(scores))


def apply(layer):
    """Swap the hot-spot classes on an already constructed decision layer (any V2..V6). Returns what was swapped."""
    done = []
    if type(layer.perception) is PerceptionMonitor:
        layer.perception.__class__ = FastPerceptionMonitor
        done.append("perception")
    return done
