"""
ttc_support.py -- path_v2 Phase 5: TTC-aware scene support.

NEW CODE (path_v2). Two parts; neither edits TTCEstimator, ObstacleAssessor or any control law.

PART A -- DETECTION TEMPORAL FILTER (perception pre-processing, applied to the boxes BEFORE DecisionLayer.step):
  WHY: the protected TTCEstimator differentiates box height (Kalman on s = 1/h). YOLO box heights jitter frame to
  frame, so a distant, steady lead vehicle shows apparent "closing" and an estimated TTC <= 1.2 s -> BRAKE.
  Measured on road.mp4 with Phase 3c: all 666 BRAKE frames come from estimated TTC (none from range <= 0.45 m);
  270 of them are for objects more than 1.4 m (scale world) away; 25 of 101 BRAKE episodes last 1-2 frames.
  HOW: a greedy IoU tracker (IoU >= 0.3, same class). Each track's box is smoothed with an EMA (alpha 0.5) on the
  bottom-centre and size. A NEW track is passed on immediately only if confidence >= 0.60 (Jetson scale);
  otherwise after it has been seen on 2 of the last 3 frames (one-frame flicker removed; a real object is delayed by
  at most one frame = 33 ms). A track missing for one frame is coasted for that frame (no box drop-outs, which also
  reset the TTC filter). Boxes are passed unchanged in every other respect (class, confidence).
  Safety note: the only added latency is that single frame, and only for new low-confidence (< 0.60) detections.

PART B -- TTC RELEVANCE AS SCENE INFORMATION (logged / dashboard only; NOT fed to the protected assessor):
  For each assessed obstacle: in corridor?, range (estimated, scale world), estimated TTC, a monocular range-error
  band (Stein, Mano & Shashua 2003: dZ ~= Z^2 / (f*H) per pixel of contact-row error) and an RSS-style longitudinal
  check d < v*rho + v^2/(2*a) (Shalev-Shwartz et al. 2017; rho 0.1 s, a 1.0 m/s^2 at RC scale). Every value is
  labelled ESTIMATED -- there is no measured range or speed on this platform.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


@dataclass
class BoxFilterConfig:
    iou_min: float = 0.3
    alpha: float = 0.5
    pass_conf: float = 0.60
    confirm_hits: int = 2
    confirm_window: int = 3
    coast_frames: int = 1


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


class BoxFilter:
    def __init__(self, cfg: BoxFilterConfig = None):
        self.cfg = cfg or BoxFilterConfig()
        self.reset()

    def reset(self):
        self.tracks: List[Dict] = []
        self.stats = {"passed": 0, "held_back": 0, "coasted": 0}

    def __call__(self, dets: List[Dict]) -> List[Dict]:
        c = self.cfg
        boxes = [(float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"])) for d in dets]
        used = set()
        for t in self.tracks:                                     # greedy association, best IoU first
            t["matched"] = None
        pairs = sorted(((_iou(t["box"], b), ti, di) for ti, t in enumerate(self.tracks)
                        for di, b in enumerate(boxes) if dets[di]["class_id"] == t["cls"]), reverse=True)
        for iou, ti, di in pairs:
            if iou < c.iou_min or di in used or self.tracks[ti]["matched"] is not None:
                continue
            self.tracks[ti]["matched"] = di
            used.add(di)
        out, keep = [], []
        for t in self.tracks:
            di = t["matched"]
            if di is not None:
                b, d = boxes[di], dets[di]
                cx, by, w, h = (b[0] + b[2]) / 2, b[3], b[2] - b[0], b[3] - b[1]
                p = t["state"]
                a = c.alpha
                t["state"] = [a * cx + (1 - a) * p[0], a * by + (1 - a) * p[1], a * w + (1 - a) * p[2],
                              a * h + (1 - a) * p[3]]
                t["hist"] = (t["hist"] + [1])[-c.confirm_window:]
                t["miss"], t["det"] = 0, d
            else:
                t["hist"] = (t["hist"] + [0])[-c.confirm_window:]
                t["miss"] += 1
            if t["miss"] <= c.coast_frames:
                keep.append(t)
        for di, (b, d) in enumerate(zip(boxes, dets)):           # new tracks
            if di in used:
                continue
            keep.append({"cls": d["class_id"], "box": b, "det": d, "hist": [1], "miss": 0, "matched": di,
                         "state": [(b[0] + b[2]) / 2, b[3], b[2] - b[0], b[3] - b[1]],
                         "conf0": float(d["confidence"])})
        self.tracks = keep
        for t in self.tracks:
            cx, by, w, h = t["state"]
            t["box"] = (cx - w / 2, by - h, cx + w / 2, by)
            confirmed = sum(t["hist"]) >= c.confirm_hits or float(t["det"]["confidence"]) >= c.pass_conf
            if not confirmed:
                self.stats["held_back"] += 1
                continue
            if t["miss"]:
                self.stats["coasted"] += 1
            d = dict(t["det"])
            d["x1"], d["y1"], d["x2"], d["y2"] = t["box"]
            out.append(d)
            self.stats["passed"] += 1
        return out


def ttc_scene_info(assessment, speed_mps: float, camera, rho_s: float = 0.1, a_brake: float = 1.0) -> List[Dict]:
    """Per-obstacle TTC relevance (estimates only). Range-error band from the monocular ground-contact model."""
    info = []
    if assessment is None:
        return info
    try:
        f = float(camera.K[1, 1])
        H = float(camera.config.mount_height)
    except Exception:
        f, H = float("nan"), float("nan")
    d_safe = speed_mps * rho_s + speed_mps ** 2 / (2 * a_brake)
    for o in getattr(assessment, "obstacles", []):
        if not getattr(o, "valid", False):
            continue
        Z = float(getattr(o, "distance_m", float("inf")))
        ttc = float(getattr(o, "ttc_s", float("inf")))
        dz = Z * Z / (f * H) if math.isfinite(Z) and f > 0 and H > 0 else float("nan")
        info.append({"in_corridor": bool(getattr(o, "in_corridor", False)), "range_m_est": round(Z, 3),
                     "range_err_m_per_px": round(dz, 3) if math.isfinite(dz) else None,
                     "ttc_s_est": round(ttc, 2) if math.isfinite(ttc) else None,
                     "closing": math.isfinite(ttc) and ttc < 10.0,
                     "rss_unsafe": bool(getattr(o, "in_corridor", False)) and Z < d_safe,
                     "threat": getattr(getattr(o, "threat", None), "name", str(getattr(o, "threat", "")))})
    return info
