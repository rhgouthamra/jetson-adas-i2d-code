"""
closing_speed.py -- path_v2: per-object CLOSING SPEED estimate (OBSERVER ONLY; 25 Nov 2026).

NEW CODE (path_v2). Nothing here is fed to the decision (checked by analysis/closing_speed_check.py: identical
decisions with and without it). See docs/AUDIT_TTC_VELOCITY.md section 3 for why it exists: the stack has NO velocity
estimator; the dashboard's "speed km/h" is the COMMANDED RC-scale ego speed.

WHAT IS ESTIMATED: the RELATIVE CLOSING SPEED between the camera and one object along the camera's forward axis
(positive = the gap is shrinking). Not the ego speed (not observable in an open-loop video replay: no odometry, and our
commands do not move the recording car) and not the object's own speed (that would need the ego speed).

TWO INDEPENDENT MEASUREMENTS, from the protected modules' own outputs:
  v_ttc = X / TTC          X = forward ground distance of the box's ground-contact point (ObstacleAssessor's
                           homography, the range the decision uses); TTC = the protected scale-change TTC, used ONLY
                           when its status is LIVE (src/ttc_status.py) and not capped.
                           (Scale change gives X/X_dot directly -- Stein, Mano & Shashua 2003 -- so X/TTC = X_dot.)
  v_rr  = -dX/dt           least-squares slope of X over the last window_s of the same TTC track (>= min_samples,
                           span >= min_span_s), capture timestamps.
  The two share no computation except the box: v_ttc comes from the box HEIGHT change, v_rr from the box BOTTOM row.

STATUS
  MEASURED       both exist and agree: |v_ttc - v_rr| <= max(rel_tol * max(|v_ttc|, |v_rr|), abs_tol).
                 Reported value = v_ttc (the measurement the decision's TTC is built on); v_rr is the cross-check.
  DISAGREE       both exist and do not agree -> no value shown (both logged).
  RANGE_RATE     TTC not LIVE (not closing / retained / invalid): only v_rr exists -> shown as range rate,
                 labelled; ~0 when the gap is constant, negative when it opens.
  N/A            neither (track too short, no ground contact, out of range band).

UNITS. X is in the decision's SCALE WORLD (road_mp4 profile: lane 0.46 m, kept so the RC thresholds stay meaningful).
  Road units are derived from ONE stated assumption, the real lane width: road = scale x (W_real / W_scale),
  W_real = 3.35 m (band 3.0-3.6 m, typical US urban lanes). This is a unit conversion of a lane-width ruler, not a
  tuning factor; the band is reported alongside. TTC itself is in seconds of video time and needs no conversion.
LIMITATIONS (monocular): range from ground contact assumes a flat road and a correct horizon (pitch); its error grows
  as X^2/(f*H) per pixel of contact-row error; boxes clipped by the frame edge or occluded at the bottom bias X; the
  lane-width ruler carries the lane-width uncertainty (+/- 10 %) into every metric value.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

MEASURED, DISAGREE, RANGE_RATE, NA = "MEASURED", "DISAGREE", "RANGE_RATE", "N/A"


@dataclass
class ClosingSpeedConfig:
    window_s: float = 0.40
    min_samples: int = 6
    min_span_s: float = 0.20
    rel_tol: float = 0.35
    abs_tol: float = 0.05            # scale m/s (~0.36 m/s road units)
    lane_scale_m: float = 0.46       # CarConfig.lane_width_m of the road_mp4 profile
    lane_real_m: float = 3.35
    lane_real_band: tuple = (3.0, 3.6)


class ClosingSpeed:
    def __init__(self, cfg: Optional[ClosingSpeedConfig] = None):
        self.cfg = cfg or ClosingSpeedConfig()
        self.reset()

    def reset(self) -> None:
        self.hist: Dict[int, deque] = defaultdict(lambda: deque(maxlen=64))
        self.by_box: Dict[tuple, dict] = {}

    @property
    def k_road(self) -> float:
        return self.cfg.lane_real_m / self.cfg.lane_scale_m

    def attach(self, layer, ttc_status) -> "ClosingSpeed":
        """Instance wrap of layer.assessor.assess (after the original; same return value). ttc_status must be
        attached to the same layer (it is updated earlier in the same step, by the TTC estimator)."""
        self.ts = ttc_status
        orig = layer.assessor.assess
        obs = self

        def assess(*a, **k):
            r = orig(*a, **k)
            obs.observe(r)
            return r

        layer.assessor.assess = assess
        return self

    def observe(self, assessment) -> None:
        c, ts = self.cfg, self.ts
        t = ts.t
        self.by_box = {}
        alive = set(ts.tracks)
        for tid in list(self.hist):
            if tid not in alive:
                del self.hist[tid]
        for o in getattr(assessment, "obstacles", []):
            st = ts.for_box(o.box)
            if st is None or t is None:
                continue
            rec = {"id": st["id"], "x_m": None, "v_ttc": None, "v_rr": None, "status": NA, "n": 0}
            if o.valid and math.isfinite(o.ground_x) and not st["coasting"]:
                X = float(o.ground_x)
                h = self.hist[st["id"]]
                h.append((t, X))
                rec["x_m"] = X
                w = [(tt, xx) for tt, xx in h if t - tt <= c.window_s + 1e-9]
                rec["n"] = len(w)
                if len(w) >= c.min_samples and w[-1][0] - w[0][0] >= c.min_span_s:
                    T = np.array([p[0] for p in w]) - w[-1][0]
                    Xs = np.array([p[1] for p in w])
                    slope = float(np.polyfit(T, Xs, 1)[0])
                    rec["v_rr"] = -slope
                if st["status"] == "LIVE" and not st.get("capped") and st["ttc"] and st["ttc"] > 0:
                    rec["v_ttc"] = X / float(st["ttc"])
            vt, vr = rec["v_ttc"], rec["v_rr"]
            if vt is not None and vr is not None:
                agree = abs(vt - vr) <= max(c.rel_tol * max(abs(vt), abs(vr)), c.abs_tol)
                rec["status"] = MEASURED if agree else DISAGREE
            elif vr is not None:
                rec["status"] = RANGE_RATE
            rec["value"] = vt if rec["status"] == MEASURED else (vr if rec["status"] == RANGE_RATE else None)
            self.by_box[tuple(int(v) for v in o.box)] = rec

    def for_box(self, box) -> Optional[dict]:
        return self.by_box.get(tuple(int(v) for v in box))

    def road(self, v_scale: Optional[float]):
        """(m/s, km/h, km/h band) in road units from the lane-width ruler; None when no value."""
        if v_scale is None:
            return None
        lo, hi = (b / self.cfg.lane_scale_m for b in self.cfg.lane_real_band)
        return v_scale * self.k_road, 3.6 * v_scale * self.k_road, (3.6 * v_scale * lo, 3.6 * v_scale * hi)


def fmt(rec: Optional[dict], cs: ClosingSpeed) -> str:
    """Dashboard text; never prints a number for N/A or DISAGREE."""
    if rec is None or rec["status"] in (NA,):
        return "v_close n/a"
    if rec["status"] == DISAGREE:
        return "v_close n/a (estimates disagree)"
    ms, kmh, _ = cs.road(rec["value"])
    tag = "closing" if rec["status"] == MEASURED else "range rate"
    return f"{tag} {kmh:+.0f} km/h (est., {rec['value']:+.2f} scale m/s)"
