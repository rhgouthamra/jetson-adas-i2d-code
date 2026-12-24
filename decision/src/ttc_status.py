"""
ttc_status.py -- path_v2: TTC status, last-valid retention and age (OBSERVER ONLY; 25 Nov 2026).

NEW CODE (path_v2). Reads the protected TTCEstimator's per-track state after every update() and labels each track's
TTC. It does not change the estimator, its result object, the assessor input or any decision: the TTC the decision
uses is exactly the protected one (checked by analysis/ttc_status_check.py: identical decisions with and without it).

WHY (docs/AUDIT_TTC_VELOCITY.md, E1): TTCConfig.max_ttc = 10.0 is both the cap and the "no estimate" value. When a
box stops growing (relative distance constant, e.g. the recording car stopped behind a taxi) the estimator returns
10.0 -- physically "not closing" (TTC -> infinity), but printed it looks like a measured 10.0 s. 77.9 % of in-path
TTCs on the Jetson road run were that value.

STATUS per track and frame (the gates are the protected ones, re-evaluated read-only on the same state):
  LIVE         gates pass (confirmed, box growing beyond 2 sigma of its rate, 2 consecutive growth frames):
               TTC is a new measurement. 'capped' when the computed TTC is >= max_ttc.
  RETAINED     confirmed, measured this frame, gates no longer pass, and the track had a LIVE TTC < max_ttc within the
               last retain_max_age_s, and its box has not shrunk since (not receding). Shows the LAST LIVE TTC with its
               age and the reason the new estimate is missing. Information only -- never presented as live, never fed
               to the decision (a held TTC would keep braking after the danger has gone).
  NOT_CLOSING  confirmed, measured, gates fail, nothing recent to retain (or retention expired / box shrinking).
  INVALID      not confirmed yet (< min_frames_for_ttc), or coasting with nothing fresh to retain.
  (A coasting track -- no detection this frame, prediction only -- with a fresh LIVE value is shown RETAINED,
  reason "no detection this frame (coasting)".)
  Flags: clipped (box touches the frame edge: the estimator excludes it from the frame TTC; the assessor still sees
  the track's value).
Retention is dropped when the track disappears (lost after the estimator's coasting budget), when its age exceeds
retain_max_age_s, or when the box height falls more than shrink_frac below its height at the last LIVE value.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

LIVE, RETAINED, NOT_CLOSING, INVALID = "LIVE", "RETAINED", "NOT_CLOSING", "INVALID"


@dataclass
class TTCStatusConfig:
    retain_max_age_s: float = 3.0
    shrink_frac: float = 0.03


class TTCStatus:
    def __init__(self, cfg: Optional[TTCStatusConfig] = None):
        self.cfg = cfg or TTCStatusConfig()
        self.reset()

    def reset(self) -> None:
        self.mem: Dict[int, dict] = {}         # track_id -> last LIVE {ttc, t, h, idx}
        self.tracks: Dict[int, dict] = {}       # this frame: track_id -> status record
        self.by_box: Dict[Tuple[int, int, int, int], dict] = {}
        self.t = None
        self.frame_idx = None

    # -- attach to a DecisionLayer (instance wrap of layer.ttc.update; same args, same return value) ------------
    def attach(self, layer) -> "TTCStatus":
        est = layer.ttc
        orig = est.update
        obs = self

        def update(detections=None, da_mask=None, timestamp=None):
            res = orig(detections, da_mask, timestamp)
            obs.observe(est, res, timestamp)
            return res

        est.update = update
        self.est = est
        return self

    # -- classification ----------------------------------------------------------------------------------------
    def _gates(self, est, tr) -> Tuple[bool, str]:
        cfg = est.config
        if tr.frames_tracked < cfg.min_frames_for_ttc:
            return False, "unconfirmed"
        if tr.inv_height <= 0.0:
            return False, "degenerate"
        if -tr.inv_height_rate <= est._rate_gate(tr.inv_rate_std, tr.height_filtered):     # read-only call
            return False, ("box shrinking" if tr.inv_height_rate > 0 else "growth below gate")
        if tr.consecutive_growth_count < cfg.min_consecutive_growth:
            return False, "growth not yet consecutive"
        return True, ""

    def observe(self, est, res, timestamp) -> None:
        c, cap = self.cfg, est.config.max_ttc
        t = timestamp
        self.t = t
        self.tracks, self.by_box = {}, {}
        alive = set()
        for tr in res.all_tracked:
            tid = tr.track_id
            alive.add(tid)
            ok, why = self._gates(est, tr)
            rec = {"id": tid, "box": tuple(int(v) for v in tr.bbox), "h": round(tr.height_filtered, 1),
                   "h_rate_px_s": round(tr.height_rate, 1), "h_rate_std": round(tr.height_rate_std, 1),
                   "frames": tr.frames_tracked, "clipped": bool(tr.bbox_clipped), "coasting": bool(tr.coasting),
                   "ttc_used": tr.ttc, "status": None, "ttc": None, "age_s": None, "reason": why}
            m = self.mem.get(tid)
            if tr.coasting:
                # A brief detection dropout (the estimator coasts <= max_coast_frames): no new measurement. Keep
                # the last LIVE value as RETAINED while it is fresh; otherwise nothing to show.
                if m is not None and t is not None and t - m["t"] <= c.retain_max_age_s:
                    rec["status"], rec["ttc"], rec["age_s"] = RETAINED, m["ttc"], round(t - m["t"], 3)
                    rec["reason"] = "no detection this frame (coasting)"
                else:
                    rec["status"], rec["reason"] = INVALID, "no detection this frame (coasting)"
            elif ok:
                rec["status"], rec["ttc"], rec["age_s"] = LIVE, tr.ttc, 0.0
                rec["capped"] = tr.ttc >= cap
                if tr.ttc < cap and t is not None:
                    self.mem[tid] = {"ttc": tr.ttc, "t": t, "h": tr.height_filtered}
            elif why == "unconfirmed":
                rec["status"] = INVALID
            else:
                expired = None
                if m is not None and t is not None:
                    age = t - m["t"]
                    if age > c.retain_max_age_s:
                        expired = f"retention expired ({age:.1f} s)"
                    elif tr.height_filtered < m["h"] * (1.0 - c.shrink_frac):
                        expired = "box shrinking since last live TTC (receding)"
                    else:
                        rec["status"], rec["ttc"], rec["age_s"] = RETAINED, m["ttc"], round(age, 3)
                        rec["reason"] = why
                if rec["status"] is None:
                    rec["status"] = NOT_CLOSING
                    if expired:
                        rec["reason"] = f"{why}; {expired}"
                        self.mem.pop(tid, None)
            self.tracks[tid] = rec
            self.by_box[rec["box"]] = rec
        for tid in list(self.mem):                         # track lost (coasting budget exhausted): forget
            if tid not in alive:
                del self.mem[tid]

    def for_box(self, box) -> Optional[dict]:
        """Status of the track the assessor matched to this box (same integer-box key the assessor uses)."""
        return self.by_box.get(tuple(int(v) for v in box))


def fmt(rec: Optional[dict]) -> str:
    """Dashboard text: never prints a number for a TTC that is not LIVE or RETAINED."""
    if rec is None:
        return "TTC n/a"
    s = rec["status"]
    if s == LIVE:
        return "TTC >10 s LIVE" if rec.get("capped") else f"TTC {rec['ttc']:.1f} s LIVE"
    if s == RETAINED:
        return f"TTC {rec['ttc']:.1f} s RETAINED {rec['age_s']:.1f}s"
    if s == NOT_CLOSING:
        return "TTC -- NOT CLOSING"
    return "TTC -- INVALID"


def finite(v) -> Optional[float]:
    try:
        return float(v) if math.isfinite(float(v)) else None
    except (TypeError, ValueError):
        return None
