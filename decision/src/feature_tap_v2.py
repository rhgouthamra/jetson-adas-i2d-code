"""
feature_tap_v2.py -- path_v2: the inherited FeatureTap plus the values the decision thread actually used (25 Nov 2026).

NEW CODE (path_v2); subclasses inherited/jetson/feature_tap.py (unmodified). Same record, written at the same moment
(after the command is in the mailbox, from the objects captured inside the same DecisionLayer.step call), with:
  per obstacle : tid (TTC track id), ttc_status LIVE / RETAINED / NOT_CLOSING / INVALID, ttc_shown (None unless
                 LIVE or RETAINED), ttc_age_s, ttc_reason, x_m (forward range, scale world), bumper_m,
                 v_status / v_scale_mps / v_road_kmh (relative closing speed, src/closing_speed.py), box_kind
                 ("filtered" = the BoxFilter-smoothed box the decision consumed)
  decision_object: the object and rule behind the current threat/brake -- the Phase 7 governor's object when it
                 acted (PEDESTRIAN_*, VEHICLE_*, TTC_RELEASED), otherwise the assessor's worst object (its reason)
  braking        : the command actually built (brake 100 % or AEB flag) -> ACTIVE / INACTIVE
  ego_speed      : the COMMANDED speed (RC scale; there is no measured ego speed; the video car's speed is not
                 observable in an open-loop replay)
  replayed       : True when perception is replayed by a stand-in (laptop): c2d then excludes perception time
  geometry       : camera pitch / mount / lane used for every range (the decision's CarConfig)
The observers (TTCStatus, ClosingSpeed) are attached here; they do not change any decision (verified in
analysis/ttc_status_check.py and closing_speed_check.py).
"""
from __future__ import annotations

import json
import math
import os
import queue

from closing_speed import ClosingSpeed
from feature_tap import FeatureTap, _num  # inherited, unmodified
from ttc_status import LIVE, RETAINED, TTCStatus


class FeatureTapV2(FeatureTap):
    def instrument(self, layer) -> "FeatureTapV2":
        super().instrument(layer)
        self.layer = layer
        self.ts = TTCStatus().attach(layer)
        self.cs = ClosingSpeed().attach(layer, self.ts)
        c = layer.car
        self.geometry = {"pitch_deg": c.pitch_deg, "mount_m": c.mount_height_m, "lane_m": c.lane_width_m}
        self.replayed = bool(os.environ.get("FAKE_REC") or os.environ.get("FAKE_PERC"))
        return self

    def record(self, idx, t_cap, mask_age, n_dets, out) -> dict:
        asm = self.asm
        fh, self.fh = self.fh, None                     # build the base record without queueing it
        try:
            rec = super().record(idx, t_cap, mask_age, n_dets, out)
        finally:
            self.fh = fh
        obs = list(getattr(asm, "obstacles", []) or [])
        for o, r in zip(obs, rec.get("obstacles", [])):
            st, cv = self.ts.for_box(o.box), self.cs.for_box(o.box)
            r["box_kind"] = "filtered"
            r["x_m"] = _num(o.ground_x)
            r["bumper_m"] = _num(o.bumper_x)
            if st is not None:
                r["tid"] = st["id"]
                r["ttc_status"] = st["status"]
                r["ttc_shown"] = _num(st["ttc"], 2) if st["status"] in (LIVE, RETAINED) and not st.get("capped") \
                    else None
                r["ttc_capped"] = bool(st.get("capped"))
                r["ttc_age_s"] = _num(st["age_s"], 2)
                r["ttc_reason"] = st["reason"]
            else:
                r["ttc_status"], r["ttc_shown"], r["ttc_reason"] = "INVALID", None, "no TTC track"
            if cv is not None:
                r["v_status"] = cv["status"]
                r["v_scale_mps"] = _num(cv["value"])
                road = self.cs.road(cv["value"])
                r["v_road_kmh"] = _num(road[1], 1) if road else None
        rec["decision_object"] = self._decision_object(out, obs)
        c = rec["command"]
        rec["braking"] = "ACTIVE" if (c["brake"] >= 100 or c["flags"] & 0x08) else "INACTIVE"
        rec["ego_speed"] = {"commanded_kmh": c["speed_kmh"], "kind": "commanded, RC scale (not measured)"}
        rec["replayed"] = self.replayed
        rec["geometry"] = self.geometry
        rec["lane_real_m"] = self.cs.cfg.lane_real_m
        if self.fh:
            try:
                self.q.put_nowait(json.dumps(rec, separators=(",", ":")))
            except queue.Full:
                self.n_dropped += 1
        return rec

    def _decision_object(self, out, obs):
        g = getattr(self.layer, "governor", None)
        if g and g.get("box"):
            return {"rule": g["action"], "box": g["box"], "cls": g.get("cls"), "dist_m": g.get("distance_m")}
        if out.threat in ("IGNORE",) and out.safety_state in ("NORMAL",):
            return None
        valid = [o for o in obs if o.valid]
        if valid and out.threat != "IGNORE":
            w = max(valid, key=lambda o: (o.threat.value, -o.distance_m))
            return {"rule": f"assessor {w.threat.name}: {w.reason}", "box": [int(v) for v in w.box],
                    "cls": w.class_name, "dist_m": _num(w.distance_m)}
        return {"rule": f"{out.safety_state}: {out.pursuit_reason or out.perception_state}", "box": None,
                "cls": None, "dist_m": None}


def finite(v):
    return v is not None and isinstance(v, (int, float)) and math.isfinite(v)
