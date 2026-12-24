"""
scene_corridor_3b.py -- path_v2 Phase 3b: Phase 3a measurement + a temporal corridor tracker.

NEW CODE (path_v2). Same interface as CenterlineExtractor / SceneCorridorExtractor (drop-in for DecisionLayer).

WHY (docs/PHASE3A.md, open issues 1, 2, 4): Phase 3a decides every frame from scratch (only a per-row EMA), so
  - the centre still jitters frame to frame (steering steps on ct_road 4.9 -> 17.9 /min, path jumps on the
    Indian expressway 37 -> 70 /min), and
  - at intersections / crosswalks the per-frame chain can latch onto the DA-edge lane grid at an angle.

PRINCIPLE (lane-pose filtering, Duckietown; occlusion-aware centre-line tracking -- LITERATURE_SURVEY rows 13, 15):
  The ego-lane centre in the image is modelled as  x(r) = c0 + c1*d + c2*d^2,  d = (r_bottom - r) / 100
  (straight lane = line through the vanishing point; c2 = curvature in the image). A 3-state Kalman filter with a
  random-walk motion model (the video gives no odometry) tracks [c0, c1, c2].
  1. PREDICT   P += Q.
  2. MEASURE   the Phase 3a Viterbi chain, but its start prior is now the TRACK (where the lane was) plus a weak
               pull to the vehicle column -- lane identity persists instead of being re-guessed every frame.
  3. GATE      a chain point is used only if |innovation| <= max(0.35 lane, 3 sigma). Jumps to another lane,
               to a crosswalk-grid candidate or across an intersection are rejected, not averaged in.
  4. UPDATE    sequential scalar updates, measurement sigma by evidence kind (pair < line < DA edge).
  5. MANAGE    init from the first chain with >= 3 points; RE-INIT if >= 3 chain points keep disagreeing for
               3 frames (a real lane change or a wrong track); DROP after 6 frames (200 ms) with no support.
  6. OUTPUT    the filtered curve, evaluated ONLY on rows that are observable now (drivable area visible, or a gap
               inside the measured span) AND were supported by an accepted measurement within the last 6 frames.
               Nothing is drawn above the visible road (the Phase 1 failure F1 is not reintroduced); short gaps
               (a crosswalk, a missed mask) are bridged for at most 200 ms.
Path quality (valid / observable rows) therefore still falls when the road is genuinely not seen.
The per-row EMA and the 10-frame last-valid hold of 3a are replaced by the filter.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Optional

import numpy as np

from scene_corridor import (PROVIDER_SOURCE, EgoLaneCorridor, SceneCorridorConfig,  # noqa: F401
                            SceneCorridorExtractor)


@dataclass
class TrackerConfig:
    q_c0: float = 0.03            # process noise per frame, fraction of the bottom-row lane width
    q_c1: float = 0.03
    q_c2: float = 0.005           # image curvature changes slowly; a loose c2 bent the curve at crosswalks
    p0_c2: float = 0.05           # initial c2 uncertainty (fraction of lane width)
    sigma: tuple = (("pair", 0.06), ("line", 0.10), ("da_both", 0.10), ("da_left_edge", 0.15),
                    ("da_right_edge", 0.15), ("pair_occ", 0.11), ("line_occ", 0.15), ("da_clipped", 0.35))
    gate_mean_lanes: float = 0.25     # chain vs track: mean deviation over the chain's rows
    gate_max_lanes: float = 0.50      # ... and worst row
    # Priming the per-frame Viterbi with the track (w_track > 0) was tried first and REJECTED: the measurement then
    # confirms the track, a track that drifted into the next lane locks itself in (road.mp4 2438, 4437, 294).
    # Lane identity stays anchored on the vehicle column (as in 3a); the track only filters and gates.
    w_track: float = 0.0
    w_ego_tracking: float = 1.0
    # Vanishing-point prior: a weak pseudo-measurement "the lane centre reaches the horizon at vp_x". On a straight
    # road the centre line of every lane points at the vanishing point; with only near rows visible the slope was
    # otherwise free and the track pointed diagonally across lanes (road.mp4 308, 1260, 4437, 5129).
    vp_sigma_px: float = 45.0
    vp_window: int = 300              # vp_x = running median of measured chains' horizon intercepts (~10 s)
    reinit_frames: int = 6            # hard re-init only as a last resort (200 ms of disagreement)
    max_inflation: float = 25.0       # chains more than 5x the gate off are ignored (not even soft)
    reinit_accept_frac: float = 0.4
    hold_frames: int = 6          # 200 ms at 30 fps
    support_frames: int = 6
    confirm_frames: int = 3       # output validity: INVALID -> VALID only after 3 consecutive good frames
    keep_frames: int = 6          # VALID -> INVALID only after 6 consecutive bad frames (last corridor held)


class SceneCorridorExtractor3b(SceneCorridorExtractor):
    def __init__(self, config, scene: Optional[SceneCorridorConfig] = None, tracker: Optional[TrackerConfig] = None):
        self.tk = tracker or TrackerConfig()
        super().__init__(config, scene)

    def reset(self) -> None:
        super().reset()
        self.x = None                   # state [c0, c1, c2]
        self.P = None
        self.miss = 0
        self.disagree = 0
        self.frame = 0
        self.row_seen = {}
        self.track_events = Counter()
        self.out_valid = False        # debounced output validity
        self.good_run = 0
        self.bad_run = 0
        self.last_out = None          # (corridor, valid_rows, observable) of the last valid output
        self.vp_hist = []

    # -- model ---------------------------------------------------------------------------------------------------
    def _r0(self) -> float:
        return float(self.config.mask_h - 1)

    def _h(self, r: float) -> np.ndarray:
        d = (self._r0() - r) / 100.0
        return np.array([1.0, d, d * d])

    def _eval(self, r: float) -> float:
        return float(self._h(r) @ self.x)

    def _prior_cost(self, x: float, row: int, exp: float) -> float:
        if self.x is None:
            return super()._prior_cost(x, row, exp)
        if self.tk.w_track == 0.0:      # speed-up 24 Nov: 0.0 * finite / exp + v == v exactly; skip the track eval
            return self.tk.w_ego_tracking * abs(x - self.ego_reference_x) / exp
        return (self.tk.w_track * abs(x - self._eval(row)) / exp
                + self.tk.w_ego_tracking * abs(x - self.ego_reference_x) / exp)

    def _sigma(self, kind: str, exp: float) -> float:
        return dict(self.tk.sigma).get(kind, 0.2) * exp

    def _init(self, chain) -> bool:
        if len(chain) < 3:
            return False
        A = np.array([self._h(r) for r, _, _, _ in chain])
        w = np.array([1.0 / self._sigma(k, self.expected_width(r)) for r, _, _, k in chain])
        b = np.array([x for _, x, _, _ in chain])
        deg = 3 if len(chain) >= 6 else 2                 # curvature only from a long chain
        sol, *_ = np.linalg.lstsq(A[:, :deg] * w[:, None], b * w, rcond=None)
        self.x = np.zeros(3)
        self.x[:deg] = sol
        wb = self.expected_width(self._r0())
        self.P = np.diag([(0.15 * wb) ** 2, (0.3 * wb) ** 2, (self.tk.p0_c2 * wb) ** 2])
        self.miss = 0
        self.disagree = 0
        for r, *_ in chain:
            self.row_seen[r] = self.frame
        return True

    def _horizon(self) -> Optional[float]:
        return self.config.horizon_row_px

    def _vp_x(self) -> float:
        return float(np.median(self.vp_hist)) if len(self.vp_hist) >= 15 else self.ego_reference_x

    def _learn_vp(self, inl) -> None:
        """Horizon intercept of a long, well-spread measured chain (linear fit) -> vanishing-point history."""
        rh = self._horizon()
        if rh is None or len(inl) < 5:
            return
        rs = [t[0] for t in inl]
        if max(rs) - min(rs) < 60:
            return
        A = np.array([self._h(r)[:2] for r in rs])
        sol, *_ = np.linalg.lstsq(A, np.array([t[1] for t in inl]), rcond=None)
        x_h = float(self._h(rh)[:2] @ sol)
        if 0 <= x_h < self.config.mask_w:
            self.vp_hist.append(x_h)
            if len(self.vp_hist) > self.tk.vp_window:
                self.vp_hist.pop(0)

    def _vp_update(self) -> None:
        rh = self._horizon()
        if rh is None or self.x is None:
            return
        h = self._h(rh)
        S = float(h @ self.P @ h) + self.tk.vp_sigma_px ** 2
        K = (self.P @ h) / S
        self.x = self.x + K * (self._vp_x() - float(h @ self.x))
        self.P = self.P - np.outer(K, h @ self.P)

    def _inliers(self, chain):
        """Chain points consistent with the chain's own low-order fit (residual <= 0.3 lane)."""
        if len(chain) < 3:
            return list(chain)
        A = np.array([self._h(r)[:2] for r, _, _, _ in chain])
        b = np.array([x for _, x, _, _ in chain])
        keep = list(chain)
        for _ in range(2):
            Ak = np.array([self._h(r)[:2] for r, _, _, _ in keep])
            bk = np.array([x for _, x, _, _ in keep])
            sol, *_ = np.linalg.lstsq(Ak, bk, rcond=None)
            res = np.abs(A @ sol - b)
            keep = [t for t, e in zip(chain, res) if e <= 0.3 * self.expected_width(t[0])]
            if len(keep) < 3:
                return list(chain) if len(keep) < 2 else keep
        return keep

    # -- main ----------------------------------------------------------------------------------------------------
    def extract(self, da_mask, ll_mask=None, detections=None):
        tk, c = self.tk, self.config
        self.frame += 1
        if self.x is not None:                                            # 1. predict
            wb = self.expected_width(self._r0())
            self.P = self.P + np.diag([(tk.q_c0 * wb) ** 2, (tk.q_c1 * wb) ** 2, (tk.q_c2 * wb) ** 2])
        m = self._measure(da_mask, ll_mask, detections)                   # 2. measure (track-primed Viterbi)
        chain, rows, ego = m["chain"], m["rows"], m["ego"]
        accepted = rejected = 0
        event = ""
        if self.x is None:
            if self._init(chain):
                accepted = len(chain)
                event = "init"
        else:
            # 3. GATE AS A WHOLE. Per-point gating was tried first and REJECTED: once the far points were gated
            #    out, the slope could never be corrected and the track locked itself onto a diagonal (road.mp4
            #    308, 1266, 2555). Now: outliers are removed against the chain's OWN fit, then the chain is
            #    compared with the track over its rows; consistent -> update with all inliers.
            inl = self._inliers(chain)
            infl = 1.0
            if inl:
                devs = [abs(x - self._eval(r)) / self.expected_width(r) for r, x, _, _ in inl]
                # mean AND worst row: a track with the wrong slope agrees near the car and is a lane off at the
                # far end -- a mean-only test let that through (road.mp4 308, 1260, 5129).
                ratio = max(np.mean(devs) / tk.gate_mean_lanes, max(devs) / tk.gate_max_lanes)
                consistent = ratio <= 1.0
                # SOFT UPDATE. A hard re-init after 3 disagreeing frames caused 155 of 158 steering steps > 5 deg
                # (46 re-inits / min). Now a disagreeing chain still updates the track, with its sigma inflated by
                # ratio^2: a one-frame outlier barely moves it, a persistent change is followed within a few
                # frames, without a jump.
                infl = 1.0 if consistent else ratio ** 2
            else:
                consistent = False
            self._learn_vp(inl)
            self._vp_update()
            if inl and infl <= tk.max_inflation:
                for r, x, wd, kind in inl:                                # 4. sequential update
                    exp = self.expected_width(r)
                    h = self._h(r)
                    S = float(h @ self.P @ h) + (infl * self._sigma(kind, exp)) ** 2
                    K = (self.P @ h) / S
                    self.x = self.x + K * (x - float(h @ self.x))
                    self.P = self.P - np.outer(K, h @ self.P)
                    accepted += 1
                    self.row_seen[r] = self.frame
                rejected = len(chain) - accepted
            else:
                rejected = len(chain)
            if len(chain) >= 3 and not consistent:                       # 5. manage
                self.disagree += 1
            else:
                self.disagree = 0
            if self.disagree >= tk.reinit_frames:
                self.row_seen = {}
                if self._init(chain):
                    accepted, event = len(chain), "reinit"
            self.miss = 0 if accepted >= 2 else self.miss + 1
            if self.miss > tk.hold_frames:
                self.x = self.P = None
                self.row_seen = {}
                event = "drop"
        if event:
            self.track_events[event] += 1

        # 6. output on observable + recently supported rows
        H, W = c.mask_h, c.mask_w
        span = (min(t[0] for t in chain), max(t[0] for t in chain)) if chain else (H, -1)
        out_rows = []
        if self.x is not None:
            for i, r in enumerate(rows):
                observable = m["da_row"][i] or span[0] <= r <= span[1]
                if observable and self.frame - self.row_seen.get(r, -10 ** 9) < tk.support_frames:
                    out_rows.append(r)
        centre = []
        for r in out_rows:
            x = self._eval(r)
            if 0 <= x < W and self._candidate_ok(x, r):
                centre.append((x, float(r)))
        valid_rows = len(centre)
        now_ok = valid_rows >= 3
        # 7. debounce the output validity (anti-flicker in stop-and-go traffic, where the visible road comes and
        #    goes behind the lead vehicle): confirm a new corridor over 3 frames, hold a lost one for 6.
        self.good_run = self.good_run + 1 if now_ok else 0
        self.bad_run = 0 if now_ok else self.bad_run + 1
        if not self.out_valid and self.good_run >= self.tk.confirm_frames:
            self.out_valid = True
        elif self.out_valid and self.bad_run > self.tk.keep_frames:
            self.out_valid = False
        self.stale_frames = self.miss if now_ok else self.bad_run
        observable = max(m["observable"], valid_rows, 3)
        if self.out_valid and not now_ok and self.last_out is not None:          # hold (<= 200 ms)
            lc, lv, lo = self.last_out
            held = EgoLaneCorridor(lc.left_boundary, lc.right_boundary, lc.centerline, lc.width_px,
                                   PROVIDER_SOURCE, lc.da_overlap_ratio)
            self.scene_source = "track:hold"
            self.debug.update({"accepted": accepted, "rejected": rejected, "event": event or "hold"})
            return self._result(held, m["boxes"], ego, lv, lo, True)
        is_valid = now_ok and self.out_valid
        corridor = None
        if is_valid:
            wds = [self.expected_width(y) for _, y in centre]
            inside = sum(1 for x, y in centre if ego[int(y), int(min(max(x, 0), W - 1))])
            corridor = EgoLaneCorridor(
                left_boundary=[(x - w / 2.0, y) for (x, y), w in zip(centre, wds)],
                right_boundary=[(x + w / 2.0, y) for (x, y), w in zip(centre, wds)],
                centerline=centre, width_px=wds, source=PROVIDER_SOURCE,
                da_overlap_ratio=inside / max(len(centre), 1))
            self.scene_source = ("track:" + (m["kinds"].most_common(1)[0][0] if m["kinds"] else "bridged")
                                 + ("" if accepted else "(bridged)"))
            self.last_out = (corridor, valid_rows, observable)
        else:
            self.scene_source = "confirming" if now_ok else "none"
        self.debug.update({"accepted": accepted, "rejected": rejected, "event": event, "miss": self.miss,
                           "state": None if self.x is None else self.x.round(2).tolist()})
        if not is_valid:
            return self._result(None, m["boxes"], ego, 0, observable, False)
        return self._result(corridor, m["boxes"], ego, valid_rows, observable, is_valid)
