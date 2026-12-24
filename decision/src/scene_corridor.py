"""
scene_corridor.py -- path_v2 Phase 3a: drivable-area-first ego corridor and centre line.

NEW CODE (path_v2). Replaces inherited/decision_src/centerline_extractor.py::CenterlineExtractor inside the copied
decision layer only. Same interface: ``extract(da, ll, detections) -> CenterlineResult`` and ``reset()``, and the
same ``config`` (CenterlineConfig from DecisionLayer._derived_config), so DecisionLayer.step(), the path provider,
the obstacle assessor, the planner, Pure Pursuit and the command mapping run unchanged.

WHY (docs/DIAGNOSIS_baseline.md):
  F1/F3  the old lane_indexed tier extrapolated a straight right-edge fit onto scan rows ABOVE the drivable area
         (38 % of rows); 96.5 % of the >1-lane left swings came from those extrapolated rows.
  F2/F4  "nearest painted line right of image column 320", decided row by row, latched onto crosswalk stripes,
         stop bars and road text and jumped a lane between neighbouring rows.
  F3/F5  the drivable area never constrained the centre.

PRINCIPLE (Stixel / free-space-boundary + DP smoothing, docs/LITERATURE_SURVEY.md rows 2-3):
  1. Free space F = the drivable-area component under the vehicle, minus vehicle footprints.
  2. Lane-line evidence = LL runs that are NARROW at their row (<= 0.25 lane) and not part of a stripe pattern
     (> 3 narrow runs within one lane width = crosswalk) -- transverse paint and text are discarded.
  3. Per scan row, candidate lane centres from: a pair of lines one lane apart (best), one line +/- half a lane,
     or a lane grid counted from a REAL (unclipped) drivable-area edge. A candidate must lie in F; where a vehicle
     hides the road, line-based candidates may continue through it (the lane is still there; the assessor owns
     the obstacle).
  4. One Viterbi pass bottom-up picks one candidate per row (or skips the row), minimising
     evidence cost + (lateral step / lane width)^2 + distance of the bottom choice from the vehicle's own column.
  5. Rows with no drivable area and no occluding vehicle produce NOTHING -- no extrapolation above the road.

Temporal behaviour is deliberately the baseline's (per-row EMA alpha 0.3, last-valid hold for 10 frames);
the temporal tracker is Phase 3b.

PROVIDER CONTRACT: the corridor is reported with source 'lane_indexed', which is HomographyPathProvider's
(protected) flag for "lane identity already resolved by the extractor -- do not re-derive centres from the DA
edges". That is exactly what this extractor does. The real provenance is in ``self.debug`` / ``scene_source``.
"""
from __future__ import annotations

import os
import sys
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

_SRC = os.environ.get("DECISION_SRC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "inherited",
                                                   "decision_src"))
if _SRC not in sys.path:
    sys.path.insert(0, os.path.abspath(_SRC))

from centerline_extractor import CenterlineConfig, CenterlineResult, EgoLaneCorridor  # noqa: E402  (inherited)

PROVIDER_SOURCE = "lane_indexed"


@dataclass
class SceneCorridorConfig:
    line_max_width_lanes: float = 0.25     # an LL run wider than this at its row is transverse paint / text
    line_min_width_px: int = 2
    stripe_count: int = 4                  # >= this many narrow runs within one lane width = crosswalk stripes
    pair_min_lanes: float = 0.60           # two lines bracket a lane if 0.60..1.45 lane widths apart
    pair_max_lanes: float = 1.45
    min_run_lanes: float = 0.30            # free-space runs narrower than this are slivers
    border_px: int = 3                     # a run touching the frame border within this is clipped, not an edge
    ll_border_rows: int = 4                # LL rows at the top of the mask with the known border artefact
    max_grid_lanes: int = 4                # lane grid counted from a real DA edge
    cost_pair: float = 0.0
    cost_single_line: float = 0.35
    cost_da_edge: float = 0.55
    cost_da_edge_per_lane: float = 0.10
    cost_occluded: float = 0.20            # extra for a line candidate continued through a vehicle box
    w_step: float = 4.0                    # weight of (lateral step / lane width)^2 between consecutive used rows
    w_ego: float = 1.0                     # weight of |bottom centre - ego column| / lane width
    cost_skip: float = 0.9                 # cost of not using a row that has candidates
    box_margin_px: int = 4


class SceneCorridorExtractor:
    def __init__(self, config: CenterlineConfig, scene: Optional[SceneCorridorConfig] = None):
        self.config = config
        self.scene = scene or SceneCorridorConfig()
        self.ego_reference_x = config.mask_w / 2.0
        self._k = np.ones((config.morph_kernel_size, config.morph_kernel_size), np.uint8)
        self.reset()

    # -- interface ---------------------------------------------------------------------------------------------
    def reset(self) -> None:
        self.ema: Dict[int, float] = {}
        self.last_valid_corridor: Optional[EgoLaneCorridor] = None
        self.stale_frames = 0
        self.debug: dict = {}

    def expected_width(self, row: float) -> float:
        c = self.config
        if c.lane_width_slope_px is not None and c.horizon_row_px is not None:
            return max(c.lane_width_slope_px * (row - c.horizon_row_px), 1.0)
        y_top, y_bot = c.mask_h * 0.5, float(c.mask_h)
        r = (min(max(row, y_top), y_bot) - y_top) / (y_bot - y_top)
        return c.expected_lane_width_top_px + r * (c.expected_lane_width_bottom_px - c.expected_lane_width_top_px)

    # -- helpers -----------------------------------------------------------------------------------------------
    def _ego_component(self, da: np.ndarray) -> np.ndarray:
        closed = cv2.morphologyEx((da > 0).astype(np.uint8), cv2.MORPH_CLOSE, self._k)
        n, labels = cv2.connectedComponents(closed, connectivity=8)     # stats were never used
        if n <= 1:
            return np.zeros_like(closed)
        h, w = closed.shape
        x0, x1 = int(self.ego_reference_x - 0.1 * w), int(self.ego_reference_x + 0.1 * w)
        foot = labels[h - 24:h, x0:x1]
        cnt = np.bincount(foot.ravel(), minlength=n)
        cnt[0] = 0
        if cnt.max() == 0:                             # nothing under the car: largest component on the bottom rows
            cnt = np.bincount(labels[h - 3:h].ravel(), minlength=n)
            cnt[0] = 0
            if cnt.max() == 0:
                return np.zeros_like(closed)
        return (labels == int(cnt.argmax())).astype(np.uint8)

    def _boxes(self, detections) -> List[Tuple[int, int, int, int]]:
        cls = {c.lower() for c in self.config.obstacle_classes}
        out = []
        m = self.scene.box_margin_px
        for d in detections or []:
            if str(d.get("class_name", "")).lower() in cls and float(d.get("confidence", 0)) >= \
                    self.config.obstacle_min_confidence:
                out.append((int(d["x1"]) - m, int(d["y1"]), int(d["x2"]) + m, int(d["y2"]) + m))
        return out

    @staticmethod
    def _runs(row: np.ndarray) -> List[Tuple[int, int]]:
        # Speed-up 24 Nov (Orin): edge detection on the padded 0/1 row instead of np.r_ (same runs, same order).
        b = np.zeros(row.shape[0] + 2, np.int8)
        b[1:-1] = row != 0
        d = np.diff(b)
        starts = np.flatnonzero(d == 1)
        if starts.size == 0:
            return []
        return list(zip(starts.tolist(), (np.flatnonzero(d == -1) - 1).tolist()))

    @staticmethod
    def _runs_rows(M: np.ndarray) -> List[List[Tuple[int, int]]]:
        """_runs for every row of a (rows x W) array at once (speed-up 24 Nov; same runs per row)."""
        B = np.zeros((M.shape[0], M.shape[1] + 2), np.int8)
        B[:, 1:-1] = M != 0
        d = np.diff(B, axis=1)
        sr, sc = np.nonzero(d == 1)
        _, ec = np.nonzero(d == -1)
        out: List[List[Tuple[int, int]]] = [[] for _ in range(M.shape[0])]
        for r_, a, b in zip(sr.tolist(), sc.tolist(), (ec - 1).tolist()):
            out[r_].append((a, b))
        return out

    def _line_positions(self, ll_row: np.ndarray, exp: float, runs=None) -> Tuple[List[float], int]:
        """Narrow LL runs (lane-line cross-sections) minus stripe patterns. Returns (positions, n_rejected)."""
        s = self.scene
        if runs is None:
            runs = self._runs(ll_row)
        narrow, rejected = [], 0
        for a, b in runs:
            wd = b - a + 1
            if wd < s.line_min_width_px:
                continue
            if wd > max(4.0, s.line_max_width_lanes * exp):
                rejected += 1
                continue
            narrow.append(0.5 * (a + b))
        if len(narrow) >= s.stripe_count:
            arr = np.array(narrow)
            keep = []
            for p in narrow:
                if np.sum(np.abs(arr - p) <= 0.5 * exp) >= s.stripe_count:
                    rejected += 1
                else:
                    keep.append(p)
            narrow = keep
        return narrow, rejected

    def _candidate_ok(self, x: float, row: int) -> bool:
        """Hook for later phases (Phase 4 carriageway constraint). 3a: every in-image candidate is allowed."""
        return True

    def _prior_cost(self, x: float, row: int, exp: float) -> float:
        """Cost of starting the chain at centre x on this row. 3a: distance from the vehicle's own column."""
        return self.scene.w_ego * abs(x - self.ego_reference_x) / exp

    # -- main ----------------------------------------------------------------------------------------------------
    def extract(self, da_mask: np.ndarray, ll_mask: Optional[np.ndarray] = None,
                detections: Optional[List[dict]] = None) -> CenterlineResult:
        m = self._measure(da_mask, ll_mask, detections)
        c, W = self.config, self.config.mask_w
        chain, ego, kinds = m["chain"], m["ego"], m["kinds"]
        valid_rows, observable = m["valid_rows"], m["observable"]
        is_valid = valid_rows >= 3
        corridor = None
        if is_valid:
            a = c.ema_alpha
            centre = []
            new_ema = {}
            for r, x, wd, kind in chain:
                sx = a * x + (1 - a) * self.ema[r] if r in self.ema else x
                new_ema[r] = sx
                centre.append((sx, float(r)))
            self.ema = new_ema
            left = [(x - wd / 2.0, y) for (x, y), (_, _, wd, _) in zip(centre, chain)]
            right = [(x + wd / 2.0, y) for (x, y), (_, _, wd, _) in zip(centre, chain)]
            inside = sum(1 for x, y in centre if ego[int(y), int(min(max(x, 0), W - 1))])
            corridor = EgoLaneCorridor(left_boundary=left, right_boundary=right, centerline=centre,
                                       width_px=[t[2] for t in chain], source=PROVIDER_SOURCE,
                                       da_overlap_ratio=inside / max(len(centre), 1))
            self.scene_source = kinds.most_common(1)[0][0]
            self.last_valid_corridor = corridor
            self.stale_frames = 0
        elif self.last_valid_corridor is not None and self.stale_frames < c.max_stale_frames:
            lv = self.last_valid_corridor
            corridor = EgoLaneCorridor(lv.left_boundary, lv.right_boundary, lv.centerline, lv.width_px,
                                       "last_valid", lv.da_overlap_ratio)
            self.stale_frames += 1
            is_valid = True
            self.scene_source = "last_valid"
        else:
            self.ema = {}
            self.scene_source = "none"
        return self._result(corridor, m["boxes"], ego, valid_rows, observable, is_valid)

    def _result(self, corridor, boxes, ego, valid_rows, observable, is_valid) -> CenterlineResult:
        c = self.config
        pts = list(corridor.centerline) if corridor else []
        poly = curv = None
        if len(pts) >= 3:
            ys = np.array([p[1] for p in pts])
            xs = np.array([p[0] for p in pts])
            try:
                poly = np.polyfit(ys, xs, deg=c.poly_degree)
                A, B = poly[0], poly[1]
                curv = float(abs(2 * A) / ((1 + (2 * A * ys[0] + B) ** 2) ** 1.5))
            except np.linalg.LinAlgError:
                poly = None
        in_path = False
        if poly is not None:
            hw = c.ego_width_px / 2.0
            for x1, y1, x2, y2 in boxes:
                for ty in np.linspace(y1, y2, 5):
                    cx = np.polyval(poly, ty)
                    if cx - hw <= x2 and cx + hw >= x1:
                        in_path = True
                        break
                if in_path:
                    break
        return CenterlineResult(
            corridor=corridor, centerline_points=pts,
            left_boundaries=list(corridor.left_boundary) if corridor else [],
            right_boundaries=list(corridor.right_boundary) if corridor else [],
            ego_component_mask=ego, poly_coeffs=poly, curvature_image_space=curv,
            valid_rows=valid_rows, total_rows=observable, is_valid=is_valid,
            obstacle_in_path=in_path, stale_frames=self.stale_frames)

    def _measure(self, da_mask, ll_mask, detections) -> dict:
        """Per-frame measurement: candidates per scan row and the Viterbi chain (no temporal state used except
        through _prior_cost)."""
        c, s = self.config, self.scene
        H, W = c.mask_h, c.mask_w
        memo = self.__dict__.pop("_ego_memo", None)          # Phase 4 already built it for this same mask
        ego = memo[1] if memo is not None and memo[0] is da_mask else self._ego_component(da_mask)
        boxes = self._boxes(detections)
        rows = sorted({min(int(f * H), H - 1) for f in c.scan_row_fractions}, reverse=True)   # bottom-up
        # Speed-up 24 Nov (Orin): only the scan rows of 'free' (ego minus vehicle boxes) and of the cleaned LL mask
        # are ever read, so only those rows are built (was: two full-frame copies). Same values on those rows.
        ridx = np.array(rows)
        E = ego[ridx]
        F = E.copy()
        for x1, y1, x2, y2 in boxes:
            F[(ridx >= max(y1, 0)) & (ridx < min(y2, H)), max(x1, 0):min(x2, W)] = 0
        L = np.zeros((len(rows), W), np.uint8) if ll_mask is None else (ll_mask[ridx] > 0).astype(np.uint8)
        L[ridx < s.ll_border_rows] = 0
        L[:, :2] = 0
        L[:, -2:] = 0
        free_runs, ego_runs, ll_runs = self._runs_rows(F), self._runs_rows(E), self._runs_rows(L)
        exps = [self.expected_width(r) for r in rows]
        cand: List[List[Tuple[float, float, float, str]]] = []      # per row: (centre, width, cost, kind)
        weak = []
        n_rej = 0
        ego_rows = 0
        self._ego_row = []
        self._da_row = []
        for ri, (r, exp) in enumerate(zip(rows, exps)):
            if exp < 6:
                cand.append([])
                self._ego_row.append(False)
                self._da_row.append(False)
                continue
            fruns = [(a, b) for a, b in free_runs[ri] if b - a + 1 >= s.min_run_lanes * exp]
            eruns = ego_runs[ri]
            if eruns:
                ego_rows += 1
            occluding = [(x1, x2) for x1, y1, x2, y2 in boxes if y1 <= r <= y2]
            self._ego_row.append(bool(eruns) or bool(occluding))
            self._da_row.append(bool(eruns))
            lines, rej = self._line_positions(L[ri], exp, ll_runs[ri])
            n_rej += rej
            if eruns:
                lo, hi = eruns[0][0] - 0.35 * exp, eruns[-1][1] + 0.35 * exp
                lines = [p for p in lines if lo <= p <= hi]
            elif not occluding:
                lines = []                                  # above / outside the road: no evidence used

            def in_free(x):
                return any(a <= x <= b for a, b in fruns)

            def occluded(x):
                return any(x1 <= x <= x2 for x1, x2 in occluding)

            out = []
            ls = sorted(lines)
            for i in range(len(ls)):
                for j in range(i + 1, len(ls)):
                    sp = ls[j] - ls[i]
                    if s.pair_min_lanes * exp <= sp <= s.pair_max_lanes * exp:
                        x = 0.5 * (ls[i] + ls[j])
                        if in_free(x):
                            out.append((x, sp, s.cost_pair, "pair"))
                        elif occluded(x):
                            out.append((x, sp, s.cost_pair + s.cost_occluded, "pair_occ"))
            for p in ls:
                for x in (p - 0.5 * exp, p + 0.5 * exp):
                    if in_free(x):
                        out.append((x, exp, s.cost_single_line, "line"))
                    elif occluded(x):
                        out.append((x, exp, s.cost_single_line + s.cost_occluded, "line_occ"))
            for a, b in fruns:
                left_real, right_real = a > s.border_px, b < W - 1 - s.border_px
                if left_real and right_real and (b - a) <= 1.45 * exp:
                    out.append((0.5 * (a + b), float(b - a), s.cost_da_edge * 0.7, "da_both"))
                    continue
                for k in range(s.max_grid_lanes):
                    cost = s.cost_da_edge + k * s.cost_da_edge_per_lane
                    if left_real:
                        x = a + (k + 0.5) * exp
                        if x <= b - 0.25 * exp:
                            out.append((x, exp, cost, "da_left_edge"))
                    if right_real:
                        x = b - (k + 0.5) * exp
                        if x >= a + 0.25 * exp:
                            out.append((x, exp, cost, "da_right_edge"))
                if not left_real and not right_real:
                    weak.append((r, 0.5 * (a + b), float(b - a)))
            cand.append([o for o in out if 0 <= o[0] < W and self._candidate_ok(o[0], r)])

        # -- Viterbi over rows (bottom-up), with row skipping --------------------------------------------------
        # A row is only charged cost_skip when it HAD candidates and was not used.
        has = np.array([1 if x else 0 for x in cand])
        below = np.r_[0, np.cumsum(has)[:-1]]                             # rows with candidates below row i
        best: List[List[Tuple[float, int, int]]] = []       # per row, per candidate: (cost, prev_row, prev_cand)
        # Speed-up 24 Nov (Orin): the transition loop over (previous row, previous candidate) is done as one array
        # expression per previous row. Same float operations in the same order, and the same tie rule (first
        # minimum in pj order; a later (lower) previous row must be STRICTLY better), so the chain is identical.
        # All earlier rows are stacked as columns ordered (previous row DESCENDING, candidate ascending) -- the
        # original scan order -- so the first minimum over the columns is the candidate the loop kept.
        blk_x, blk_b, blk_pi, blk_pj, blk_e = [], [], [], [], []           # per earlier row with candidates
        for i, cs in enumerate(cand):
            exp = exps[i]
            if not cs:
                best.append([])
                continue
            X = np.array([o[0] for o in cs])
            EC = np.array([o[2] for o in cs])
            ch_cost = np.array([ec + self._prior_cost(x, rows[i], exp) + s.cost_skip * below[i]
                                for x, _, ec, _ in cs])
            ch_pi = np.full(len(cs), -1)
            ch_pj = np.full(len(cs), -1)
            if blk_x:
                PX = np.concatenate(blk_x[::-1])
                PB = np.concatenate(blk_b[::-1])
                PI = np.concatenate(blk_pi[::-1])
                PJ = np.concatenate(blk_pj[::-1])
                PE = np.concatenate(blk_e[::-1])
                gap = i - PI
                skipped = below[i] - below[PI] - has[PI]
                step = (X[:, None] - PX[None, :]) / (0.5 * (exp + PE[None, :]))
                tot = PB[None, :] + EC[:, None] + s.w_step * step * step / gap[None, :] + s.cost_skip * skipped[None, :]
                j = tot.argmin(axis=1)
                m = tot[np.arange(len(cs)), j]
                upd = m < ch_cost
                ch_cost = np.where(upd, m, ch_cost)
                ch_pi = np.where(upd, PI[j], ch_pi)
                ch_pj = np.where(upd, PJ[j], ch_pj)
            best.append([(float(a), int(b), int(d)) for a, b, d in zip(ch_cost, ch_pi, ch_pj)])
            blk_x.append(X)
            blk_b.append(ch_cost)
            blk_pi.append(np.full(len(cs), i))
            blk_pj.append(np.arange(len(cs)))
            blk_e.append(np.full(len(cs), exp))
        end, end_cost = None, float("inf")
        total_has = int(has.sum())
        for i, rb in enumerate(best):
            for j, (cost, _, _) in enumerate(rb):
                tot = cost + s.cost_skip * (total_has - below[i] - 1) - 0.01 * i
                if tot < end_cost:
                    end, end_cost = (i, j), tot
        chain = []
        while end is not None and end[0] >= 0:
            i, j = end
            x, wd, ec, kind = cand[i][j]
            chain.append((rows[i], x, wd, kind))
            _, pi, pj = best[i][j]
            end = (pi, pj) if pi >= 0 else None
        chain.sort(key=lambda t: -t[0])                                   # bottom-up

        if len(chain) < 3 and weak:                                       # baseline parity: clipped rows only if
            have = {t[0] for t in chain}                                  # nothing better survives
            for r, x, wd in weak:
                if r not in have:
                    chain.append((r, x, wd, "da_clipped"))
            chain.sort(key=lambda t: -t[0])

        valid_rows = len(chain)
        # Rows the extractor could actually observe: the road (ego DA component) or a vehicle standing on it is
        # imaged there. Rows above the visible road are not "looked at" -- the baseline counted them and filled
        # them by extrapolation (F1). Path quality = valid / observable rows, as the provider defines it.
        # A row hidden behind a vehicle counts only inside the span the chain covers (a gap in the lane), not
        # beyond its top (the road there is simply not visible).
        span = (min(t[0] for t in chain), max(t[0] for t in chain)) if chain else (H, -1)
        observable = max(sum(1 for i, r in enumerate(rows)
                             if self._da_row[i] or span[0] <= r <= span[1]), valid_rows, 3)
        kinds = Counter(t[3] for t in chain)
        self.debug = {"rows": chain, "kinds": dict(kinds), "lines_rejected": n_rej, "ego_rows": ego_rows,
                      "candidates": [len(x) for x in cand]}
        return {"chain": chain, "rows": rows, "ego": ego, "boxes": boxes, "kinds": kinds, "cand": cand,
                "valid_rows": valid_rows, "observable": observable, "da_row": list(self._da_row)}
