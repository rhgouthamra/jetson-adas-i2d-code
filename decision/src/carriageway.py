"""
carriageway.py -- path_v2 Phase 4: direction-aware carriageway constraint (on top of Phase 3c = gate + 3b tracker).

NEW CODE (path_v2). Same extractor interface.

WHY (brief Problem 2; DIAGNOSIS F1/F6): the binary drivable-area mask does not separate our carriageway from the
opposite one (AurigaNet's argument for instance-level drivable areas, LITERATURE_SURVEY row 14). Where a median or
kerb separates them, the DA has a gap and Phases 3a-3c already respect it (median crossings 66.6 % -> 0.48 %).
Where the gap disappears -- intersections, median openings, cross streets -- nothing told the corridor which side
of the road is ours.

PRINCIPLE (RSS lane rule + temporal consistency of the travel direction, LITERATURE_SURVEY rows 6, 13):
  traffic_side 'right' (US, UAE): oncoming traffic is on the LEFT;  'left' (India, Japan): on the RIGHT.
  1. OBSERVE  on each scan row, walk from the ego-lane centre toward the oncoming side; the first non-drivable strip
              >= 0.25 lane wide that no vehicle box explains is the BARRIER (median / kerb / planter). The run
              reaching the frame border = no observation on that row.
  2. REMEMBER the barrier as an offset from the ego-lane centre in LANE WIDTHS (median over the rows that saw it),
              smoothed across frames and HELD for up to 1 s when it is not seen (median openings, intersections).
  3. CONSTRAIN  a lane-centre candidate is rejected when its lane would cross the (observed or remembered) barrier:
              (x - barrier_x) * side_sign < 0.4 lane. The Viterbi / tracker then cannot move into the opposite
              carriageway, and an empty row is simply not used.
  4. LABEL    vehicle boxes beyond the barrier are tagged 'opposite_carriageway' (scene information in self.scene_info;
              logged / drawn, NOT fed to the protected assessor -- that needs the user's decision).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from scene_gate import SceneCorridorExtractor3c


@dataclass
class CarriagewayConfig:
    traffic_side: str = "right"        # 'right' = oncoming on the left (US/UAE); 'left' = oncoming on the right
    min_gap_lanes: float = 0.25        # non-DA strip at least this wide = barrier
    min_rows: int = 2                  # rows that must see the barrier in a frame to update the memory
    alpha: float = 0.3                 # EMA of the barrier offset across frames
    hold_frames: int = 30              # 1 s
    clearance_lanes: float = 0.4       # lane centre must stay this far (lane widths) on our side of the barrier
    max_offset_lanes: float = 3.0      # barriers further than this are not "ours" (multi-lane one-way roads)
    # Phase 4 result on road.mp4 (docs/PHASE4.md): enforcing the constraint cut left swings 2.0 -> 0.8 % but raised
    # stops 15.6 -> 18.3 % and level changes 53 -> 60 /min. NOT adopted (user: skip Phase 4 tuning); the barrier
    # is still observed and used to LABEL opposite-carriageway vehicles (scene information).
    enforce: bool = True


class SceneCorridorExtractor4(SceneCorridorExtractor3c):
    def __init__(self, config, scene=None, tracker=None, gate=None, cw: Optional[CarriagewayConfig] = None):
        self.cw = cw or CarriagewayConfig()
        super().__init__(config, scene, tracker, gate)

    @property
    def side(self) -> float:
        """+1: oncoming side is to the LEFT (smaller x); -1: to the RIGHT."""
        return 1.0 if self.cw.traffic_side == "right" else -1.0

    def reset(self) -> None:
        super().reset()
        self.barrier_off = None        # lane widths from the ego-lane centre toward the oncoming side
        self.barrier_age = 10 ** 6
        self.scene_info = {}
        self._barrier_rows = {}

    # -- observation -------------------------------------------------------------------------------------------
    def _ref_centre(self, r: int) -> float:
        return self._eval(r) if getattr(self, "x", None) is not None else self.ego_reference_x

    def _observe(self, ego: np.ndarray, boxes, rows: List[int]) -> None:
        offs = []
        self._barrier_rows = {}
        W = self.config.mask_w
        for r in rows:
            exp = self.expected_width(r)
            if exp < 8:
                continue
            c = int(min(max(self._ref_centre(r), 0), W - 1))
            line = ego[r] > 0
            if not line[c]:
                continue
            step = -1 if self.side > 0 else 1
            # Speed-up 24 Nov (Orin): the two pixel walks are done with argmin/argmax on the row (same result as
            #   x = c; while 0 < x < W-1 and line[x+step]: x += step      -> edge
            #   g = edge+step; while 0 <= g < W and not line[g]: g += step -> g)
            if not 0 < c < W - 1:
                edge = c
            elif step < 0:
                seg = line[c - 1::-1]                        # c-1, c-2, ..., 0
                k = int(np.argmin(seg))
                edge = c - k if not seg[k] else 0
            else:
                seg = line[c + 1:]
                k = int(np.argmin(seg))
                edge = c + k if not seg[k] else W - 1
            if edge <= 2 or edge >= W - 3:
                continue                                     # clipped by the frame border: no observation
            if step < 0:
                seg = line[edge - 1::-1]
                k = int(np.argmax(seg))
                g = edge - 1 - k if seg[k] else -1
            else:
                seg = line[edge + 1:]
                k = int(np.argmax(seg))
                g = edge + 1 + k if seg[k] else W
            gap = abs(g - edge)
            if gap < self.cw.min_gap_lanes * exp and 0 <= g < W:
                continue
            if any(b[1] <= r <= b[3] and min(edge, g) <= b[2] and max(edge, g) >= b[0] for b in boxes):
                continue                                     # the "gap" is a vehicle, not a barrier
            off = (c - edge) * self.side / exp
            if 0 <= off <= self.cw.max_offset_lanes:
                offs.append(off)
                self._barrier_rows[r] = float(edge)
        if len(offs) >= self.cw.min_rows:
            o = float(np.median(offs))
            self.barrier_off = o if self.barrier_off is None else (
                self.cw.alpha * o + (1 - self.cw.alpha) * self.barrier_off)
            self.barrier_age = 0
        else:
            self.barrier_age += 1
            if self.barrier_age > self.cw.hold_frames:
                self.barrier_off = None

    def barrier_x(self, r: int) -> Optional[float]:
        if r in self._barrier_rows:
            return self._barrier_rows[r]
        if self.barrier_off is None:
            return None
        return self._ref_centre(r) - self.side * self.barrier_off * self.expected_width(r)

    # -- hooks into the 3a measurement --------------------------------------------------------------------------
    def _measure(self, da_mask, ll_mask, detections):
        ego = self._ego_component(da_mask)
        boxes = self._boxes(detections)
        rows = sorted({min(int(f * self.config.mask_h), self.config.mask_h - 1)
                       for f in self.config.scan_row_fractions}, reverse=True)
        self._observe(ego, boxes, rows)
        self._ego_memo = (da_mask, ego)          # speed-up: _measure reuses it (consumed there, same call)
        return super()._measure(da_mask, ll_mask, detections)

    def _candidate_ok(self, x: float, r: int) -> bool:
        """Used for every 3a candidate and every 3b output row: the lane must stay on our side of the barrier."""
        if not self.cw.enforce:
            return True
        bx = self.barrier_x(r)
        if bx is None:
            return True
        return (x - bx) * self.side >= self.cw.clearance_lanes * self.expected_width(r)

    def extract(self, da_mask, ll_mask=None, detections=None):
        res = super().extract(da_mask, ll_mask, detections)
        # label vehicles beyond the barrier (scene information only)
        opp = []
        for d in detections or []:
            if str(d.get("class_name", "")) in ("car", "truck", "bus", "motorcycle") and d.get("confidence", 0) >= 0.35:
                r = int(min(d["y2"], self.config.mask_h - 1))
                bx = self.barrier_x(r)
                if bx is not None and ((d["x1"] + d["x2"]) / 2.0 - bx) * self.side < 0:
                    opp.append([round(d["x1"]), round(d["y1"]), round(d["x2"]), round(d["y2"])])
        self.scene_info = {"barrier_off_lanes": None if self.barrier_off is None else round(self.barrier_off, 2),
                           "barrier_age": self.barrier_age, "opposite_boxes": opp}
        self.debug["barrier"] = self.scene_info["barrier_off_lanes"]
        return res
