"""
scene_gate.py -- path_v2 Phase 3c: scene-validity gate in front of the Phase 3b corridor tracker.

NEW CODE (path_v2). Same extractor interface.

WHY (DIAGNOSIS F7): road.mp4 is a screen recording with YouTube adverts and black / buffering frames. Phase 3b
still produced a drivable corridor on 304 of the 1,030 non-road frames and the car "drove" on 270 of them.

RULE (inputs the decision layer already has; the camera image itself is not passed to DecisionLayer.step()):
  The drivable area of a real road can never lie ABOVE THE HORIZON. TwinLiteNet+ on adverts marks large coloured
  backgrounds as drivable, high in the frame. Feature = fraction of DA pixels in rows [0, horizon - 10).
  Gate when that fraction > 3 % on at least 5 of the last 10 frames (debounced).
  Measured on road.mp4 (analysis/scene_features.py): gates 214 of the 270 non-road frames on which 3b drove,
  and 111 road frames (1.0 %; 53 of them driving -- steam clouds, ramp walls; several already PERCEPTION_FAILURE).
WHEN GATED: no corridor is returned and the tracker is reset (no road state is carried through an advert). The
  existing, protected logic then acts on "no path" exactly as it always has (Pure Pursuit invalid -> speed 0).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from scene_corridor_3b import SceneCorridorExtractor3b


@dataclass
class GateConfig:
    above_horizon_frac: float = 0.03
    horizon_margin_px: int = 10
    window: int = 10
    need: int = 5
    # 24 Nov, after the Jetson japan_road run (docs/JETSON_JAPAN_RESULT.md): the feature is dominated by a
    # TwinLiteNet+ artefact (a 10-12 row "drivable" strip along the top image edge, present in every data set);
    # with INT8 masks on a bright sky it gated 73 % of a real road. enabled=False passes straight to 3b.
    # Camera runs use enabled=False (run_adas_lanes_v2 --scene-gate off, the default).
    enabled: bool = True


class SceneCorridorExtractor3c(SceneCorridorExtractor3b):
    def __init__(self, config, scene=None, tracker=None, gate: Optional[GateConfig] = None):
        self.gate = gate or GateConfig()
        super().__init__(config, scene, tracker)

    def reset(self) -> None:
        super().reset()
        self.gate_hist = deque(maxlen=self.gate.window)
        self.gated = False
        self.gate_frames = 0

    def _above_horizon_frac(self, da: np.ndarray) -> float:
        hz = self.config.horizon_row_px
        top = int(max(min((hz if hz is not None else da.shape[0] / 2) - self.gate.horizon_margin_px,
                          da.shape[0] - 1), 1))
        return float((da[:top] > 0).mean())

    def extract(self, da_mask, ll_mask=None, detections=None):
        if not self.gate.enabled:
            return super().extract(da_mask, ll_mask, detections)
        frac = self._above_horizon_frac(da_mask)
        self.gate_hist.append(frac > self.gate.above_horizon_frac)
        self.gated = sum(self.gate_hist) >= self.gate.need
        if not self.gated:
            res = super().extract(da_mask, ll_mask, detections)
            self.debug["gate_frac"] = round(frac, 4)
            return res
        self.gate_frames += 1
        hist, frames = self.gate_hist, self.gate_frames
        super().reset()                                   # drop all road state (track, holds, vp history)
        self.gate_hist, self.gate_frames, self.gated = hist, frames, True
        self.scene_source = "gated:not_road"
        self.debug = {"event": "gated", "gate_frac": round(frac, 4)}
        empty = np.zeros_like(da_mask, dtype=np.uint8)
        return self._result(None, [], empty, 0, 3, False)
