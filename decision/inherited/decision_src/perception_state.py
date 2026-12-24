"""
Segmentation Reliability Score and the perception state machine.

Frozen spec v3.1 sections D2 and E. The question this answers is the one the
rest of the stack cannot: the controller can tell whether it *has* a path, but
not whether that path is trustworthy. A drivable-area mask that has broken into
fragments, or that jumped two metres sideways since the last frame, still
produces a perfectly well-formed centreline. Steering confidently on it is the
failure mode that puts a vehicle into a wall.

    SRS = w1 S_conf + w2 S_geo + w3 S_temp + w4 S_cross

with the spec's initial weights 0.35 / 0.25 / 0.25 / 0.15.

S_conf is unavailable on this pipeline and is expected to stay that way. It
needs per-pixel softmax confidence, and the TwinLiteNet+ head emits raw logits
which are consumed by an argmax -- ``sequential_v4_optimized.py`` compares
``da_raw[0,1] > da_raw[0,0]`` and ``twww/detector.py`` calls
``torch.argmax(road_out, dim=1)``. By the time a mask reaches this module the
confidence has already been thresholded away. Spec D2 anticipates this and
prescribes renormalising the remaining weights rather than treating missing
confidence as a failure, which is what happens by default here: 0.25 / 0.25 /
0.15 becomes 0.385 / 0.385 / 0.231.

A note on what this score is and is not. Every threshold below is an initial
value, chosen from the geometry or measured on synthetic masks, and the spec
labels them the same way. The score is a relative indicator of whether this
frame resembles the frames around it and the geometry the camera should be
seeing. It is not a probability that the segmentation is correct, and it cannot
detect a mask that is confidently, consistently wrong -- which is exactly what
domain shift produces. That failure needs the Phase 0 check against photographs
of the real track, not this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Reliability score
# ---------------------------------------------------------------------------

@dataclass
class SRSConfig:
    """Initial weights and thresholds. Spec D2; all subject to calibration."""

    w_conf: float = 0.35
    w_geo: float = 0.25
    w_temp: float = 0.25
    w_cross: float = 0.15

    # -- S_geo ---------------------------------------------------------------
    area_ratio_min: float = 0.08
    area_ratio_max: float = 0.75
    """Plausible share of the frame covered by drivable area. Below the floor
    the road has largely vanished; above the ceiling the mask has bled into
    the surroundings. Measured on clean synthetic masks at the RC mounting
    geometry, a centred vehicle sits near 0.40."""

    area_ratio_soft: float = 0.05
    """Width of the ramp outside the band, so the score degrades rather than
    switching."""

    min_fragment_ratio: float = 0.70
    """Largest connected component as a share of all drivable pixels. Real road
    is one region; fragmentation is the characteristic shape of a segmentation
    failure, and it is invisible to any area-based check."""

    bottom_band_px: int = 24
    """Height of the strip at the bottom of the frame that should contain road,
    because the vehicle is standing on it. Losing bottom contact means the mask
    no longer includes the ground under the car."""

    min_bottom_contact: float = 0.25
    """Share of that strip that must be drivable."""

    # -- S_temp --------------------------------------------------------------
    area_change_tolerance: float = 0.25
    """Fractional frame-to-frame area change scoring e^-1. At 30 Hz the road
    area cannot change much between frames; a jump means the mask moved, not
    the vehicle."""

    centroid_shift_tolerance_px: float = 40.0
    """Frame-to-frame shift of the near-field road centroid scoring e^-1."""

    # -- S_cross -------------------------------------------------------------
    lane_proximity_px: int = 15
    """Lane-line pixels are expected to fall on or near the drivable area,
    because markings are painted on the road surface. This is how far outside
    the drivable region a lane pixel may lie and still count as agreeing.

    An earlier version of this term asked lane pixels to lie on the drivable
    *boundary* instead. That is true of a single-lane track and false of a real
    road, where markings run across the whole carriageway while the drivable
    mask covers the ego corridor; measured over the recorded footage it scored
    a median agreement of 0.08 and dragged every frame into SEVERE."""

    no_lane_score: float = 0.5
    """S_cross when the lane mask is empty. Neutral rather than zero: losing a
    modality is evidence of nothing in particular, but it is not evidence of
    agreement either. Spec D2 keeps this term at low authority for the same
    reason."""

    min_detections_for_cross: int = 1

    use_cross: bool = False
    """Whether to include S_cross at all. Off by default, and the plan for this
    phase proposed exactly that before the evidence arrived.

    The term does not transfer between domains. On a single-lane track it is
    meaningful: the markings bound the road and the obstacles stand on it. On
    the recorded city footage it is not, because lane markings run across a
    carriageway whose ego drivable mask covers one corridor, and most detected
    vehicles are in other lanes. Median S_cross there is 0.34 in frames whose
    segmentation is visibly fine, and at weight 0.15 that is enough to hold
    every frame out of NORMAL.

    Spec D2 already warns that this term has low authority and that detector
    disagreement is not segmentation failure. Scoring it anyway turns that
    warning into a penalty. Enable it once there is a single-lane track to
    calibrate it on."""

    # -- occlusion ------------------------------------------------------------
    occlusion_conf_min: float = 0.35
    """Confidence floor for a detection to count as occluding."""

    occlusion_region_top: float = 0.5
    """Occlusion is measured over the frame below this height fraction, which
    is where the ego lane is imaged."""

    occlusion_veto_ratio: float = 0.25
    """Above this share of the lower frame covered by detections, the frame is
    treated as carrying no evidence about segmentation quality.

    This is an addition to spec D2, and it is not speculative. Over the 12,396
    recorded frames, 16% have almost no drivable area -- and inspection shows
    the reason is that the vehicle is stopped in traffic with the road behind
    the car in front, not that the segmentation failed. Detection coverage
    separates the two cleanly: frames with under 2% drivable area have a median
    box coverage of 43.4% of the lower frame, against 7.6% for the rest.

    Every geometric term fails the same way under occlusion, which is why the
    frame is set aside rather than partially scored. Area falls because the road
    is hidden. Bottom contact falls because the vehicle ahead covers the near
    field. Connectivity falls because that vehicle splits the visible road into
    fragments -- at frame 4000 of the recording, 77% occluded, the fragment
    ratio is 0.38 against a 0.70 threshold. None of that is evidence about the
    segmentation.

    Without this, a normal city drive reports PERCEPTION_FAILURE every time
    traffic closes up. Stopping is the right action there, but it is the
    obstacle logic's decision to make, and declaring the perception broken
    would additionally block the recovery path back to NORMAL."""

    occluded_empty_score: float = 0.75
    """SRS reported for an empty mask that occlusion explains. Advisory only:
    the state machine holds on occluded frames rather than acting on the
    value."""


@dataclass
class SRSResult:
    """One frame's reliability assessment, with the parts kept for diagnosis."""

    srs: float = 0.0
    s_conf: Optional[float] = None
    s_geo: float = 0.0
    s_temp: float = 0.0
    s_cross: float = 0.0

    area_ratio: float = 0.0
    fragment_ratio: float = 0.0
    bottom_contact: float = 0.0
    area_change: float = 0.0
    centroid_shift_px: float = 0.0

    empty_mask: bool = False
    occlusion: float = 0.0
    occluded: bool = False
    weights: Dict[str, float] = field(default_factory=dict)
    notes: str = ""

    def __str__(self) -> str:
        conf = "--" if self.s_conf is None else f"{self.s_conf:.2f}"
        return (f"SRS {self.srs:.3f} "
                f"(conf {conf}, geo {self.s_geo:.2f}, "
                f"temp {self.s_temp:.2f}, cross {self.s_cross:.2f})")


def _band_score(value: float, lo: float, hi: float, soft: float) -> float:
    """1 inside [lo, hi], ramping linearly to 0 over ``soft`` outside it."""
    if lo <= value <= hi:
        return 1.0
    if value < lo:
        return float(max(0.0, 1.0 - (lo - value) / max(soft, 1e-9)))
    return float(max(0.0, 1.0 - (value - hi) / max(soft, 1e-9)))


class SegmentationReliability:
    """
        srs = SegmentationReliability()
        result = srs.update(da_mask, ll_mask, detections)

    Stateful, because S_temp compares against the previous frame. Call
    ``reset()`` between runs or the first frame of a new scenario is scored
    against the last frame of the old one.
    """

    def __init__(self, config: Optional[SRSConfig] = None):
        self.config = config or SRSConfig()
        self.reset()

    def reset(self) -> None:
        self._prev_area: Optional[float] = None
        self._prev_centroid: Optional[float] = None
        self.frame_index = 0

    # -- components ----------------------------------------------------------

    def occlusion_ratio(self, shape: Tuple[int, int],
                        detections: Optional[List[dict]]) -> float:
        """Share of the lower frame covered by confident detection boxes."""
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
        return float(cover[top:].mean())

    def _geometry(self, da: np.ndarray, result: SRSResult) -> float:
        """
        Spec D2 S_geo: area ratio, connectivity, bottom contact.

        When the road is occluded the area and bottom-contact terms are dropped
        and connectivity carries S_geo alone. Both measure how much road is
        visible, and a vehicle stopped in front removes it for reasons that
        have nothing to do with segmentation quality.
        """
        cfg = self.config
        h, w = da.shape
        binary = (da > 0).astype(np.uint8)
        total = int(binary.sum())

        result.area_ratio = total / float(h * w)
        if total == 0:
            result.fragment_ratio = 0.0
            result.bottom_contact = 0.0
            return 0.0

        area_score = _band_score(result.area_ratio, cfg.area_ratio_min,
                                 cfg.area_ratio_max, cfg.area_ratio_soft)

        n_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        if n_labels > 1:
            largest = int(stats[1:, cv2.CC_STAT_AREA].max())
            result.fragment_ratio = largest / float(total)
        else:
            result.fragment_ratio = 0.0
        frag_score = _band_score(result.fragment_ratio,
                                 cfg.min_fragment_ratio, 1.0, 0.30)

        band = binary[max(0, h - cfg.bottom_band_px):]
        result.bottom_contact = float(band.mean()) if band.size else 0.0
        contact_score = min(1.0, result.bottom_contact / max(
            cfg.min_bottom_contact, 1e-9))

        if result.occluded:
            return float(frag_score)
        return float(np.mean([area_score, frag_score, contact_score]))

    def _temporal(self, da: np.ndarray, result: SRSResult) -> float:
        """Spec D2 S_temp: area change and near-field centroid shift."""
        cfg = self.config
        h, _ = da.shape
        binary = da > 0
        area = float(binary.sum())

        band = binary[max(0, h - cfg.bottom_band_px):]
        cols = np.nonzero(band.any(axis=0))[0]
        centroid = float(cols.mean()) if len(cols) else None

        if self._prev_area is None:
            # Nothing to compare against on the first frame. Scoring it as
            # perfect is the lesser error: scoring it as a failure would put
            # every run into DEGRADED at startup.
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
            centroid_score = math.exp(-result.centroid_shift_px
                                      / cfg.centroid_shift_tolerance_px)

        self._prev_area = area
        if centroid is not None:
            self._prev_centroid = centroid

        return float(np.mean([area_score, centroid_score]))

    def _cross_modal(self, da: np.ndarray, ll: Optional[np.ndarray],
                     detections: Optional[List[dict]]) -> float:
        """
        Spec D2 S_cross: lane lines against the drivable boundary, plus a weak
        detector signal. Deliberately low authority -- a detector disagreeing
        with the segmentation is not proof that the segmentation is wrong.
        """
        cfg = self.config
        scores = []

        if ll is not None and int((ll > 0).sum()) > 0:
            binary = (da > 0).astype(np.uint8)
            k = np.ones((cfg.lane_proximity_px, cfg.lane_proximity_px), np.uint8)
            near_road = cv2.dilate(binary, k) > 0
            lane = ll > 0
            agreement = float((lane & near_road).sum()) / float(lane.sum())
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
            # Objects standing on the road support the mask; objects floating
            # off it weakly contradict it.
            scores.append(on_road / float(len(detections)))

        return float(np.mean(scores))

    # -- main entry point ----------------------------------------------------

    def update(self, da_mask: np.ndarray,
               ll_mask: Optional[np.ndarray] = None,
               detections: Optional[List[dict]] = None,
               confidence: Optional[float] = None) -> SRSResult:
        """
        Score one frame.

        Args:
            da_mask: drivable-area mask, H x W, non-zero where road.
            ll_mask: lane-line mask, same shape. Optional.
            detections: the frame's detections, for the weak cross-modal term.
            confidence: mean softmax confidence in [0, 1], if the pipeline can
                supply it. Omitted on this pipeline, and the weights are
                renormalised per spec D2 when it is.
        """
        cfg = self.config
        result = SRSResult()

        da = np.asarray(da_mask)
        if da.ndim != 2:
            raise ValueError("da_mask must be 2-D")

        result.occlusion = self.occlusion_ratio(da.shape, detections)
        result.occluded = result.occlusion >= cfg.occlusion_veto_ratio

        if int((da > 0).sum()) == 0:
            result.empty_mask = True
            self._prev_area, self._prev_centroid = 0.0, None
            self.frame_index += 1
            if result.occluded:
                # The road is behind something, which is an obstacle problem
                # rather than a perception one. The TTC and safety logic own
                # the response; the state machine holds.
                result.srs = cfg.occluded_empty_score
                result.notes = (f"drivable area empty, but {result.occlusion:.0%} "
                                f"of the lower frame is occluded by detections")
                result.weights = {"conf": 0.0, "geo": 0.0,
                                  "temp": 0.0, "cross": 0.0}
                return result
            # Spec E1 makes an empty mask a perception failure outright, so
            # there is nothing to weigh up.
            result.srs = 0.0
            result.notes = "empty drivable-area mask"
            result.weights = {"conf": 0.0, "geo": 0.0, "temp": 0.0, "cross": 0.0}
            return result

        result.s_geo = self._geometry(da, result)
        result.s_temp = self._temporal(da, result)
        result.s_cross = self._cross_modal(da, ll_mask, detections)

        # Spec D2 renormalisation: whichever terms are available carry the
        # whole weight between them, in their original proportions.
        active = {"geo": cfg.w_geo, "temp": cfg.w_temp}
        dropped = []
        if confidence is not None:
            result.s_conf = float(np.clip(confidence, 0.0, 1.0))
            active["conf"] = cfg.w_conf
        else:
            dropped.append("S_conf unavailable")
        if cfg.use_cross:
            active["cross"] = cfg.w_cross
        else:
            dropped.append("S_cross disabled")

        total = sum(active.values())
        weights = {k: 0.0 for k in ("conf", "geo", "temp", "cross")}
        weights.update({k: v / total for k, v in active.items()})

        result.srs = (weights["conf"] * (result.s_conf or 0.0)
                      + weights["geo"] * result.s_geo
                      + weights["temp"] * result.s_temp
                      + weights["cross"] * result.s_cross)
        if dropped:
            result.notes = (result.notes + "; " if result.notes else "") +                 ", ".join(dropped) + ", weights renormalised"

        result.weights = weights
        result.srs = float(np.clip(result.srs, 0.0, 1.0))
        self.frame_index += 1
        return result


# ---------------------------------------------------------------------------
# Perception state machine
# ---------------------------------------------------------------------------

class PerceptionState(Enum):
    """Spec E1. Ordered by severity, so comparisons are meaningful."""

    NORMAL = 0
    DEGRADED = 1
    SEVERE = 2
    PERCEPTION_FAILURE = 3

    def __str__(self) -> str:
        return self.name


@dataclass
class PerceptionStateConfig:
    """Spec E3 thresholds and dwell counts. All initial experimental values."""

    normal_to_degraded: float = 0.80
    normal_to_degraded_frames: int = 3

    degraded_to_normal: float = 0.85
    degraded_to_normal_frames: int = 5

    degraded_to_severe: float = 0.60
    degraded_to_severe_frames: int = 2

    severe_to_degraded: float = 0.70
    severe_to_degraded_frames: int = 5

    severe_to_failure: float = 0.40
    severe_to_failure_frames: int = 1

    failure_to_severe: float = 0.55
    failure_to_severe_frames: int = 8

    empty_mask_is_immediate_failure: bool = True
    """Spec E1 defines PERCEPTION_FAILURE as 'SRS < 0.40 **or empty**', which
    is a direct path the E3 transition table does not otherwise provide. It
    matters: see ``frames_to_failure`` for why."""

    speed_scale: Dict[str, float] = field(default_factory=lambda: {
        "NORMAL": 1.0,
        "DEGRADED": 0.6,
        "SEVERE": 0.2,
        "PERCEPTION_FAILURE": 0.0,
    })
    """Spec E1 and the speed table in section F5."""

    lookahead_scale: Dict[str, float] = field(default_factory=lambda: {
        "NORMAL": 1.0,
        "DEGRADED": 1.3,
        "SEVERE": 1.6,
        "PERCEPTION_FAILURE": 1.0,
    })
    """Spec E1 calls for wider margins and an increased look-ahead when
    degraded. A longer look-ahead smooths the steering, which is the right
    response to a path whose near points have become unreliable."""


@dataclass
class PerceptionStateResult:
    state: PerceptionState = PerceptionState.NORMAL
    previous: PerceptionState = PerceptionState.NORMAL
    changed: bool = False
    srs: float = 1.0
    frames_in_state: int = 0
    pending: Optional[str] = None
    pending_count: int = 0
    speed_scale: float = 1.0
    lookahead_scale: float = 1.0
    reason: str = ""

    @property
    def is_normal(self) -> bool:
        return self.state is PerceptionState.NORMAL

    @property
    def should_stop(self) -> bool:
        return self.state is PerceptionState.PERCEPTION_FAILURE


class PerceptionStateMachine:
    """
    Spec E3, implemented as written, including its consequences.

        machine = PerceptionStateMachine()
        result = machine.update(srs_result.srs, empty=srs_result.empty_mask)

    The transition table has no direct route from NORMAL to anything worse than
    DEGRADED, so a total collapse of the segmentation walks the ladder one rung
    at a time: 3 frames to DEGRADED, then 2 to SEVERE, then 1 to
    PERCEPTION_FAILURE. Six frames, which at 30 Hz is 200 ms, and at 1.2 m/s is
    24 cm travelled before the stop is commanded. ``frames_to_failure`` computes
    that for a given configuration rather than leaving it to be discovered.

    The empty-mask path from spec E1 is the mitigation for the worst case and is
    why it is enabled by default: total loss stops immediately, while a gradual
    decline still gets the hysteresis it exists for.
    """

    def __init__(self, config: Optional[PerceptionStateConfig] = None):
        self.config = config or PerceptionStateConfig()
        self.reset()

    def reset(self, state: PerceptionState = PerceptionState.NORMAL) -> None:
        self.state = state
        self.frames_in_state = 0
        self._pending: Optional[str] = None
        self._pending_count = 0

    def frames_to_failure(self) -> int:
        """
        Worst-case frames from NORMAL to PERCEPTION_FAILURE on a sudden
        collapse, walking every rung of the ladder.
        """
        cfg = self.config
        return (cfg.normal_to_degraded_frames
                + cfg.degraded_to_severe_frames
                + cfg.severe_to_failure_frames)

    def _candidate(self, srs: float) -> Optional[Tuple[PerceptionState, str, int]]:
        """The transition this SRS value argues for, if any."""
        cfg = self.config
        s = self.state

        if s is PerceptionState.NORMAL:
            if srs < cfg.normal_to_degraded:
                return (PerceptionState.DEGRADED, "normal_to_degraded",
                        cfg.normal_to_degraded_frames)

        elif s is PerceptionState.DEGRADED:
            if srs < cfg.degraded_to_severe:
                return (PerceptionState.SEVERE, "degraded_to_severe",
                        cfg.degraded_to_severe_frames)
            if srs >= cfg.degraded_to_normal:
                return (PerceptionState.NORMAL, "degraded_to_normal",
                        cfg.degraded_to_normal_frames)

        elif s is PerceptionState.SEVERE:
            if srs < cfg.severe_to_failure:
                return (PerceptionState.PERCEPTION_FAILURE,
                        "severe_to_failure", cfg.severe_to_failure_frames)
            if srs >= cfg.severe_to_degraded:
                return (PerceptionState.DEGRADED, "severe_to_degraded",
                        cfg.severe_to_degraded_frames)

        else:  # PERCEPTION_FAILURE
            if srs >= cfg.failure_to_severe:
                return (PerceptionState.SEVERE, "failure_to_severe",
                        cfg.failure_to_severe_frames)

        return None

    def update(self, srs: float, empty: bool = False,
               occluded: bool = False) -> PerceptionStateResult:
        """
        Advance one frame.

        ``occluded`` freezes the machine. A frame whose road is hidden behind
        traffic carries no evidence about segmentation quality in either
        direction, so it must not drive a transition or clear one in progress.
        On the recorded footage that case is 16-22% of frames.
        """
        cfg = self.config
        previous = self.state
        reason = ""

        if occluded:
            # An occluded frame says nothing about segmentation quality, so it
            # neither advances a pending transition nor resets one -- the
            # machine simply holds until the road is visible again.
            self.frames_in_state += 1
            return self._result(previous, srs, "occluded_no_evidence")

        if empty and cfg.empty_mask_is_immediate_failure:
            if self.state is not PerceptionState.PERCEPTION_FAILURE:
                self.state = PerceptionState.PERCEPTION_FAILURE
                self.frames_in_state = 0
                reason = "empty_mask_immediate_failure"
            else:
                self.frames_in_state += 1
                reason = "empty_mask"
            self._pending, self._pending_count = None, 0
            return self._result(previous, srs, reason)

        candidate = self._candidate(srs)
        if candidate is None:
            self._pending, self._pending_count = None, 0
            self.frames_in_state += 1
            reason = "hold"
            return self._result(previous, srs, reason)

        target, name, needed = candidate
        if self._pending == name:
            self._pending_count += 1
        else:
            self._pending, self._pending_count = name, 1

        if self._pending_count >= needed:
            self.state = target
            self.frames_in_state = 0
            self._pending, self._pending_count = None, 0
            reason = name
        else:
            self.frames_in_state += 1
            reason = f"{name}_pending_{self._pending_count}/{needed}"

        return self._result(previous, srs, reason)

    def _result(self, previous: PerceptionState, srs: float,
                reason: str) -> PerceptionStateResult:
        cfg = self.config
        key = self.state.name
        return PerceptionStateResult(
            state=self.state,
            previous=previous,
            changed=self.state is not previous,
            srs=float(srs),
            frames_in_state=self.frames_in_state,
            pending=self._pending,
            pending_count=self._pending_count,
            speed_scale=cfg.speed_scale.get(key, 1.0),
            lookahead_scale=cfg.lookahead_scale.get(key, 1.0),
            reason=reason,
        )

    def __repr__(self) -> str:
        return (f"PerceptionStateMachine({self.state}, "
                f"{self.frames_in_state} frames)")


class PerceptionMonitor:
    """
    The two halves together, which is how callers want them.

        monitor = PerceptionMonitor()
        state = monitor.update(da_mask, ll_mask, detections)
        speed_cmd *= state.speed_scale
    """

    def __init__(self, srs_config: Optional[SRSConfig] = None,
                 state_config: Optional[PerceptionStateConfig] = None):
        self.srs = SegmentationReliability(srs_config)
        self.machine = PerceptionStateMachine(state_config)
        self.last: Optional[SRSResult] = None

    def reset(self) -> None:
        self.srs.reset()
        self.machine.reset()
        self.last = None

    def update(self, da_mask: np.ndarray,
               ll_mask: Optional[np.ndarray] = None,
               detections: Optional[List[dict]] = None,
               confidence: Optional[float] = None) -> PerceptionStateResult:
        self.last = self.srs.update(da_mask, ll_mask, detections, confidence)
        return self.machine.update(self.last.srs, empty=self.last.empty_mask,
                                   occluded=self.last.occluded)

    def __repr__(self) -> str:
        return f"PerceptionMonitor({self.machine.state}, {self.last})"
