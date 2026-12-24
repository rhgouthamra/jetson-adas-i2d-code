"""
Class-agnostic obstacle assessment: geometry decides, not the label.

The shipped pipeline gated obstacles on a COCO class whitelist -- car, truck,
bus, motorcycle, bicycle, person, rider. On a road that is a reasonable prior.
On an indoor RC track it is a silent failure: the obstacles are boxes, bottles
and chairs, YOLO detects them perfectly well, and the safety logic then drops
them before they reach the TTC estimator. A detected cardboard box produced
nine collisions in simulation with no brake event at all.

So the label stops being the gatekeeper:

    detection (any class)
        -> validity gate      is this box physically plausible?
        -> ground projection  where does it touch the floor?
        -> corridor test      is that inside the path the vehicle will take?
        -> threat             how close, closing how fast, confirmed how often?
        -> response           ignore / monitor / slow / brake

Two consequences of dropping the whitelist are worth stating plainly, because
they are the price of the change.

First, every false positive now reaches the safety logic. The whitelist was
doing accidental duty as a false-positive filter. Its replacement has to be
explicit: a plausibility gate on the box itself, a geometric gate that discards
anything outside the driving corridor, and N-of-M confirmation before braking.
Those are better filters, because they reject things for reasons that are
actually about collision risk.

Second, ranging can no longer assume an object height. A person is 1.7 m and a
bottle is 0.25 m, and without the class there is no way to tell which. So range
comes from where the box MEETS THE GROUND, projected through the same
homography the path uses. That needs no class prior, and it degrades in a way
that is easy to detect: an object that is floating, or whose base is occluded,
projects to an implausible distance rather than a subtly wrong one.

Time-to-collision stays with ``TTCEstimator``, which measures the growth of the
box in the image. That quantity is already class-agnostic and, unlike range
from ground contact, does not depend on the homography being calibrated.
Between them the two are complementary: scale growth gives time without
calibration, ground contact gives distance without an object model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class ThreatLevel(Enum):
    """What a single obstacle warrants. Ordered by severity."""

    IGNORE = 0
    """Outside the corridor, or too far to matter."""

    MONITOR = 1
    """Inside the corridor but distant; keep tracking, take no action."""

    CAUTION = 2
    """Approaching, or laterally close. Reduce speed."""

    BRAKE = 3
    """Confirmed, in the corridor, and either close or closing fast."""

    def __str__(self) -> str:
        return self.name


@dataclass
class AssessorConfig:
    """Thresholds. Metric wherever possible, so they transfer to the car."""

    # -- validity gate --------------------------------------------------------
    min_confidence: float = 0.35
    """Detector confidence floor. The only detector-supplied number used."""

    min_box_px: int = 10
    """Boxes smaller than this in either dimension are below the resolution at
    which a detector is reliable, whatever it claims."""

    max_box_area_frac: float = 0.80
    """A box covering most of the frame is a detector artefact, not an object."""

    max_aspect: float = 8.0
    """Extreme aspect ratios are almost always spurious. Generous, because a
    partly occluded object legitimately produces a sliver."""

    require_ground_contact: bool = True
    """Reject boxes whose base sits above the horizon: they cannot be resting
    on the ground, so their range cannot be recovered this way."""

    # -- geometry -------------------------------------------------------------
    corridor_half_width_m: float = 0.30
    """Half the lane. Set from the track, not guessed."""

    vehicle_half_width_m: float = 0.10
    """Half the car's width. Added to the corridor because the vehicle is not
    a point."""

    bumper_offset_m: float = 0.0
    """Distance from the CAMERA to the front bumper, metres.

    Ground-contact ranging measures from the camera, but every proximity
    threshold below is really asking "how much room do I have left", and the
    answer is bumper to obstacle -- not camera to obstacle. Leaving this at
    zero treats the front of the car as being wherever the camera is, which
    with a camera at the rear axle meant a nominal 0.45 m proximity brake
    stopping the bumper 4.1 cm from the obstacle. MEASURED, in
    ``demo_slow_stop``, and the reason this field exists.

    Defaults to zero so that callers that have not supplied a vehicle geometry
    keep their previous behaviour rather than silently changing it."""

    corridor_margin_m: float = 0.05
    """Extra clearance. Small: on a 0.6 m lane a generous margin makes
    everything relevant."""

    max_range_m: float = 5.0
    """Beyond this, ground-contact ranging is too ill-conditioned to use: near
    the horizon a pixel of error is metres of distance."""

    min_range_m: float = 0.10

    # -- threat ---------------------------------------------------------------
    brake_distance_m: float = 0.45
    """Proximity brake. Spec F2 requires one for an object that appears already
    close, before any TTC estimate can exist -- the shipped controller has no
    such path."""

    caution_distance_m: float = 1.00
    monitor_distance_m: float = 3.00

    brake_ttc_s: float = 1.2
    caution_ttc_s: float = 2.2

    # -- confirmation ---------------------------------------------------------
    confirm_hits: int = 3
    confirm_window: int = 4
    """N-of-M confirmation before braking, counted over FRAMES.

    Chosen from measurement, not taste. Removing the class whitelist sends every
    spurious detection to the safety logic, and the corridor gate turns out not
    to filter it much: of 4553 boxes from the simulator's false-positive model,
    74% projected inside the driving corridor. Confirmation is therefore the
    main defence, so it was swept against the two things that matter -- how
    often noise triggers a stop, and how much braking it delays:

        N-of-M    false brakes      brake latency
        2-of-3    0.77%  (13.8/min)   64 frames
        3-of-4    0.00%  ( 0.0/min)   64 frames
        3-of-5    0.07%  ( 1.2/min)   64 frames
        4-of-5    0.00%  ( 0.0/min)   64 frames

    3-of-4 removes the false brakes outright and costs nothing, because the
    latency is set by the obstacle arriving inside brake range rather than by
    the confirmation window -- every setting braked at the same gap. That gap
    was quoted as 0.49 m when this was measured; the figure is a REAR-AXLE
    distance and the true bumper clearance at the time was 4.1 cm. The
    comparison between confirmation settings is unaffected, since all four saw
    the same geometry, but the absolute number should not be reused.
    2-of-3, the value the earlier plan proposed, would have stopped the vehicle
    about fourteen times a minute on noise alone.

    Note that 3-of-5 is worse than 3-of-4: a longer window gives scattered hits
    more room to accumulate. Wider is not safer."""

    release_frames: int = 3
    """Consecutive clear frames before a confirmed threat is released. Braking
    engages quickly and lets go slowly."""

    max_ground_jump_m: float = 0.35
    """How far a tracked obstacle's ground contact point may move between
    frames and still count towards confirmation.

    A physical object moves at most (closing speed x frame period) plus the
    ranging error, which at 1.5 m/s and 30 Hz is about 5 cm plus noise. A
    detector artefact re-firing nearby can match by box overlap while its
    implied ground position jumps around, because the box height is unstable.
    Requiring positional consistency separates the two using information the
    class label never carried."""


@dataclass
class ObstacleAssessment:
    """One detection, assessed."""

    box: Tuple[int, int, int, int]
    confidence: float
    class_name: str
    """Carried for display and logging only. It does not affect any decision."""

    valid: bool = False
    reject_reason: str = ""

    ground_x: float = float("nan")
    ground_y: float = float("nan")
    bumper_x: float = float("nan")
    """``ground_x`` moved to the front bumper. The distance the proximity
    ladder reasons about; ``ground_x`` stays the raw sensor measurement so
    range validity and the frame-to-frame jump test are unaffected."""
    distance_m: float = float("inf")
    lateral_offset_m: float = float("nan")
    """Signed offset from the planned path at the obstacle's range, metres,
    positive to the left."""

    in_corridor: bool = False
    clearance_m: float = float("inf")
    """How far the obstacle sits outside the corridor. Zero when inside."""

    ttc_s: float = float("inf")
    hits: int = 0
    confirmed: bool = False
    threat: ThreatLevel = ThreatLevel.IGNORE
    reason: str = ""

    @property
    def key(self) -> Tuple[int, int, int, int]:
        return self.box


@dataclass
class AssessmentResult:
    """The frame's verdict."""

    obstacles: List[ObstacleAssessment] = field(default_factory=list)
    threat: ThreatLevel = ThreatLevel.IGNORE
    closest: Optional[ObstacleAssessment] = None
    speed_scale: float = 1.0
    reason: str = "clear"

    @property
    def should_brake(self) -> bool:
        return self.threat is ThreatLevel.BRAKE

    def in_corridor(self) -> List[ObstacleAssessment]:
        return [o for o in self.obstacles if o.in_corridor]


class ObstacleAssessor:
    """
        assessor = ObstacleAssessor(camera, AssessorConfig())
        result = assessor.assess(detections, path, ttc_result)
        speed_cmd *= result.speed_scale

    Stateful: confirmation counts persist between frames, keyed by track
    identity where the TTC estimator can supply one and by box overlap
    otherwise.
    """

    def __init__(self, camera, config: Optional[AssessorConfig] = None):
        self.camera = camera
        self.config = config or AssessorConfig()
        self.reset()

    def reset(self) -> None:
        self._history: Dict[int, List[bool]] = {}
        self._clear_streak: Dict[int, int] = {}
        self._next_id = 0
        self._tracks: Dict[int, Tuple[float, float, float, float]] = {}
        self._ground: Dict[int, Tuple[float, float]] = {}

    # -- validity -------------------------------------------------------------

    def _validate(self, det: dict, assessment: ObstacleAssessment) -> bool:
        """Physical plausibility, with no reference to the class label."""
        cfg = self.config
        x1, y1, x2, y2 = (det["x1"], det["y1"], det["x2"], det["y2"])
        w, h = x2 - x1, y2 - y1

        if det.get("confidence", 0.0) < cfg.min_confidence:
            assessment.reject_reason = "below confidence floor"
            return False
        if w < cfg.min_box_px or h < cfg.min_box_px:
            assessment.reject_reason = "box below detector resolution"
            return False

        frame = self.camera.config.image_width * self.camera.config.image_height
        if (w * h) / float(frame) > cfg.max_box_area_frac:
            assessment.reject_reason = "box covers most of the frame"
            return False

        aspect = max(w / max(h, 1), h / max(w, 1))
        if aspect > cfg.max_aspect:
            assessment.reject_reason = f"implausible aspect {aspect:.1f}"
            return False

        if cfg.require_ground_contact and y2 <= self.camera.horizon_v():
            assessment.reject_reason = "base above the horizon"
            return False
        return True

    # -- geometry -------------------------------------------------------------

    def _ground_point(self, det: dict) -> Optional[Tuple[float, float]]:
        """
        Where the detection meets the floor, in vehicle-frame metres.

        Uses the bottom-centre of the box and the same ground homography the
        path uses. No object height is assumed, which is what makes this work
        without a class.
        """
        u = (det["x1"] + det["x2"]) / 2.0
        v = float(det["y2"])
        xy, ok = self.camera.image_to_ground(np.array([[u, v]]))
        if not ok[0] or not np.all(np.isfinite(xy[0])):
            return None
        return float(xy[0, 0]), float(xy[0, 1])

    def _corridor_offset(self, path, x: float, y: float) -> float:
        """
        Signed lateral offset of a ground point from the planned path.

        Compared against the path the vehicle will actually drive rather than
        against the image centre, so an obstacle beside a bend is correctly
        judged as off-path instead of dead ahead.
        """
        if path is not None and getattr(path, "is_valid", False):
            if path.X[0] <= x <= path.X[-1]:
                return y - float(np.interp(x, path.X, path.Y))
            # Beyond the observed path, extrapolate along its final heading
            # rather than pretending the road stays straight.
            if x > path.X[-1] and len(path.X) >= 2:
                dx = path.X[-1] - path.X[-2]
                dy = path.Y[-1] - path.Y[-2]
                slope = dy / dx if abs(dx) > 1e-6 else 0.0
                return y - (path.Y[-1] + slope * (x - path.X[-1]))
        return y

    # -- identity -------------------------------------------------------------

    def _identify(self, box: Tuple[float, float, float, float]) -> int:
        """Match a box to a running identity so confirmation can accumulate."""
        best_id, best_iou = None, 0.0
        for tid, prev in self._tracks.items():
            iou = _iou(box, prev)
            if iou > best_iou:
                best_id, best_iou = tid, iou
        if best_id is not None and best_iou >= 0.3:
            self._tracks[best_id] = box
            return best_id
        tid = self._next_id
        self._next_id += 1
        self._tracks[tid] = box
        return tid

    # -- main entry point -----------------------------------------------------

    def assess(self, detections: Sequence[dict], path=None,
               ttc_result=None) -> AssessmentResult:
        """
        Assess one frame's detections.

        Args:
            detections: raw detector output, any classes.
            path: the planned path, for the corridor test. Without it the
                corridor is taken as straight ahead, which is correct on a
                straight and conservative on a bend.
            ttc_result: optional TTCEstimator output, used to attach a
                time-to-collision to matching boxes.
        """
        cfg = self.config
        result = AssessmentResult()

        ttc_by_box = {}
        if ttc_result is not None:
            for track in getattr(ttc_result, "all_tracked", []):
                bbox = getattr(track, "bbox", None)
                if bbox is not None:
                    ttc_by_box[tuple(int(round(c)) for c in bbox)] = track.ttc

        seen = set()
        for det in detections or []:
            box = (int(det["x1"]), int(det["y1"]),
                   int(det["x2"]), int(det["y2"]))
            a = ObstacleAssessment(box=box,
                                   confidence=float(det.get("confidence", 0.0)),
                                   class_name=str(det.get("class_name", "?")))

            if not self._validate(det, a):
                result.obstacles.append(a)
                continue

            ground = self._ground_point(det)
            if ground is None:
                a.reject_reason = "no ground intersection"
                result.obstacles.append(a)
                continue

            a.ground_x, a.ground_y = ground
            a.bumper_x = a.ground_x - cfg.bumper_offset_m
            a.distance_m = float(math.hypot(a.ground_x, a.ground_y))
            if not (cfg.min_range_m <= a.ground_x <= cfg.max_range_m):
                a.reject_reason = f"range {a.ground_x:.2f} m outside usable band"
                result.obstacles.append(a)
                continue

            a.valid = True
            a.lateral_offset_m = self._corridor_offset(path, a.ground_x,
                                                       a.ground_y)
            half = (cfg.corridor_half_width_m + cfg.vehicle_half_width_m
                    + cfg.corridor_margin_m)
            a.in_corridor = abs(a.lateral_offset_m) <= half
            a.clearance_m = max(0.0, abs(a.lateral_offset_m) - half)
            a.ttc_s = ttc_by_box.get(box, float("inf"))

            tid = self._identify(box)
            seen.add(tid)

            # A hit requires the obstacle to be in the corridor AND to have
            # stayed where a physical object could have stayed.
            previous = self._ground.get(tid)
            consistent = True
            if previous is not None:
                jump = math.hypot(a.ground_x - previous[0],
                                  a.ground_y - previous[1])
                consistent = jump <= cfg.max_ground_jump_m
                if not consistent:
                    a.reason = f"ground point jumped {jump:.2f} m"
            self._ground[tid] = (a.ground_x, a.ground_y)

            hits = self._history.setdefault(tid, [])
            hits.append(a.in_corridor and consistent)
            del hits[:-cfg.confirm_window]
            a.hits = sum(hits)
            a.confirmed = a.hits >= cfg.confirm_hits

            a.threat, a.reason = self._threat(a)
            result.obstacles.append(a)

        # Identities not seen this frame record a miss, so the confirmation
        # window counts FRAMES rather than detections. Counting detections
        # would make confirmation independent of how sparse they are, which is
        # precisely the information the window exists to capture.
        for tid in list(self._history):
            if tid in seen:
                self._clear_streak[tid] = 0
                continue
            hits = self._history[tid]
            hits.append(False)
            del hits[:-cfg.confirm_window]
            self._clear_streak[tid] = self._clear_streak.get(tid, 0) + 1
            if self._clear_streak[tid] >= cfg.release_frames:
                self._history.pop(tid, None)
                self._tracks.pop(tid, None)
                self._clear_streak.pop(tid, None)
                self._ground.pop(tid, None)

        actionable = [o for o in result.obstacles if o.valid]
        if actionable:
            worst = max(actionable, key=lambda o: (o.threat.value, -o.distance_m))
            result.threat = worst.threat
            result.reason = worst.reason
            in_path = [o for o in actionable if o.in_corridor]
            if in_path:
                result.closest = min(in_path, key=lambda o: o.ground_x)

        result.speed_scale = {
            ThreatLevel.IGNORE: 1.0,
            ThreatLevel.MONITOR: 1.0,
            ThreatLevel.CAUTION: 0.4,
            ThreatLevel.BRAKE: 0.0,
        }[result.threat]
        return result

    def _threat(self, a: ObstacleAssessment) -> Tuple[ThreatLevel, str]:
        """
        The ladder. Geometry first, then dynamics, then confirmation.

        Ordered so that an obstacle outside the corridor cannot reach BRAKE
        however close it is. A wall 20 cm to the side of a car driving parallel
        to it is not an emergency, and treating it as one makes a narrow track
        undriveable.
        """
        cfg = self.config
        if not a.in_corridor:
            if a.clearance_m < 0.10 and a.bumper_x < cfg.caution_distance_m:
                return ThreatLevel.CAUTION, (
                    f"{a.clearance_m * 100:.0f} cm outside the corridor at "
                    f"{a.bumper_x:.2f} m")
            return ThreatLevel.IGNORE, "outside the corridor"

        if a.bumper_x > cfg.monitor_distance_m:
            return ThreatLevel.MONITOR, f"in path at {a.bumper_x:.2f} m"

        close = a.bumper_x <= cfg.brake_distance_m
        closing = a.ttc_s <= cfg.brake_ttc_s

        if (close or closing) and a.confirmed:
            why = "proximity" if close else f"TTC {a.ttc_s:.2f} s"
            return ThreatLevel.BRAKE, f"{why} at {a.bumper_x:.2f} m, confirmed"
        if close or closing:
            # A single sighting is not enough even to slow for. Under a heavy
            # false-positive load, reacting to first sightings cost 45% of
            # frames in CAUTION and nearly half the mean speed, for detections
            # that never confirmed. Two sightings keeps the response one frame
            # ahead of the brake for anything real.
            if a.hits >= 2:
                return ThreatLevel.CAUTION, (
                    f"unconfirmed ({a.hits}/{cfg.confirm_window}) at "
                    f"{a.ground_x:.2f} m")
            return ThreatLevel.MONITOR, (
                f"single sighting at {a.ground_x:.2f} m")
        if (a.bumper_x <= cfg.caution_distance_m
                or a.ttc_s <= cfg.caution_ttc_s):
            return ThreatLevel.CAUTION, f"approaching, {a.ground_x:.2f} m"
        return ThreatLevel.MONITOR, f"in path at {a.ground_x:.2f} m"

    def __repr__(self) -> str:
        return f"ObstacleAssessor({len(self._history)} tracked identities)"


def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = ((ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter)
    return float(inter / union) if union > 0 else 0.0
