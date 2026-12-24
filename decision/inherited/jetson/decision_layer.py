"""
decision_layer.py -- the project's decision-and-control layer as a per-frame node for the car.

WHAT THIS IS
    The per-frame control step of ``sim/run_sim.py::Simulation.run`` (validated 22 Sep 2026, see
    ``sim/validated_config.py``), lifted out of the simulator so it can run on real perception output.
    Every decision is made by the ORIGINAL, UNMODIFIED project modules:

        masks + boxes -> PerceptionMonitor (reliability, 4 states)
                      -> CenterlineExtractor (lane centre, nearest-line-from-the-right rule)
                      -> HomographyPathProvider (ground-plane path, quadratic fit)
                      -> TTCEstimator (Kalman on s = 1/h)
                      -> ObstacleAssessor (corridor, IGNORE/MONITOR/CAUTION/BRAKE)
                      -> OvertakePlanner (LANE_KEEP/SHIFT_OUT/PASSING/SHIFT_BACK/REFUSED, tapered shift)
                      -> PurePursuitController (delta = atan(2 L sin(alpha) / l), v = sqrt(a_lat/|k|))
                      -> v* = v_pp * min(sigma_perc, sigma_threat)

    The statements between those calls are copied from ``Simulation.run``/``_overtake``/
    ``_adjacent_lane_seen``/``_adjacent_lane_blocked``/``_crossing_step``/``_derived_config``. Only two
    things are substituted, because a real car has no simulator objects:
      * ``scenario.track`` (lane width, adjacent side)  ->  ``CarConfig`` (measured on the real track)
      * ``self.vehicle.state.speed``                     ->  ``speed_mps`` argument (the caller supplies
        its best speed estimate: encoder telemetry when it exists, otherwise the last applied command).
    ``tests/test_decision_equivalence.py`` runs the simulator and this class side by side on the same
    frames and requires identical steering and speed, which is the evidence that nothing was re-invented.

UNITS AND SIGNS (as in the project code)
    steer_rad   road-wheel angle, radians, positive = LEFT   (sim.pure_pursuit convention)
    speed_mps   commanded forward speed, m/s, >= 0
    The conversion to the UART protocol (degrees, positive = RIGHT; km/h; brake %; flags) lives in
    ``command_mapper.py`` so that this file contains no protocol knowledge.
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

# The project's decision code, unmodified. DECISION_SRC may point elsewhere on the Jetson.
_SRC = os.environ.get("DECISION_SRC",
                      os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "decision_src"))
if _SRC not in sys.path:
    sys.path.insert(0, os.path.abspath(_SRC))

from centerline_extractor import CenterlineConfig, CenterlineExtractor  # noqa: E402
from obstacle_assessor import AssessorConfig, ObstacleAssessor, ThreatLevel  # noqa: E402
from overtake_planner import OvertakeConfig, OvertakePlanner  # noqa: E402
from perception_state import PerceptionMonitor  # noqa: E402
from ttc_estimator import TTCConfig, TTCEstimator  # noqa: E402
from sim.camera import VirtualCamera, imx219  # noqa: E402
from sim.path_provider import HomographyPathProvider  # noqa: E402
from sim.pure_pursuit import PurePursuitConfig, PurePursuitController  # noqa: E402

MASK_W, MASK_H = 640, 384          # TwinLiteNet+ output size = the control stack's image frame


@dataclass
class CarConfig:
    """Everything the simulator took from ``Scenario``/``VehicleConfig``/``CameraConfig``.

    Defaults are the values of the validated configuration (sim/validated_config.py, 22 Sep 2026).
    Values marked MEASURE must be measured on the real car and track before a driving test; the
    software path is complete without them, the geometry is not."""

    lane_width_m: float = 0.46        # MEASURE on the track (validated demo road: 0.46 m)
    adjacent_side: str = "left"       # "left", "right" or "" (single lane -> overtaking disabled)
    camera_mode: str = "1640x1232"    # IMX219 binned full-FOV mode (sim.camera.IMX219_MODES)
    mount_height_m: float = 0.20      # MEASURE: optical centre above the floor
    pitch_deg: float = 8.0            # MEASURE: downward tilt
    camera_x_offset_m: float = 0.0    # MEASURE: camera ahead of the vehicle origin (rear axle)
    wheelbase_m: float = 0.26         # report Table 6-2
    front_overhang_m: float = 0.11    # validated: body_front = 0.26 + 0.11 = 0.37 m
    max_range_m: float = 5.0          # HomographyPathProvider range, as in the simulator
    v_max_mps: float = 1.2            # PurePursuitConfig default used in the validation.
    #   For the real car run_adas.py passes --v-max 0.30 (report Table 6-2 operating speed; the
    #   motors top out near 0.52 m/s at 12 V). Only the speed cap changes; the laws do not.
    fps: float = 30.0                 # nominal frame rate (dt for the planner; TTC uses real timestamps)

    @property
    def body_front_m(self) -> float:
        return self.wheelbase_m + self.front_overhang_m

    @property
    def half_width_m(self) -> float:
        return self.lane_width_m / 2.0


@dataclass
class DecisionOutput:
    """One decision. ``valid`` False means the controller had no usable path this frame."""
    t_capture: float = 0.0
    steer_rad: float = 0.0            # positive = LEFT
    speed_mps: float = 0.0            # after perception/threat scaling
    speed_pp_mps: float = 0.0         # Pure Pursuit curvature-limited speed, before scaling
    valid: bool = False
    threat: str = "IGNORE"            # ThreatLevel name
    perception_state: str = "NORMAL"
    perception_should_stop: bool = False
    planner_state: str = "LANE_KEEP"
    planner_reason: str = ""
    safety_state: str = "NORMAL"      # NORMAL / SLOW / EMERGENCY_BRAKE / PERCEPTION_FAILURE / HOLD
    speed_scale_perception: float = 1.0
    speed_scale_threat: float = 1.0
    lateral_offset_m: float = 0.0
    pursuit_reason: str = ""
    closest_distance_m: float = float("inf")
    closest_ttc_s: float = float("inf")
    control_ms: float = 0.0

    @property
    def steer_deg(self) -> float:
        return math.degrees(self.steer_rad)


class DecisionLayer:
    """``step()`` once per perception frame, exactly as ``Simulation.run`` does once per sim step."""

    ADJACENT_FREE_FRAC = 0.10          # = Simulation.ADJACENT_FREE_FRAC (validated)

    def __init__(self, car: Optional[CarConfig] = None):
        self.car = car or CarConfig()
        c = self.car
        self.dt = 1.0 / float(c.fps)
        self.camera = VirtualCamera(imx219(c.camera_mode, mount_height=c.mount_height_m,
                                           pitch_deg=c.pitch_deg, x_offset=c.camera_x_offset_m))
        self.pursuit = PurePursuitController(PurePursuitConfig(wheelbase=c.wheelbase_m,
                                                               v_max=c.v_max_mps))
        self.provider = HomographyPathProvider(self.camera, max_range_m=c.max_range_m,
                                               lane_width_m=c.lane_width_m)
        self.extractor = CenterlineExtractor(self._derived_config())
        self.ttc = TTCEstimator(TTCConfig())
        self.perception = PerceptionMonitor()
        self.assessor = ObstacleAssessor(self.camera, AssessorConfig(
            corridor_half_width_m=c.half_width_m,
            bumper_offset_m=(c.body_front_m - self.camera.config.x_offset)))
        self.overtake = OvertakePlanner(OvertakeConfig(lane_width_m=c.lane_width_m))
        self.overtake_enabled = bool(c.adjacent_side)
        self.adjacent_sign = 1.0 if c.adjacent_side == "left" else -1.0
        self.reset()

    # -- lifecycle ---------------------------------------------------------------------------
    def reset(self) -> None:
        self.perception.reset()
        self.assessor.reset()
        self.pursuit.reset()
        self.overtake.reset()
        self.extractor.reset()
        self.ttc.reset()
        self._prev_y0 = None
        self._y0_hist: List[float] = []

    # -- copied from Simulation ---------------------------------------------------------------
    def _derived_config(self) -> CenterlineConfig:
        lane = self.car.lane_width_m
        rows = self.camera.recommended_scan_rows(lane)
        bottom, top = self.camera.lane_width_model(lane)
        slope, horizon = self.camera.lane_width_slope(lane)
        return CenterlineConfig(
            scan_row_fractions=rows or (0.80, 0.70, 0.60, 0.50, 0.40),
            expected_lane_width_bottom_px=max(int(bottom), 40),
            expected_lane_width_top_px=max(int(top), 20),
            lane_width_slope_px=slope,
            horizon_row_px=horizon,
            min_lane_width_px=30,
            max_lane_width_px=620,
            num_lanes=2 if self.car.adjacent_side else 1,
        )

    def _adjacent_lane_seen(self, centerline) -> bool:
        mask = getattr(centerline, "ego_component_mask", None)
        if mask is None:
            return False
        row = int(0.62 * self.camera.config.image_height)
        if not (0 <= row < mask.shape[0]):
            return False
        cols = np.where(mask[row, :] > 0)[0]
        if len(cols) < 8:
            return False
        expected = self.camera.lane_width_px_at_row(row, self.car.lane_width_m)
        if expected <= 1.0:
            return False
        return (cols.max() - cols.min()) >= 1.6 * expected

    def _adjacent_lane_blocked(self, da, gap_m: float) -> Optional[bool]:
        if da is None:
            return None
        mh, mw = da.shape[:2]
        sx = mw / float(self.camera.config.image_width)
        sy = mh / float(self.camera.config.image_height)
        lane = self.car.lane_width_m
        uv, ok = self.camera.ground_to_image(np.array([[gap_m, self.adjacent_sign * lane]]))
        if not ok[0] or not np.all(np.isfinite(uv[0])):
            return None
        half = self.camera.lane_width_px_at_row(uv[0, 1], lane) * sx / 2.0
        row = int(round(uv[0, 1] * sy))
        c0 = int(round(uv[0, 0] * sx - half))
        c1 = int(round(uv[0, 0] * sx + half))
        if not (0 <= row < mh):
            return None
        c0, c1 = max(0, c0), min(mw, c1)
        if c1 - c0 < 8:
            return None
        window = da[row, c0:c1] > 0
        return bool(window.mean() < self.ADJACENT_FREE_FRAC)

    def _overtake(self, assessment, centerline, da, speed_mps: float):
        if not self.overtake_enabled:
            return self.overtake.update(
                dt=self.dt, obstacle_ahead=False, obstacle_range_m=float("inf"),
                adjacent_lane_available=False, adjacent_lane_occupied=False,
                speed_mps=speed_mps, adjacent_side_sign=self.adjacent_sign)
        lane = self.car.lane_width_m
        blocking = [o for o in assessment.obstacles if o.valid and o.in_corridor]
        nearest = min((o.distance_m for o in blocking), default=float("inf"))
        target = self.adjacent_sign * lane
        cfg = self.overtake.config
        gap = max(cfg.min_gap_range_m,
                  (0.0 if nearest == float("inf") else nearest) + cfg.gap_lookahead_m)
        occupied = any(o.valid and abs(o.lateral_offset_m - target) < lane / 2.0
                       and o.distance_m <= gap for o in assessment.obstacles)
        blocked = self._adjacent_lane_blocked(da, gap)
        if blocked:
            occupied = True
        nearby = any(o.valid and o.distance_m <= cfg.commit_range_m for o in assessment.obstacles)
        return self.overtake.update(
            dt=self.dt, obstacle_ahead=bool(blocking), obstacle_range_m=nearest,
            adjacent_lane_available=self._adjacent_lane_seen(centerline),
            adjacent_lane_occupied=occupied, speed_mps=speed_mps,
            adjacent_side_sign=self.adjacent_sign, obstacle_nearby=nearby)

    def _crossing_step(self, y0: float, lane_w: float) -> bool:
        self._y0_hist.append(float(y0))
        if len(self._y0_hist) > 5:
            self._y0_hist.pop(0)
        h = self._y0_hist
        if len(h) < 5:
            return False
        base = sorted(h[0:3])[1]
        d3, d4 = h[3] - base, h[4] - base
        if d3 * d4 <= 0.0:
            return False
        if min(abs(d3), abs(d4)) <= 0.35 * lane_w:
            return False
        self._y0_hist = [float(y0)]
        return True

    # -- the per-frame step (Simulation.run, control part) -----------------------------------
    def step(self, da: np.ndarray, ll: np.ndarray, detections: List[Dict],
             t_capture: float, speed_mps: float) -> DecisionOutput:
        """da/ll: uint8 (384, 640) 0/1 masks. detections: dicts x1,y1,x2,y2,confidence,class_id,
        class_name in the SAME 640x384 frame. t_capture: capture time, s (TTC differentiates it).
        speed_mps: current forward speed estimate."""
        t0 = time.perf_counter()
        perception = self.perception.update(da, ll, detections)
        centerline = self.extractor.extract(da, ll, detections)
        path = self.provider.from_centerline(centerline, da_mask=da)
        ttc_result = self.ttc.update(detections, da, timestamp=t_capture)
        assessment = self.assessor.assess(detections, path, ttc_result)

        overtake = self._overtake(assessment, centerline, da, speed_mps)
        if self.extractor.config.num_lanes > 1:
            lane_w = self.car.lane_width_m
            y0 = float(path.Y[0]) if len(path) else None
            if y0 is not None and self._crossing_step(y0, lane_w):
                self.overtake.note_crossing()
            self._prev_y0 = y0
            path = path.shifted(self.adjacent_sign * overtake.lateral_offset_m,
                                taper_m=self.overtake.config.taper_m)
        else:
            path = path.shifted(overtake.lateral_offset_m)

        command = self.pursuit.compute(path, speed=speed_mps,
                                       lookahead_scale=perception.lookahead_scale)
        steer = command.steer_rad if command.is_valid else 0.0
        speed_pp = command.target_speed if command.is_valid else 0.0
        speed = speed_pp * min(perception.speed_scale, assessment.speed_scale)

        safety_state = {ThreatLevel.IGNORE: "NORMAL", ThreatLevel.MONITOR: "NORMAL",
                        ThreatLevel.CAUTION: "SLOW",
                        ThreatLevel.BRAKE: "EMERGENCY_BRAKE"}[assessment.threat]
        if perception.should_stop:
            safety_state = "PERCEPTION_FAILURE"
        elif not command.is_valid and assessment.threat is ThreatLevel.IGNORE:
            safety_state = "HOLD"

        closest = assessment.closest
        return DecisionOutput(
            t_capture=t_capture, steer_rad=float(steer), speed_mps=float(speed),
            speed_pp_mps=float(speed_pp), valid=bool(command.is_valid),
            threat=assessment.threat.name, perception_state=perception.state.name,
            perception_should_stop=bool(perception.should_stop),
            planner_state=overtake.state.value, planner_reason=overtake.reason,
            safety_state=safety_state, speed_scale_perception=float(perception.speed_scale),
            speed_scale_threat=float(assessment.speed_scale),
            lateral_offset_m=float(overtake.lateral_offset_m), pursuit_reason=command.reason,
            closest_distance_m=float(closest.distance_m) if closest else float("inf"),
            closest_ttc_s=float(closest.ttc_s) if closest else float("inf"),
            control_ms=(time.perf_counter() - t0) * 1e3)


def scale_detections(dets: List[Dict], frame_w: int, frame_h: int) -> List[Dict]:
    """Detections from the perception pipeline are in camera-frame pixels; the control stack works
    in the 640x384 mask frame (PerceptionFrame contract). Plain resize, no crop -- the same mapping
    the pipeline uses to make the masks (cv2.resize to 640x384)."""
    sx, sy = MASK_W / float(frame_w), MASK_H / float(frame_h)
    out = []
    for d in dets:
        out.append({"x1": float(d["x1"]) * sx, "y1": float(d["y1"]) * sy,
                    "x2": float(d["x2"]) * sx, "y2": float(d["y2"]) * sy,
                    "confidence": float(d["confidence"]), "class_id": int(d["class_id"]),
                    "class_name": str(d.get("class_name", d["class_id"]))})
    return out
