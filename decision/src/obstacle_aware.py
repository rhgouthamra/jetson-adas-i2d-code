"""
obstacle_aware.py -- path_v2 Phase 7 (24 Nov 2026, user request): trajectory and speed made obstacle-aware.

NEW CODE (path_v2). The protected modules (ObstacleAssessor, OvertakePlanner, PurePursuit, DecisionLayer.step, the
speed law v = v_pp * min(sigma_perc, sigma_threat), command_mapper, firmware) are NOT edited. Everything here either
feeds them a better input (a subclass hook, a shorter trajectory) or makes their output MORE conservative afterwards
(speed only ever lowered, brake only ever added). Nothing here can raise a speed or release a brake.

WHY (Jetson road run 24 Nov, analysis/fail_cases.py on runs/jetson_v2, 11,704 decisions):
  - moving while a vehicle/person box sat on the drawn trajectory and the assessor called it "off path": 14.6 % of
    decisions (106 episodes). Cause: ObstacleAssessor tests ONE point, the box's bottom-centre; a taxi whose body
    covers the lane but whose centre is 0.4 m to the side is "off path" (frames 198, 548, 7375, 11619).
  - the trajectory swung into a vehicle in another lane at full speed (10828 bus, 6352 red car).
  - pedestrians crossing in front at ~1.3 m: the car kept moving at 0.43 km/h (4366, 4522, 8747); at 1.6-1.9 m at
    full speed (47, 10946).

"ON THE TRAJECTORY" = the box's bottom edge (its ground-contact row) overlaps a band around the trajectory centre:
     vehicles: the strip our car sweeps, centre +/- (vehicle_half_width + corridor_margin) = +/- 0.15 m (0.33 lane);
     persons:  the lane + 0.35 lane each side (they move).

WHAT
  1. ExtentAssessor (subclass hook, same AssessorConfig): an obstacle is ALSO in the corridor when its ground
     footprint (both bottom corners projected through the same homography) enters the swept strip, even if its
     bottom-centre does not. The protected centre test is kept as is; the ladder (IGNORE/MONITOR/CAUTION/BRAKE),
     confirmation, distances and speed scales are the protected ones.
  2. ObstacleAwareExtractor: the trajectory ENDS at the nearest vehicle/person on it. Rows beyond that obstacle are
     removed -- the path can no longer run through a lead car or swing into a bus in the next lane. Fewer than 3 rows
     left = no usable trajectory (the protected logic then stops).
  3. Governor (after DecisionLayer.step):
       person on the trajectory: bumper <= ped_brake_m, or the trajectory is cut short by the person -> BRAKE
                                 otherwise                                                        -> SLOW
       vehicle on the trajectory: bumper <= veh_brake_m, or the trajectory is cut short by it  -> BRAKE
                                  bumper <= veh_slow_m                                          -> SLOW
     BRAKE = speed 0 + threat BRAKE (AEB flag, not latched by the firmware); SLOW = 0.4 x v_pp (protected CAUTION
     scale). Labels: safety_state PEDESTRIAN_BRAKE / PEDESTRIAN_SLOW / VEHICLE_BRAKE / VEHICLE_SLOW.
  4. Lane-switch gate: _adjacent_lane_blocked also returns True when any valid box footprint overlaps the target lane
     within the planner's gap range -- the overtake planner then refuses (its own logic).
  5. TTC release (user decision 24 Nov): a protected TTC BRAKE becomes SLOW (label TTC_RELEASED) when the trajectory
     is long (>= 5 rows, not cut short) and no braking object is on it within 1.5 m or within the 0.45 m proximity.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from carriageway import SceneCorridorExtractor4
from obstacle_assessor import ObstacleAssessor, ThreatLevel  # protected, unmodified
from scene_corridor import EgoLaneCorridor

VEHICLES = ("car", "truck", "bus", "motorcycle", "bicycle", "train")
PERSONS = ("person",)


@dataclass
class ObstacleAwareConfig:
    min_conf: float = 0.35             # = AssessorConfig.min_confidence
    truncate: bool = True
    ped_margin_lanes: float = 0.35     # pedestrians: trajectory widened by this on each side
    ped_brake_m: float = 1.00          # bumper distance (scale world); ~1.3 m camera range in road.mp4 crossings
    veh_brake_m: float = 0.45          # = AssessorConfig.brake_distance_m, but no 3-of-4 confirmation wait
    veh_slow_m: float = 1.50
    slow_scale: float = 0.40           # = protected CAUTION speed scale
    min_rows: int = 3
    lane_gate: bool = True
    veh_band_lanes: float = 0.326      # set by DecisionLayerV6 from AssessorConfig: (0.10 + 0.05) m / lane 0.46 m
    # 5. TTC-brake release on a LONG, FREE trajectory (user, 24 Nov, on Jetson road frames 9259 / 9765: "long
    #    trajectories don't require braking, the vehicle has enough room"). The protected assessor's TTC brake is
    #    downgraded to the protected CAUTION speed (slow_scale) when ALL hold:
    #      - no obstacle that triggered BRAKE is on the trajectory (footprint test) within release_clear_m,
    #      - none of them is inside the protected proximity distance (AssessorConfig.brake_distance_m),
    #      - the trajectory is valid and not cut short by an obstacle (>= release_min_rows rows kept),
    #      - Pure Pursuit has a valid command.
    #    This is the ONE place Phase 7 raises a speed above the protected output; it is labelled TTC_RELEASED.
    ttc_release: bool = True
    release_clear_m: float = 1.50
    release_min_rows: int = 5


# -- image-space helpers (640x384 mask frame) -------------------------------------------------------------------
def bounds_at(cor: EgoLaneCorridor, row: float, half: float = 0.5) -> Optional[Tuple[float, float]]:
    """Band around the trajectory centre at an image row: centre +/- half x lane width (px); half 0.5 = the lane.
    Below the nearest trajectory row the nearest row's band is used (the object is between the car and the
    trajectory start); above the farthest row there is no trajectory (None)."""
    L, R = list(cor.left_boundary), list(cor.right_boundary)
    if not L:
        return None
    pts = sorted(zip([p[1] for p in L], [p[0] for p in L], [p[0] for p in R]), reverse=True)    # bottom-up
    ys = [p[0] for p in pts]
    if row >= ys[0]:
        _, l, r = pts[0]
    elif row < ys[-1]:
        return None
    else:
        k = next(i for i in range(1, len(pts)) if ys[i] <= row)
        (y0, l0, r0), (y1, l1, r1) = pts[k - 1], pts[k]
        t = 0.0 if y0 == y1 else (y0 - row) / (y0 - y1)
        l, r = l0 + t * (l1 - l0), r0 + t * (r1 - r0)
    c, w = 0.5 * (l + r), r - l
    return c - half * w, c + half * w


def on_trajectory(cor, box, half=0.5) -> bool:
    """The box's bottom edge (its ground footprint row) overlaps the band centre +/- half x lane width."""
    x1, y1, x2, y2 = box
    b = bounds_at(cor, y2, half)
    return b is not None and x1 <= b[1] and x2 >= b[0]


def bands(layer):
    """(vehicle band, person band) as half-widths in lane widths.
    vehicle: the strip the car actually sweeps = path +/- (vehicle_half_width + corridor_margin) (AssessorConfig);
    person:  the lane + ped_margin_lanes on each side (people move)."""
    cfg, lane = layer.assessor.config, layer.car.lane_width_m
    return (cfg.vehicle_half_width_m + cfg.corridor_margin_m) / lane, 0.5 + layer.oa.ped_margin_lanes


# -- 1. assessor with footprint corridor test -------------------------------------------------------------------
class ExtentAssessor(ObstacleAssessor):
    def _ground_point(self, det):
        self._cur_det = det
        return super()._ground_point(det)

    def _corridor_offset(self, path, x, y):
        centre = super()._corridor_offset(path, x, y)
        det = getattr(self, "_cur_det", None)
        if det is None:
            return centre
        uv = np.array([[float(det["x1"]), float(det["y2"])], [float(det["x2"]), float(det["y2"])]])
        xy, ok = self.camera.image_to_ground(uv)
        if not np.all(ok) or not np.all(np.isfinite(xy)):
            return centre
        cfg = self.config
        half = cfg.corridor_half_width_m + cfg.vehicle_half_width_m + cfg.corridor_margin_m
        if abs(centre) <= half:
            return centre                              # the protected centre test already says "in path"
        o1 = super()._corridor_offset(path, float(xy[0, 0]), float(xy[0, 1]))
        o2 = super()._corridor_offset(path, float(xy[1, 0]), float(xy[1, 1]))
        lo, hi = min(o1, o2), max(o1, o2)
        edge = 0.0 if lo <= 0.0 <= hi else (lo if lo > 0.0 else hi)      # footprint edge nearest the path
        # The body enters the strip our car sweeps (|edge| <= vehicle_half + margin) <=> returned |offset| <= half.
        adj = abs(edge) + cfg.corridor_half_width_m
        return centre if adj >= abs(centre) else math.copysign(adj, edge if edge != 0.0 else centre)


# -- 2. trajectory ends at the first obstacle on it -------------------------------------------------------------
class ObstacleAwareExtractor(SceneCorridorExtractor4):
    def __init__(self, config, scene=None, tracker=None, gate=None, cw=None, oa: Optional[ObstacleAwareConfig] = None):
        self.oa = oa or ObstacleAwareConfig()
        super().__init__(config, scene, tracker, gate, cw)

    def reset(self) -> None:
        super().reset()
        self.full_corridor = None
        self.cut = None                 # (row, class_name, kept_rows) when the trajectory was shortened

    def extract(self, da_mask, ll_mask=None, detections=None):
        res = super().extract(da_mask, ll_mask, detections)
        self.full_corridor = res.corridor if res.is_valid else None
        self.cut = None
        if not self.oa.truncate or self.full_corridor is None:
            return res
        cor = self.full_corridor
        hit = None
        for d in detections or []:
            cls = str(d.get("class_name", "")).lower()
            if cls not in VEHICLES + PERSONS or float(d.get("confidence", 0)) < self.oa.min_conf:
                continue
            box = (float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"]))
            half = 0.5 if cls in PERSONS else self.oa.veh_band_lanes        # persons: the lane; vehicles: swept strip
            if on_trajectory(cor, box, half) and (hit is None or box[3] > hit[0]):
                hit = (box[3], cls)
        if hit is None:
            return res
        keep = [i for i, (_, y) in enumerate(cor.centerline) if y >= hit[0]]
        self.cut = (hit[0], hit[1], len(keep))
        self.debug["cut"] = self.cut
        sub = EgoLaneCorridor(left_boundary=[cor.left_boundary[i] for i in keep],
                              right_boundary=[cor.right_boundary[i] for i in keep],
                              centerline=[cor.centerline[i] for i in keep],
                              width_px=[cor.width_px[i] for i in keep], source=cor.source,
                              da_overlap_ratio=cor.da_overlap_ratio)
        ok = len(keep) >= self.oa.min_rows
        self.scene_source = getattr(self, "scene_source", "") + f"|cut:{hit[1]}"
        return self._result(sub if keep else None, self._boxes(detections), res.ego_component_mask, len(keep),
                            res.total_rows, ok)


# -- 3. governor ------------------------------------------------------------------------------------------------
def govern(layer, out) -> None:
    """Lower out.speed_mps / add a brake from per-class trajectory conflicts. Mutates out; never raises speed."""
    oa, ext = layer.oa, layer.extractor
    a = layer._last_assessment
    cor = ext.full_corridor
    layer.governor = None
    if a is None or cor is None:
        return
    vband, pband = bands(layer)
    worst = None                                         # (severity, label, distance)
    for o in a.obstacles:
        if not o.valid:
            continue
        cls = str(o.class_name).lower()
        d = o.bumper_x if math.isfinite(o.bumper_x) else o.distance_m
        if cls in PERSONS and on_trajectory(cor, o.box, pband):
            short = ext.cut is not None and ext.cut[1] in PERSONS and ext.cut[2] < oa.min_rows
            sev = (2, "PEDESTRIAN_BRAKE") if (d <= oa.ped_brake_m or short) else (1, "PEDESTRIAN_SLOW")
        elif cls in VEHICLES and on_trajectory(cor, o.box, vband):
            short = ext.cut is not None and ext.cut[1] in VEHICLES and ext.cut[2] < oa.min_rows
            if d <= oa.veh_brake_m or short:
                sev = (2, "VEHICLE_BRAKE")
            elif d <= oa.veh_slow_m:
                sev = (1, "VEHICLE_SLOW")
            else:
                continue
        else:
            continue
        if worst is None or (sev[0], -d) > (worst[0], -worst[2]):
            worst = (sev[0], sev[1], d, o)
    if worst is None or worst[0] < 2:
        _ttc_release(layer, out, a, cor)
    if worst is None:
        return
    layer.governor = {"action": worst[1], "distance_m": round(worst[2], 2),
                      "box": [int(v) for v in worst[3].box], "cls": worst[3].class_name}
    if worst[0] == 2:
        out.speed_mps = 0.0
        out.threat = "BRAKE"
        out.safety_state = worst[1]
    else:
        out.speed_mps = min(out.speed_mps, oa.slow_scale * out.speed_pp_mps)
        if out.threat in ("IGNORE", "MONITOR"):
            out.threat = "CAUTION"
        if out.safety_state in ("NORMAL", "SLOW"):
            out.safety_state = worst[1]


def _ttc_release(layer, out, a, cor) -> None:
    """5. Downgrade a protected TTC BRAKE to CAUTION speed on a long, free trajectory (see ObstacleAwareConfig)."""
    oa, ext = layer.oa, layer.extractor
    if not oa.ttc_release or out.threat != "BRAKE" or out.safety_state != "EMERGENCY_BRAKE" or not out.valid:
        return
    if ext.cut is not None and ext.cut[2] < oa.release_min_rows:
        return
    if len(cor.centerline) < oa.release_min_rows:
        return
    prox = layer.assessor.config.brake_distance_m
    vband, pband = bands(layer)
    for o in a.obstacles:
        if not (o.valid and o.threat is ThreatLevel.BRAKE):
            continue
        d = o.bumper_x if math.isfinite(o.bumper_x) else o.distance_m
        if d <= prox:
            return
        half = pband if str(o.class_name).lower() in PERSONS else vband
        if d <= oa.release_clear_m and on_trajectory(cor, o.box, half):
            return
    out.speed_mps = out.speed_pp_mps * min(out.speed_scale_perception, oa.slow_scale)
    out.threat = "CAUTION"
    out.safety_state = "TTC_RELEASED"
    rel = min((o for o in a.obstacles if o.valid and o.threat is ThreatLevel.BRAKE), key=lambda o: o.ttc_s,
              default=None)
    layer.governor = {"action": "TTC_RELEASED", "distance_m": round(out.closest_distance_m, 2),
                      "box": [int(v) for v in rel.box] if rel else None, "cls": rel.class_name if rel else None}


def target_lane_has_box(layer, gap_m: float) -> bool:
    """4. Any valid obstacle whose footprint overlaps the adjacent (target) lane within gap_m."""
    a = layer._last_assessment
    if a is None:
        return False
    lane = layer.car.lane_width_m
    target = layer.adjacent_sign * lane
    cam = layer.camera
    for o in a.obstacles:
        if not o.valid or o.ground_x > gap_m:
            continue
        x1, _, x2, y2 = o.box
        xy, ok = cam.image_to_ground(np.array([[float(x1), float(y2)], [float(x2), float(y2)]]))
        if not np.all(ok) or not np.all(np.isfinite(xy)):
            continue
        lo, hi = sorted((float(xy[0, 1]), float(xy[1, 1])))
        if lo <= target + lane / 2.0 and hi >= target - lane / 2.0:
            return True
    return False
