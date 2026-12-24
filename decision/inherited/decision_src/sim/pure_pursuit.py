"""
Pure Pursuit steering with curvature-limited speed (frozen spec v3.1, B2/B6).

Pure Pursuit (Coulter, CMU-RI-TR-92-01) picks a point on the path a look-ahead
distance ahead and computes the steer angle that puts the vehicle on the circle
through it:

    delta = arctan(2 L sin(alpha) / Ld)

with L the wheelbase, alpha the bearing to the target point in the vehicle
frame, and Ld the distance to it. The attraction of the method here is that it
corrects position and heading together out of one geometric construction, so
there is no separate cross-track gain to tune -- only the look-ahead, which has
a physical meaning and therefore a defensible value.

Two details separate this from a textbook implementation, both required:

  * The target point is chosen by ARC LENGTH along the path, not by Euclidean
    distance from the vehicle (spec B4, Path 1). On a straight the two agree.
    In a bend the Euclidean rule reaches further round the corner than the
    look-ahead nominally allows, and the vehicle cuts the apex. Ld in the
    formula is then the chord to that point, which is what the geometry the
    formula is derived from actually means.

  * Look-ahead scales with speed, ``Ld = clamp(k v, Ld_min, Ld_max)``. A fixed
    look-ahead is either unstable when fast or sluggish when slow. The floor
    matters most on a 1/10 car: at 0.26 m of wheelbase, a look-ahead shorter
    than about 0.3 m produces steering that oscillates.

Speed comes from path curvature, ``v = sqrt(a_lat_max / |kappa|)``, capped at
``v_max`` (spec B6, F5). This limits speed for the bend the road takes.
Limiting it for the steering angle actually commanded is a separate and also
necessary behaviour, deliberately not folded in here -- it belongs with the
safety supervisor, which is the component that owns overrides.

Sign conventions, which are the easiest thing in this project to get wrong:

    steer_rad         vehicle frame, positive = LEFT  (matches sim.vehicle)
    steer_normalised  pipeline units, positive = RIGHT (matches the real
                      pipeline's output and MetaDriveAdapter's steering_sign)

``steer_normalised`` is what goes where ``ImageSpaceSteering``'s output goes, so
the two controllers can be compared on identical scenarios without any
per-call-site sign fiddling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

from .path_provider import PathInVehicleFrame


@dataclass
class PurePursuitConfig:
    """Geometry and limits. Wheelbase must match the vehicle it drives."""

    wheelbase: float = 0.26
    """Front-to-rear axle distance, metres."""

    k_lookahead: float = 0.8
    """Look-ahead per unit speed, seconds. Ld = k v."""

    lookahead_min: float = 0.35
    """Floor on look-ahead, metres. Below roughly 1.3 wheelbases the loop
    oscillates, so this is a stability limit rather than a preference."""

    lookahead_max: float = 2.0
    """Ceiling on look-ahead, metres. Beyond the reliable perception range the
    extra distance is back-projected noise."""

    max_steer: float = math.radians(30.0)
    """Steering limit, radians, matching the servo."""

    v_max: float = 1.2
    """Speed cap, m/s."""

    v_min: float = 0.25
    """Floor for the curvature limit. Crawling round a bend is still progress;
    stopping is the safety supervisor's decision, not the planner's."""

    a_lat_max: float = 2.0
    """Lateral acceleration budget, m/s^2. Sets speed in a bend. Conservative
    for an indoor floor, where grip is the binding constraint."""

    curvature_horizon: float = 2.5
    """Distance over which path curvature is fitted, metres. Roughly the
    look-ahead range; fitting the whole path lets far, noisy points dominate."""

    min_quality: float = 0.30
    """Reject paths below this quality rather than steering on guesswork."""

    min_path_length: float = 0.25
    """A path shorter than this cannot support a look-ahead point."""


@dataclass
class PurePursuitResult:
    """One control decision, with the intermediate geometry kept for display."""

    steer_rad: float = 0.0
    """Road-wheel angle, radians, positive = LEFT."""

    steer_normalised: float = 0.0
    """The same command in pipeline units, [-1, 1], positive = RIGHT."""

    target_speed: float = 0.0
    """Commanded speed, m/s, before any safety override."""

    lookahead: float = 0.0
    """Look-ahead actually used, metres of arc length."""

    chord: float = 0.0
    """Straight-line distance to the target point, metres. This is the Ld that
    enters the steering formula."""

    target_point: Tuple[float, float] = (0.0, 0.0)
    """Look-ahead point in the vehicle frame, for the renderer."""

    alpha: float = 0.0
    """Bearing to the target point, radians, positive = left."""

    path_curvature: float = 0.0
    """Fitted curvature of the path ahead, 1/m, positive = left."""

    commanded_curvature: float = 0.0
    """Curvature of the arc this command traces, 1/m. Comparing it with
    ``path_curvature`` shows whether the vehicle is tracking or catching up."""

    is_valid: bool = False
    """False when the path was unusable. The caller must then fall back."""

    reason: str = ""
    """Why the result is what it is, for the telemetry panel and the logs."""

    @property
    def steer_deg(self) -> float:
        return math.degrees(self.steer_rad)


class PurePursuitController:
    """
    Geometric path tracker.

        controller = PurePursuitController(PurePursuitConfig())
        result = controller.compute(path, speed=car.state.speed)
        car.step(result.steer_rad, result.target_speed, dt)

    Stateless apart from the last valid result, which is kept only so a caller
    can report what was last achievable. It is never silently reused as a
    command -- holding a stale steer angle while perception is down is how a
    vehicle drives confidently off a track.
    """

    def __init__(self, config: Optional[PurePursuitConfig] = None):
        self.config = config or PurePursuitConfig()
        self.last_valid: Optional[PurePursuitResult] = None

    def reset(self) -> None:
        self.last_valid = None

    # -- components ----------------------------------------------------------

    def lookahead_for_speed(self, speed: float) -> float:
        """``Ld = clamp(k v, Ld_min, Ld_max)``, metres."""
        cfg = self.config
        return float(min(max(cfg.k_lookahead * max(speed, 0.0),
                             cfg.lookahead_min), cfg.lookahead_max))

    def speed_for_curvature(self, curvature: float) -> float:
        """
        ``v = sqrt(a_lat / |kappa|)``, capped to [v_min, v_max].

        Straight from ``v^2 kappa = a_lat``: the speed at which the bend uses
        exactly the lateral acceleration budget.
        """
        cfg = self.config
        k = abs(float(curvature))
        if k < 1e-6:
            return cfg.v_max
        v = math.sqrt(cfg.a_lat_max / k)
        return float(min(max(v, cfg.v_min), cfg.v_max))

    def steer_for_target(self, x: float, y: float) -> Tuple[float, float, float]:
        """
        The Pure Pursuit geometry itself.

        Returns (steer_rad, alpha, chord). Separated out so the tests can check
        it against hand-computed cases without constructing a path.
        """
        chord = math.hypot(x, y)
        if chord < 1e-6:
            return 0.0, 0.0, 0.0

        alpha = math.atan2(y, x)
        steer = math.atan2(2.0 * self.config.wheelbase * math.sin(alpha), chord)
        steer = max(-self.config.max_steer, min(self.config.max_steer, steer))
        return float(steer), float(alpha), float(chord)

    # -- main entry point ----------------------------------------------------

    def compute(self, path: PathInVehicleFrame, speed: float = 0.0,
                lookahead_scale: float = 1.0) -> PurePursuitResult:
        """
        One control decision from the path ahead and the current speed.

        Args:
            path: metric path in the vehicle frame, from any PathProvider.
            speed: current forward speed, m/s, used to size the look-ahead.
            lookahead_scale: multiplier on the look-ahead, above 1 to lengthen
                it. Spec E1 asks for a longer look-ahead when perception is
                degraded, which smooths the steering -- the right response to a
                path whose near points have become unreliable.

        Returns:
            A result whose ``is_valid`` says whether the command may be used.
            An invalid result commands zero steer and zero speed, which is a
            safe default only because the supervisor above will see the reason.
        """
        cfg = self.config

        if not path.is_valid:
            return PurePursuitResult(reason="path_invalid")
        if path.quality < cfg.min_quality:
            return PurePursuitResult(
                reason=f"path_quality_{path.quality:.2f}_below_{cfg.min_quality:.2f}")
        if path.length < cfg.min_path_length:
            return PurePursuitResult(
                reason=f"path_too_short_{path.length:.2f}m")

        # Look-ahead by arc length from the vehicle, clipped to what the
        # path can supply. ``total_reach`` includes the gap between the vehicle
        # and the first observed point, which for a low camera is around half a
        # metre and is not optional to account for.
        desired = self.lookahead_for_speed(speed) * max(lookahead_scale, 1e-6)
        desired = min(desired, self.config.lookahead_max * max(lookahead_scale, 1.0))
        lookahead = min(desired, path.total_reach)
        tx, ty = path.point_at_distance(lookahead)

        steer, alpha, chord = self.steer_for_target(tx, ty)
        if chord < 1e-6:
            return PurePursuitResult(reason="target_point_at_vehicle")

        curvature = path.curvature(horizon=cfg.curvature_horizon)
        target_speed = self.speed_for_curvature(curvature)

        reason = "tracking"
        if lookahead < desired - 1e-9:
            reason = "lookahead_clipped_to_path"
        if abs(steer) >= cfg.max_steer - 1e-9:
            reason = "steer_saturated"

        result = PurePursuitResult(
            steer_rad=steer,
            steer_normalised=float(max(-1.0, min(1.0, -steer / cfg.max_steer))),
            target_speed=target_speed,
            lookahead=lookahead,
            chord=chord,
            target_point=(float(tx), float(ty)),
            alpha=alpha,
            path_curvature=curvature,
            commanded_curvature=float(math.tan(steer) / cfg.wheelbase),
            is_valid=True,
            reason=reason,
        )
        self.last_valid = result
        return result

    def __repr__(self) -> str:
        c = self.config
        return (f"PurePursuitController(L={c.wheelbase} m, "
                f"Ld={c.lookahead_min}-{c.lookahead_max} m, "
                f"v_max={c.v_max} m/s)")
