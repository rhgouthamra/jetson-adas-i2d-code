"""
The metric path the controller steers along, and the providers that supply it.

This module is the reason Pure Pursuit can be built before the camera has been
calibrated. Frozen spec v3.1 treats Pure Pursuit (section B2) as blocked behind
the ground-plane homography (section G1), which is true on the car and false in
simulation, where the camera pose is known by construction.

So the controller is written against ``PathInVehicleFrame`` and never learns
where that path came from:

    SimPathProvider        exact homography, known sim camera pose  -- now
    CameraPathProvider     measured homography, physical camera     -- later
    TrackPathProvider      perfect geometry, no perception at all   -- debugging

The first two are the *same class*, ``HomographyPathProvider``, differing only
in which camera they are handed. That is deliberate: it means the code path
exercised in simulation is the code path that will run on the car, so
calibration becomes a change of parameters rather than a change of software.

``TrackPathProvider`` exists to answer the question that comes up every time a
run goes badly -- is the controller wrong, or is the perception wrong? Running
the identical scenario against ground-truth geometry separates the two.

Frame: X forward, Y left, metres, origin at the vehicle's rear axle projected
onto the ground. Note that Y-left is the *vehicle* convention used by
sim.camera and sim.vehicle, not the right-positive convention sim.track uses
for cross-track error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Protocol, Sequence, Tuple

import numpy as np

from .camera import VirtualCamera
from .track import Track


@dataclass
class PathInVehicleFrame:
    """
    A polyline in front of the vehicle, in metres.

    ``quality`` is in [0, 1] and reports how much of the path was actually
    observed rather than assumed. The safety supervisor uses it; Pure Pursuit
    itself only checks ``is_valid``.
    """

    X: np.ndarray
    Y: np.ndarray
    quality: float = 1.0
    source: str = "unknown"

    _s: Optional[np.ndarray] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=np.float64).ravel()
        self.Y = np.asarray(self.Y, dtype=np.float64).ravel()
        if len(self.X) != len(self.Y):
            raise ValueError("X and Y must be the same length")
        self.quality = float(np.clip(self.quality, 0.0, 1.0))

    def shifted(self, lateral_m: float,
                taper_m: float = 1.0) -> "PathInVehicleFrame":
        """
        The same path eased sideways, for a lane change.

        Y is the lateral axis in the vehicle frame, positive to the left. The
        offset is applied with a TAPER: zero at the vehicle, rising to the full
        value ``taper_m`` ahead. That makes the classic lane-change S rather
        than a parallel road displaced sideways.

        The taper is not cosmetic. Pure Pursuit steers on ``sin a = y / Ld`` at
        the look-ahead point, so a uniform 0.45 m shift against a look-ahead
        under a metre demands most of the available steering angle in a single
        frame. Measured with a uniform shift, a 45 cm lane change overshot to
        66-93 cm, left the road, and the vehicle then sat with no valid path
        for the rest of the run. With the taper the controller sees a path that
        leaves from where the vehicle actually is.

        Doing this here rather than inside Pure Pursuit keeps the controller
        unaware that a manoeuvre is happening: it still just follows the path
        it is handed. The perceived geometry is unchanged, so ``quality``
        carries over.
        """
        if lateral_m == 0.0:
            return self
        blend = np.clip(self.X / max(taper_m, 1e-6), 0.0, 1.0)
        return PathInVehicleFrame(X=self.X.copy(),
                                  Y=self.Y + lateral_m * blend,
                                  quality=self.quality,
                                  source=self.source + "+shift")

    # -- basic properties ----------------------------------------------------

    def __len__(self) -> int:
        return len(self.X)

    @property
    def is_valid(self) -> bool:
        """At least two points, finite, and extending usefully ahead."""
        if len(self.X) < 2:
            return False
        if not (np.all(np.isfinite(self.X)) and np.all(np.isfinite(self.Y))):
            return False
        return bool(self.X[-1] - self.X[0] > 1e-6 or self.arc_length[-1] > 1e-6)

    @property
    def arc_length(self) -> np.ndarray:
        """Cumulative distance along the path, metres, starting at zero."""
        if self._s is None:
            if len(self.X) == 0:
                self._s = np.zeros(0)
            else:
                d = np.hypot(np.diff(self.X), np.diff(self.Y))
                self._s = np.concatenate([[0.0], np.cumsum(d)])
        return self._s

    @property
    def length(self) -> float:
        """Total path length in metres."""
        s = self.arc_length
        return float(s[-1]) if len(s) else 0.0

    @property
    def reach(self) -> float:
        """How far ahead the path extends, metres."""
        return float(self.X[-1]) if len(self.X) else 0.0

    @property
    def start_gap(self) -> float:
        """
        Distance from the vehicle to the first point of the path, metres.

        Rarely zero in practice. A camera 0.2 m above the ground sees nothing
        closer than about half a metre, so the observed path begins well ahead
        of the vehicle, and that gap has to be accounted for when a look-ahead
        distance is interpreted.
        """
        if len(self.X) == 0:
            return 0.0
        return float(math.hypot(self.X[0], self.Y[0]))

    @property
    def total_reach(self) -> float:
        """Furthest look-ahead this path can serve, measured from the vehicle."""
        return self.start_gap + self.length

    # -- sampling ------------------------------------------------------------

    def point_at_distance(self, d: float) -> Tuple[float, float]:
        """
        The point ``d`` metres ahead, measured from the VEHICLE along the path.

        Two things are going on here, and both matter.

        Spec B4 Path 1 requires the look-ahead point to be chosen by distance
        along the path, not by Euclidean distance from the vehicle. The two
        agree on a straight and diverge exactly where it matters: in a bend the
        Euclidean choice reaches further round the corner than intended and
        cuts the apex.

        The distance is then measured from the vehicle, not from the path's
        first point. Those differ by ``start_gap``, which is around half a
        metre for this camera -- so measuring from the path start would inflate
        every look-ahead by that much and make the controller lazier than its
        configuration claims.

        Requests short of the path or beyond its end clamp to the nearest and
        final points respectively, so a partially visible path degrades to
        aiming at what can be seen rather than failing.
        """
        if len(self.X) == 0:
            raise ValueError("cannot sample an empty path")
        if len(self.X) == 1:
            return float(self.X[0]), float(self.Y[0])

        s = self.arc_length
        along = float(np.clip(d - self.start_gap, 0.0, s[-1]))
        return (float(np.interp(along, s, self.X)),
                float(np.interp(along, s, self.Y)))

    def heading_at_distance(self, d: float) -> float:
        """Path tangent at arc length ``d``, radians, relative to the vehicle."""
        eps = max(1e-3, self.length * 1e-3)
        x0, y0 = self.point_at_distance(max(self.start_gap, d - eps))
        x1, y1 = self.point_at_distance(min(self.total_reach, d + eps))
        return math.atan2(y1 - y0, x1 - x0)

    def resample(self, spacing: float = 0.02) -> "PathInVehicleFrame":
        """Uniformly respace the path, which stabilises curvature estimates."""
        if not self.is_valid:
            return self
        s = self.arc_length
        n = max(int(round(s[-1] / spacing)) + 1, 2)
        s_new = np.linspace(0.0, s[-1], n)
        return PathInVehicleFrame(
            np.interp(s_new, s, self.X), np.interp(s_new, s, self.Y),
            self.quality, self.source)

    # -- shape ---------------------------------------------------------------

    def curvature(self, horizon: Optional[float] = None) -> float:
        """
        Signed curvature of the path ahead, 1/m, positive turning left.

        Fits a CIRCLE, not a parabola. The obvious approach -- fit
        y = a x^2 + b x + c and read off 2a/(1+b^2)^1.5 -- is exact only in the
        limit of a short arc, and the path here is not short: with a 2.5 m
        curvature horizon on a 1.5 m radius bend the fit spans about 95 degrees,
        where a parabola over-reads curvature by roughly 55%. That was measured,
        not assumed, and the bias is independent of radius. It fails safe, since
        the vehicle then slows more than it needs to, but it would show up in a
        demo as a car crawling through gentle bends.

        A circle is the exact shape of a constant-curvature path, so the
        algebraic fit (Kasa) is unbiased for arcs and stays well conditioned as
        the path straightens -- a straight simply produces a very large radius.

        ``horizon`` limits the fit to the first N metres; the default uses the
        whole path. Returns 0.0 when there is too little to fit.
        """
        if len(self.X) < 3:
            return 0.0

        x, y = self.X, self.Y
        if horizon is not None:
            keep = x <= x[0] + horizon
            if int(np.count_nonzero(keep)) >= 3:
                x, y = x[keep], y[keep]

        if float(x[-1] - x[0]) < 1e-6:
            return 0.0

        # A straight path is a circle of infinite radius, and the fit below is
        # rank deficient there: with the points collinear the y column is a
        # combination of the x and constant columns, and the minimum-norm
        # solution it returns is meaningless rather than large. Left unchecked a
        # dead-straight path reports about 1.2 /m, which would have the vehicle
        # crawling down a straight road. So straightness is tested first, by
        # sagitta -- the largest perpendicular departure from the chord joining
        # the path's ends.
        chord_x, chord_y = x[-1] - x[0], y[-1] - y[0]
        chord = math.hypot(chord_x, chord_y)
        if chord < 1e-9:
            return 0.0
        sagitta = float(np.max(np.abs(
            (chord_x * (y - y[0]) - chord_y * (x - x[0])) / chord)))
        if sagitta < 1e-4:
            return 0.0

        # Solve x^2 + y^2 = D x + E y + F in least squares; the centre is then
        # (D/2, E/2) and R^2 = F + (D/2)^2 + (E/2)^2.
        try:
            A = np.column_stack([x, y, np.ones(len(x))])
            sol, _, rank, _ = np.linalg.lstsq(A, x * x + y * y, rcond=None)
        except (np.linalg.LinAlgError, ValueError):
            return 0.0

        if rank < 3:
            return 0.0

        cx, cy = sol[0] / 2.0, sol[1] / 2.0
        r2 = sol[2] + cx * cx + cy * cy
        if not np.isfinite(r2) or r2 <= 1e-12:
            return 0.0

        radius = math.sqrt(float(r2))
        if not np.isfinite(radius) or radius > 1e4:
            return 0.0

        # The centre lies on the inside of the bend, so a centre to the left
        # (+Y) means the path curves left.
        return float(math.copysign(1.0 / radius, cy))

    def lateral_offset(self) -> float:
        """
        Signed distance from the vehicle to the path at its nearest point.

        Positive means the path is to the LEFT, i.e. the vehicle sits right of
        where it should be. Reported for metrics; Pure Pursuit does not use it,
        which is the point -- it corrects position and heading together through
        the geometry rather than through a separate cross-track term.
        """
        if len(self.X) == 0:
            return 0.0
        i = int(np.argmin(self.X ** 2 + self.Y ** 2))
        return float(self.Y[i])

    def __repr__(self) -> str:
        return (f"PathInVehicleFrame({len(self)} pts, reach={self.reach:.2f} m, "
                f"len={self.length:.2f} m, quality={self.quality:.2f}, "
                f"source={self.source!r})")


EMPTY_PATH = PathInVehicleFrame(np.zeros(0), np.zeros(0), 0.0, "empty")


class PathProvider(Protocol):
    """What the controller requires. Deliberately minimal."""

    def get_path(self, **kwargs) -> PathInVehicleFrame:
        ...


class HomographyPathProvider:
    """
    Turns centreline pixels into a metric path through a ground homography.

    This is the production path provider. In simulation it is handed a
    ``VirtualCamera`` whose homography is exact; on the car it will be handed a
    camera whose homography was measured. Nothing else changes, which is what
    makes the simulated results transferable.

        provider = HomographyPathProvider(camera)
        path = provider.from_centerline(centerline_result)
    """

    def __init__(self, camera: VirtualCamera,
                 max_range_m: float = 6.0,
                 min_points: int = 2,
                 smooth: bool = True,
                 lane_width_m: float = 0.6,
                 edge_margin_px: int = 2):
        self.camera = camera
        self.max_range_m = float(max_range_m)
        self.min_points = int(min_points)
        self.smooth = bool(smooth)
        self.lane_width_m = float(lane_width_m)
        self.edge_margin_px = int(edge_margin_px)

    def from_pixels(self, points_uv: Sequence[Tuple[float, float]],
                    quality: float = 1.0,
                    source: str = "homography") -> PathInVehicleFrame:
        """
        Back-project image points onto the ground.

        Points above the horizon, behind the camera or beyond ``max_range_m``
        are dropped. The far ones are dropped on purpose: a one-pixel error a
        row above the horizon moves the ground point by metres, so including
        them makes the curvature fit worse, not better.
        """
        if len(points_uv) < 2:
            return PathInVehicleFrame(np.zeros(0), np.zeros(0), 0.0, source)

        uv = np.asarray(points_uv, dtype=np.float64).reshape(-1, 2)
        xy, ok = self.camera.image_to_ground(uv)
        xy = xy[ok]
        if len(xy) < self.min_points:
            return PathInVehicleFrame(np.zeros(0), np.zeros(0), 0.0, source)

        xy = xy[xy[:, 0] <= self.max_range_m]
        if len(xy) < self.min_points:
            return PathInVehicleFrame(np.zeros(0), np.zeros(0), 0.0, source)

        # Sort by range, then drop duplicate ranges: two scan rows can
        # back-project to nearly the same distance, which makes the arc-length
        # interpolation non-monotonic.
        xy = xy[np.argsort(xy[:, 0])]
        keep = np.concatenate([[True], np.diff(xy[:, 0]) > 1e-4])
        xy = xy[keep]
        if len(xy) < 2:
            return PathInVehicleFrame(np.zeros(0), np.zeros(0), 0.0, source)

        X, Y = xy[:, 0], xy[:, 1]
        if self.smooth and len(X) >= 4:
            Y = self._smooth(X, Y)

        # Quality answers one question only: how much of what the extractor
        # looked at survived. It deliberately does NOT fold in how far the path
        # reaches. A low camera on a tight bend sees barely a metre of road,
        # and that is a fact about the geometry rather than a defect in the
        # observation -- penalising it here stacked three separate pessimism
        # factors together and pushed a perfectly drivable 1.5 m bend below the
        # controller's rejection threshold. Path extent is a separate quantity,
        # reported by ``reach`` and ``length`` and checked by the controller's
        # own ``min_path_length``.
        return PathInVehicleFrame(X, Y, float(quality), source)

    def from_centerline(self, result, quality: Optional[float] = None,
                        da_mask: Optional[np.ndarray] = None
                        ) -> PathInVehicleFrame:
        """
        Build a path from a ``CenterlineResult``.

        When ``quality`` is not given it is taken from the fraction of scan
        rows that produced a centreline point, which is the extractor's own
        measure of how much it actually saw.

        Passing ``da_mask`` enables truncation rejection, and on anything other
        than a gentle bend it is not optional. Where the road runs off the side
        of the frame, the drivable region on that row is clipped, and the centre
        of what remains is not the centre of the road -- it is pulled towards
        the middle of the image. Measured on a 1.5 m radius bend with a 70
        degree camera, the far row put the centreline at u=214 where the truth
        was u=61, which was enough to report the curvature of a left-hand bend
        as a mild right-hand one. Dropping clipped rows costs look-ahead on
        bends, correctly: the road really is not visible that far round.
        """
        pts = getattr(result, "centerline_points", None)
        if not pts:
            return PathInVehicleFrame(np.zeros(0), np.zeros(0), 0.0, "centerline")

        if quality is None:
            total = getattr(result, "total_rows", 0) or 0
            valid = getattr(result, "valid_rows", 0) or 0
            quality = (valid / total) if total > 0 else 1.0

        corridor = getattr(result, "corridor", None)
        source = getattr(corridor, "source", "centerline") if corridor else "centerline"

        if da_mask is None:
            return self.from_pixels(pts, quality=quality, source=source)

        # A lane-indexed corridor has already resolved which lane it is in,
        # from the painted lines, and does not want re-deriving from the mask.
        #
        # ``_split_rows`` recovers a centre from the drivable area's boundary
        # whenever a row is clipped, which is the right thing to do when the
        # extractor could not resolve the row itself. On an indoor track it is
        # the wrong input: the road is tape on a floor, so road and floor are
        # the same colour, the drivable-area head over-predicts about 20 cm
        # past the painted edge, and a centre offset half a lane from THAT
        # lands 20 cm off. Measured on a straight two-lane road, this overrode
        # a centreline that was accurate to 0.1 cm and produced 16.8 cm of
        # cross-track error, with the far end of the path swinging over a metre
        # between frames.
        if source == "lane_indexed":
            return self.from_pixels(pts, quality=quality, source=source)

        centre_uv, edge_uv, edge_is_right = self._split_rows(pts, da_mask)

        if centre_uv:
            centre_xy, ok = self.camera.image_to_ground(
                np.asarray(centre_uv, dtype=np.float64))
            centre_xy = centre_xy[ok]
        else:
            centre_xy = np.empty((0, 2))
        edge_xy = self._centre_from_edges(edge_uv, edge_is_right)

        parts = [a for a in (centre_xy, edge_xy) if len(a)]
        if not parts:
            return PathInVehicleFrame(np.zeros(0), np.zeros(0), 0.0, source)
        ground = np.vstack(parts)

        # Rows recovered from one boundary are real observations, but they lean
        # on the lane-width model rather than two measured edges.
        quality *= (len(centre_uv) + 0.75 * len(edge_uv)) / max(len(pts), 1)
        if edge_uv:
            source = source + "+edge"
        return self.from_ground(ground, quality=quality, source=source)

    def from_ground(self, points_xy: np.ndarray, quality: float = 1.0,
                    source: str = "ground") -> PathInVehicleFrame:
        """Build a path from vehicle-frame ground points that are already metric."""
        xy = np.asarray(points_xy, dtype=np.float64).reshape(-1, 2)
        xy = xy[np.isfinite(xy).all(axis=1)]
        xy = xy[(xy[:, 0] > 0) & (xy[:, 0] <= self.max_range_m)]
        if len(xy) < self.min_points:
            return PathInVehicleFrame(np.zeros(0), np.zeros(0), 0.0, source)

        xy = xy[np.argsort(xy[:, 0])]
        keep = np.concatenate([[True], np.diff(xy[:, 0]) > 1e-4])
        xy = xy[keep]
        if len(xy) < 2:
            return PathInVehicleFrame(np.zeros(0), np.zeros(0), 0.0, source)

        X, Y = xy[:, 0], xy[:, 1]
        if self.smooth and len(X) >= 4:
            Y = self._smooth(X, Y)
        return PathInVehicleFrame(X, Y, float(quality), source)

    def row_clipping(self, da_mask: np.ndarray, v: float) -> Tuple[bool, bool]:
        """
        Which side of image row ``v`` the drivable area runs off, if any.

        Returns (left_clipped, right_clipped). A row outside the image counts
        as clipped on both sides.
        """
        row = int(round(v))
        if row < 0 or row >= da_mask.shape[0]:
            return True, True
        m = max(1, self.edge_margin_px)
        line = da_mask[row]
        return bool(np.any(line[:m])), bool(np.any(line[-m:]))

    def row_is_truncated(self, da_mask: np.ndarray, v: float,
                         edge_margin_px: Optional[int] = None) -> bool:
        """Whether the drivable area on row ``v`` is cut off on either side."""
        if edge_margin_px is not None:
            saved, self.edge_margin_px = self.edge_margin_px, int(edge_margin_px)
            try:
                left, right = self.row_clipping(da_mask, v)
            finally:
                self.edge_margin_px = saved
        else:
            left, right = self.row_clipping(da_mask, v)
        return left or right

    def _split_rows(self, pts, da_mask):
        """
        Sort scan rows into ones whose centre is directly usable and ones where
        only a single lane boundary is imaged.

        Returns (centre_uv, edge_uv, edge_is_right), where ``edge_is_right``
        marks rows whose visible boundary is the right-hand one.
        """
        centre_uv, edge_uv, edge_is_right = [], [], []
        for u, v in pts:
            left_clipped, right_clipped = self.row_clipping(da_mask, v)
            if not (left_clipped or right_clipped):
                centre_uv.append((u, v))
                continue
            if left_clipped and right_clipped:
                continue        # no lateral information at all on this row
            row = int(round(v))
            cols = np.nonzero(da_mask[row])[0]
            if len(cols) == 0:
                continue
            if left_clipped:
                # Road runs off the left, so the right-hand boundary is real.
                edge_uv.append((float(cols[-1]), v))
                edge_is_right.append(True)
            else:
                edge_uv.append((float(cols[0]), v))
                edge_is_right.append(False)
        return centre_uv, edge_uv, edge_is_right

    def _centre_from_edges(self, edge_uv, edge_is_right):
        """
        Recover centreline points from a single visible lane boundary.

        Discarding clipped rows was the first approach and it was wrong. When
        the road runs off one side of the frame the midpoint of what remains is
        pulled towards the image centre -- measured at 214 px against a true
        61 px on a 1.5 m bend -- so the raw value is unusable. But the
        information is not gone: the other boundary is still imaged, and the
        lane is a known width. Offsetting one boundary by half a lane recovers
        the centre.

        The offset is applied on the GROUND, not in the image. In pixels the
        apparent lane width depends on the angle at which the lane crosses the
        scan row, so a perpendicular-width model under-reads it on exactly the
        bends where this matters; that version left 19 to 42 px of residual
        bias. On the ground the lane is its true width whatever direction it
        runs, so the correction is exact up to the homography.

        This is the most important change in the path pipeline. On a 1.5 m bend
        the extractor finds seven usable rows; blanket rejection kept one, which
        dropped the path below its minimum point count, stopped the vehicle,
        and -- a stopped vehicle seeing an unchanging scene -- stopped it
        permanently.
        """
        if not edge_uv:
            return np.empty((0, 2))

        xy, ok = self.camera.image_to_ground(np.asarray(edge_uv, dtype=np.float64))
        side = np.asarray(edge_is_right, dtype=bool)[ok]
        xy = xy[ok]
        if len(xy) < 2:
            return np.empty((0, 2))

        order = np.argsort(xy[:, 0])
        xy, side = xy[order], side[order]

        # Tangent of the boundary polyline, then its left normal.
        tangent = np.gradient(xy, axis=0)
        norm = np.linalg.norm(tangent, axis=1, keepdims=True)
        tangent = np.divide(tangent, np.where(norm > 1e-9, norm, 1.0))
        left_normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])

        # Vehicle +Y is left, so the centre lies left of the right-hand
        # boundary and right of the left-hand one.
        sign = np.where(side, 1.0, -1.0)[:, None]
        return xy + sign * (self.lane_width_m / 2.0) * left_normal

    @staticmethod
    def _smooth(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """
        Range-weighted quadratic fit.

        Near points are weighted more heavily because their back-projection is
        far better conditioned: the same pixel error costs centimetres at 1 m
        and metres at 6 m. Falls back to the raw values if the fit fails.
        """
        try:
            w = 1.0 / np.maximum(X, 0.2) ** 2
            coeffs = np.polyfit(X, Y, 2, w=np.sqrt(w))
            return np.polyval(coeffs, X)
        except (np.linalg.LinAlgError, ValueError):
            return Y

    def __repr__(self) -> str:
        return f"HomographyPathProvider(max_range={self.max_range_m} m)"


# ``SimPathProvider`` and ``CameraPathProvider`` are the same class. The names
# exist so a scenario reads as what it is, and so the deployment swap is a
# one-line change at the call site rather than a refactor.
SimPathProvider = HomographyPathProvider
CameraPathProvider = HomographyPathProvider


class TrackPathProvider:
    """
    The exact path, straight from track geometry, bypassing perception.

    Used to answer "is the controller wrong or is the perception wrong?" by
    running the same scenario twice. It is not a fallback and must never be
    wired into a deployed configuration.
    """

    def __init__(self, track: Track, max_range_m: float = 6.0,
                 spacing: float = 0.05):
        self.track = track
        self.max_range_m = float(max_range_m)
        self.spacing = float(spacing)

    def get_path(self, pose: Tuple[float, float, float]) -> PathInVehicleFrame:
        """Centreline ahead of ``pose``, transformed into the vehicle frame."""
        px, py, ph = pose
        sample = self.track.nearest(px, py)

        n = max(int(self.max_range_m / self.spacing) + 1, 2)
        out = []
        for i in range(n):
            s = sample.s + i * self.spacing
            if not self.track.closed and s > self.track.length:
                break
            cx, cy, _ = self.track.point_at(s)
            dx, dy = cx - px, cy - py
            c, sn = math.cos(ph), math.sin(ph)
            fx = dx * c + dy * sn
            fy = -dx * sn + dy * c
            if fx > 0:
                out.append((fx, fy))

        if len(out) < 2:
            return PathInVehicleFrame(np.zeros(0), np.zeros(0), 0.0, "ground_truth")

        arr = np.asarray(out)
        return PathInVehicleFrame(arr[:, 0], arr[:, 1], 1.0, "ground_truth")

    def __repr__(self) -> str:
        return f"TrackPathProvider({self.track.name!r})"
