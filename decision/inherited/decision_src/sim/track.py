"""
Parametric test tracks at RC-car scale.

A track is a centreline polyline in metres plus a lane half-width. Everything
the rest of the simulator needs is derived from it: the ground-truth path for
the perception renderer, the lane boundaries for the drivable-area mask, and
the cross-track error used to score a run.

Sign convention, chosen to match the rest of the project (pipeline steering
positive = right, MetaDrive CTE positive = right of centre):

    lateral > 0  ->  the vehicle is to the RIGHT of the centreline

so a positive lateral error calls for a left (negative) steering correction.

Default dimensions are sized for an indoor track a 1/10 car can actually drive:
a 0.6 m lane and a 1.5 m minimum radius.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


DEFAULT_LANE_WIDTH = 0.6      # metres, full width
DEFAULT_RADIUS = 1.5          # metres, minimum turn radius
SAMPLE_SPACING = 0.01         # metres between centreline samples


@dataclass
class TrackSample:
    """Result of projecting a world point onto the centreline."""

    s: float          # arc length along the centreline, metres
    lateral: float    # signed offset, metres, positive = right of centreline
    index: int        # index of the nearest centreline sample
    x: float          # nearest point on the centreline
    y: float
    heading: float    # centreline tangent, radians
    curvature: float  # signed centreline curvature at s, 1/m


class Track:
    """
    A centreline polyline with a lane width.

    Construct with one of the classmethods rather than directly:

        track = Track.s_curve()
        sample = track.nearest(x, y)
    """

    def __init__(self, points: np.ndarray, lane_width: float = DEFAULT_LANE_WIDTH,
                 closed: bool = False, name: str = "track",
                 adjacent_side: Optional[str] = None):
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points must be an (N, 2) array of x, y in metres")
        if len(points) < 2:
            raise ValueError("a track needs at least two points")
        if adjacent_side not in (None, "left", "right"):
            raise ValueError("adjacent_side must be None, 'left' or 'right'")

        self.name = name
        self.closed = closed
        self.lane_width = float(lane_width)
        self.half_width = self.lane_width / 2.0
        # A second lane of the same width alongside the ego lane, for the
        # overtaking scenarios. The centreline, lane_width, half_width,
        # nearest() and is_inside() all continue to describe the EGO LANE, so
        # cross-track error keeps its meaning and no existing test changes
        # behaviour. Only the road surface and its outer edges get wider.
        self.adjacent_side = adjacent_side

        self.points = np.asarray(points, dtype=np.float64)
        self._build()

    # -- construction --------------------------------------------------------

    def _build(self) -> None:
        """Derive arc length, heading and curvature from the raw polyline."""
        pts = self.points
        deltas = np.diff(pts, axis=0)
        seg_len = np.hypot(deltas[:, 0], deltas[:, 1])

        self.s = np.concatenate([[0.0], np.cumsum(seg_len)])
        self.length = float(self.s[-1])

        # Heading from forward differences, with the last point repeating the
        # previous tangent so the array length matches.
        headings = np.arctan2(deltas[:, 1], deltas[:, 0])
        self.heading = np.concatenate([headings, [headings[-1]]])

        # Curvature is d(heading)/ds. Unwrap first, otherwise every crossing of
        # +/-pi registers as an enormous spike.
        unwrapped = np.unwrap(self.heading)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.curvature = np.gradient(unwrapped, self.s)
        self.curvature = np.nan_to_num(self.curvature, nan=0.0,
                                       posinf=0.0, neginf=0.0)

    @staticmethod
    def _resample(points: np.ndarray, spacing: float = SAMPLE_SPACING) -> np.ndarray:
        """Resample a coarse polyline to roughly uniform spacing."""
        deltas = np.diff(points, axis=0)
        seg = np.hypot(deltas[:, 0], deltas[:, 1])
        s = np.concatenate([[0.0], np.cumsum(seg)])
        total = s[-1]
        n = max(int(round(total / spacing)) + 1, 2)
        s_new = np.linspace(0.0, total, n)
        x = np.interp(s_new, s, points[:, 0])
        y = np.interp(s_new, s, points[:, 1])
        return np.column_stack([x, y])

    # -- factories -----------------------------------------------------------

    @classmethod
    def straight(cls, length: float = 8.0,
                 lane_width: float = DEFAULT_LANE_WIDTH) -> "Track":
        """A straight run along +x."""
        n = max(int(length / SAMPLE_SPACING) + 1, 2)
        x = np.linspace(0.0, length, n)
        y = np.zeros_like(x)
        return cls(np.column_stack([x, y]), lane_width, False, "straight")

    @classmethod
    def curve(cls, radius: float = DEFAULT_RADIUS, angle_deg: float = 90.0,
              lane_width: float = DEFAULT_LANE_WIDTH,
              entry: float = 1.0) -> "Track":
        """
        A straight entry followed by a constant-radius arc.

        Positive ``angle_deg`` turns left, matching the right-handed world
        frame (x forward, y left, heading counter-clockwise).
        """
        angle = math.radians(angle_deg)
        sign = 1.0 if angle >= 0 else -1.0
        angle = abs(angle)

        n_entry = max(int(entry / SAMPLE_SPACING) + 1, 2)
        xs = np.linspace(0.0, entry, n_entry)
        ys = np.zeros_like(xs)

        arc_len = radius * angle
        n_arc = max(int(arc_len / SAMPLE_SPACING) + 1, 2)
        theta = np.linspace(0.0, angle, n_arc)[1:]      # drop the duplicated join

        cx, cy = entry, sign * radius
        xa = cx + radius * np.sin(theta)
        ya = cy - sign * radius * np.cos(theta)

        pts = np.column_stack([
            np.concatenate([xs, xa]),
            np.concatenate([ys, ya]),
        ])
        name = f"curve_{angle_deg:g}deg_r{radius:g}"
        return cls(pts, lane_width, False, name)

    @classmethod
    def s_curve(cls, radius: float = DEFAULT_RADIUS, angle_deg: float = 60.0,
                lane_width: float = DEFAULT_LANE_WIDTH,
                entry: float = 1.0) -> "Track":
        """Left arc then an equal right arc — the classic lane-change shape."""
        angle = math.radians(angle_deg)

        n_entry = max(int(entry / SAMPLE_SPACING) + 1, 2)
        xs = np.linspace(0.0, entry, n_entry)
        ys = np.zeros_like(xs)
        pts = [np.column_stack([xs, ys])]

        # Left arc, centre to the left of the current heading.
        n_arc = max(int(radius * angle / SAMPLE_SPACING) + 1, 2)
        theta = np.linspace(0.0, angle, n_arc)[1:]
        cx, cy = entry, radius
        left = np.column_stack([cx + radius * np.sin(theta),
                                cy - radius * np.cos(theta)])
        pts.append(left)

        # Right arc, unwinding from the end of the left arc back to heading 0.
        # Its centre sits on the RIGHT normal of the junction heading, which is
        # (sin a, -cos a); putting it on the left normal makes the path double
        # back on itself instead of straightening out.
        jx, jy = left[-1]
        cx2 = jx + radius * math.sin(angle)
        cy2 = jy - radius * math.cos(angle)
        # Sweeping phi down from a to 0 traces forward along the arc, with the
        # tangent heading equal to phi throughout.
        theta2 = np.linspace(angle, 0.0, n_arc)[1:]
        right = np.column_stack([cx2 - radius * np.sin(theta2),
                                 cy2 + radius * np.cos(theta2)])
        pts.append(right)

        return cls(cls._resample(np.vstack(pts)), lane_width, False,
                   f"s_curve_r{radius:g}")

    @classmethod
    def oval(cls, straight_len: float = 3.0, radius: float = DEFAULT_RADIUS,
             lane_width: float = DEFAULT_LANE_WIDTH) -> "Track":
        """A closed oval: two straights joined by two 180-degree turns."""
        n_s = max(int(straight_len / SAMPLE_SPACING) + 1, 2)
        n_a = max(int(radius * math.pi / SAMPLE_SPACING) + 1, 2)

        bottom = np.column_stack([
            np.linspace(0.0, straight_len, n_s),
            np.zeros(n_s),
        ])

        th = np.linspace(-math.pi / 2, math.pi / 2, n_a)[1:]
        right_turn = np.column_stack([
            straight_len + radius * np.cos(th),
            radius + radius * np.sin(th),
        ])

        top = np.column_stack([
            np.linspace(straight_len, 0.0, n_s)[1:],
            np.full(n_s - 1, 2 * radius),
        ])

        th2 = np.linspace(math.pi / 2, 3 * math.pi / 2, n_a)[1:]
        left_turn = np.column_stack([
            radius * np.cos(th2),
            radius + radius * np.sin(th2),
        ])

        pts = np.vstack([bottom, right_turn, top, left_turn])
        return cls(cls._resample(pts), lane_width, True,
                   f"oval_{straight_len:g}x{radius:g}")

    # -- queries -------------------------------------------------------------

    def nearest(self, x: float, y: float) -> TrackSample:
        """
        Project a world point onto the centreline.

        Finds the closest sample, then refines by projecting onto the adjacent
        segments so the result is not quantised to the sample spacing.
        """
        dx = self.points[:, 0] - x
        dy = self.points[:, 1] - y
        i = int(np.argmin(dx * dx + dy * dy))

        best = None
        for j in (i - 1, i):
            if j < 0 or j + 1 >= len(self.points):
                continue
            p0 = self.points[j]
            p1 = self.points[j + 1]
            seg = p1 - p0
            seg_len2 = float(seg @ seg)
            if seg_len2 <= 0:
                continue
            t = float(((np.array([x, y]) - p0) @ seg) / seg_len2)
            t = min(max(t, 0.0), 1.0)
            proj = p0 + t * seg
            d2 = float((proj[0] - x) ** 2 + (proj[1] - y) ** 2)
            if best is None or d2 < best[0]:
                best = (d2, j, t, proj)

        if best is None:
            proj = self.points[i]
            return TrackSample(
                s=float(self.s[i]), lateral=float(math.hypot(x - proj[0], y - proj[1])),
                index=i, x=float(proj[0]), y=float(proj[1]),
                heading=float(self.heading[i]), curvature=float(self.curvature[i]),
            )

        _, j, t, proj = best
        s = float(self.s[j] + t * (self.s[j + 1] - self.s[j]))
        heading = float(self.heading[j])
        curvature = float(self.curvature[j])

        # Signed offset: cross product of the tangent with the vector to the
        # point. A point to the LEFT of the tangent gives a positive cross
        # product, so negate to make right-of-centreline positive.
        tx, ty = math.cos(heading), math.sin(heading)
        cross = tx * (y - proj[1]) - ty * (x - proj[0])
        lateral = -float(cross)

        return TrackSample(s=s, lateral=lateral, index=j,
                           x=float(proj[0]), y=float(proj[1]),
                           heading=heading, curvature=curvature)

    def point_at(self, s: float) -> Tuple[float, float, float]:
        """Centreline position and heading at arc length ``s``."""
        if self.closed and self.length > 0:
            s = s % self.length
        s = min(max(s, 0.0), self.length)
        x = float(np.interp(s, self.s, self.points[:, 0]))
        y = float(np.interp(s, self.s, self.points[:, 1]))
        unwrapped = np.unwrap(self.heading)
        h = float(np.interp(s, self.s, unwrapped))
        return x, y, math.atan2(math.sin(h), math.cos(h))

    def curvature_at(self, s: float) -> float:
        """Signed centreline curvature at arc length ``s``, 1/m."""
        if self.closed and self.length > 0:
            s = s % self.length
        s = min(max(s, 0.0), self.length)
        return float(np.interp(s, self.s, self.curvature))

    def is_inside(self, x: float, y: float) -> bool:
        """Whether a world point lies within the lane."""
        return abs(self.nearest(x, y).lateral) <= self.half_width

    def boundaries(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Left and right lane-edge polylines, for rendering and mask generation.

        Left is the +y side of the tangent, right the -y side, consistent with
        the lateral sign convention.
        """
        h = self.heading
        nx = -np.sin(h)
        ny = np.cos(h)
        left = self.points + self.half_width * np.column_stack([nx, ny])
        right = self.points - self.half_width * np.column_stack([nx, ny])
        return left, right

    @property
    def road_width(self) -> float:
        """Total painted surface width: one lane, or two when a second exists."""
        return self.lane_width * (2.0 if self.adjacent_side else 1.0)

    def road_bounds(self) -> Tuple[float, float]:
        """
        The road surface as a signed lateral interval, in the same convention
        as ``TrackSample.lateral`` (positive = RIGHT of the ego centreline).

        One lane is symmetric about the centreline. A second lane extends the
        interval by a full lane width on its own side, and since the adjacent
        lane is on the LEFT it extends the NEGATIVE end.
        """
        half = self.half_width
        lo, hi = -half, half
        if self.adjacent_side == "left":
            lo -= self.lane_width
        elif self.adjacent_side == "right":
            hi += self.lane_width
        return lo, hi

    def lane_bounds(self) -> Tuple[float, float]:
        """The EGO lane alone, same convention."""
        return -self.half_width, self.half_width

    def road_boundaries(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Outer edges of the whole road, which is what a camera sees and what
        TwinLiteNet+'s drivable-area head would mask.

        With no adjacent lane this is identical to ``boundaries()``. With one,
        the edge on that side moves out by a full lane width; the old edge
        stays as the divider between the two lanes.
        """
        left, right = self.boundaries()
        if not self.adjacent_side:
            return left, right
        h = self.heading
        offset = self.lane_width * np.column_stack([-np.sin(h), np.cos(h)])
        if self.adjacent_side == "left":
            return left + offset, right
        return left, right - offset

    def divider(self) -> Optional[np.ndarray]:
        """The line between the two lanes, or None on a single-lane road."""
        if not self.adjacent_side:
            return None
        left, right = self.boundaries()
        return left if self.adjacent_side == "left" else right

    def with_adjacent_lane(self, side: str = "left") -> "Track":
        """A copy carrying a second lane on ``side`` of the ego lane."""
        return Track(self.points.copy(), lane_width=self.lane_width,
                     closed=self.closed, name=self.name, adjacent_side=side)

    def start_pose(self, lateral: float = 0.0,
                   heading_offset: float = 0.0) -> Tuple[float, float, float]:
        """
        A pose at the start of the track, optionally offset.

        ``lateral`` follows the same convention as everywhere else: positive
        places the vehicle to the right of the centreline. Used to set up the
        offset-recovery scenarios.
        """
        x, y, h = self.point_at(0.0)
        nx, ny = -math.sin(h), math.cos(h)
        return (x - lateral * nx, y - lateral * ny, h + heading_offset)

    def __repr__(self) -> str:
        kind = "closed" if self.closed else "open"
        return (f"Track({self.name!r}, {kind}, length={self.length:.2f} m, "
                f"lane_width={self.lane_width:.2f} m, n={len(self.points)})")
