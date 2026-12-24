"""
Virtual pinhole camera with an exact ground-plane homography.

This module is what lets Pure Pursuit be built before the physical camera has
been calibrated. Note the distinction kept throughout: the *physical camera* is
the IMX219-77 on the car, whose pose and true intrinsics are unmeasured; this
*simulated camera* is a pinhole model configured with that module's published
optical parameters and an exactly known pose. On the car, recovering metric geometry from pixels needs intrinsic
calibration plus a measured ground-plane homography (frozen spec v3.1 section
G1), and neither is available yet. In simulation the camera pose is known by
construction, so the same homography is exact and free.

The controller therefore consumes a metric path in the vehicle frame, supplied
either by this camera now or by a calibrated one later. Calibration becomes a
swap of the provider, not a prerequisite.

Frames
------
Vehicle frame: X forward, Y left, Z up, origin at the camera mount point
projected onto the ground.

Camera frame: the usual computer-vision convention, X right, Y down, Z forward
along the optical axis.

The rotation from vehicle to camera is a fixed axis permutation followed by a
downward pitch. Tilting the camera down moves the horizon *up* the image, which
is the sanity check the tests pin.

Ground-plane homography
-----------------------
For a point on the ground, the vehicle-frame coordinate is (X, Y, -mount_height)
relative to the camera. Writing R's columns as r1, r2, r3:

    C = r1 X + r2 Y - mount_height r3

so, up to scale,

    [u v 1]^T ~ K [r1 | r2 | -mount_height r3] [X Y 1]^T

giving a 3x3 homography between the ground plane and the image, invertible in
closed form. No fitting, no correspondences, no error.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class CameraConfig:
    """Mounting geometry and optics. Match these to the real rig when it exists."""

    mount_height: float = 0.20
    """Height of the optical centre above the ground, metres. About right for a
    camera on a 1/10 chassis."""

    pitch_deg: float = 8.0
    """Downward tilt, degrees. Positive tilts the optical axis towards the
    ground, which raises the horizon in the image. Spec G2 suggests choosing
    this so the road fills the bottom 50-60% of the frame; 8 degrees puts it at
    about two thirds, which keeps useful look-ahead without losing the near
    field a low-mounted camera depends on."""

    fov_deg: float = 63.6
    """HORIZONTAL field of view, degrees.

    Not the number on the box. The IMX219-77's "77" is a DIAGONAL, and it is a
    nominal one. Waveshare publish two different diagonals for the same module
    -- 77.6 on the IMX219-D77 page and 79.3 on the IMX219-77 page -- while both
    state the same focal length, 2.96 mm. Two diagonals cannot both be right for
    one focal length on one sensor, so the focal length is the trustworthy datum
    and the diagonal is marketing.

    Derived instead from geometry. The IMX219's 3280x2464 active area at 1.12 um
    pixel pitch is 3.6736 x 2.7597 mm, diagonal 4.5947 mm. With f = 2.96 mm:

        H = 2 atan(3.6736 / 2 / 2.96) = 63.64 deg
        V = 2 atan(2.7597 / 2 / 2.96) = 49.99 deg
        D = 2 atan(4.5947 / 2 / 2.96) = 75.63 deg

    The computed diagonal, 75.6, undershoots both advertised figures, so the two
    claims imply an effective focal length of 2.86 mm (for 77.6) or 2.77 mm (for
    79.3), which would widen H to 65.5 or 67.1. This default takes the narrowest
    of the three candidates on purpose: if the real lens is wider, every margin
    computed here is an underestimate, which is the safe direction to be wrong
    in. Measure it on the bench before the thesis quotes a number.

    Distortion is specified < 1%, which is what makes the pinhole model and the
    single ground-plane homography legitimate without an undistortion step. That
    is a property of THIS variant: the IMX219-200 fisheye is < 11%, and at that
    level the homography below would be invalid near the frame edges.
    """

    fov_v_deg: Optional[float] = 50.0
    """VERTICAL field of view, degrees, or None for square pixels.

    Needed because the pipeline resizes the captured frame straight to 640x384
    (``parallel_pipeline.py:532``) with no crop. A 4:3 sensor squashed to 5:3 is
    anamorphic, so fx and fy differ -- here by about 25%. Assuming square pixels
    puts a systematic error into the ground homography, which is the one thing
    the whole metric path depends on.
    """

    image_width: int = 640
    image_height: int = 384
    """Output size, matching TwinLiteNet+'s input so masks line up directly."""

    x_offset: float = 0.0
    """Forward offset of the mount from the vehicle origin, metres."""


# IMX219 sensor modes. The mode chosen at capture time changes the field of
# view by more than twenty degrees, for free, and the common defaults are the
# bad ones: 1080p crops to 40 degrees horizontal and 720p to 51.7, while the
# binned full-sensor modes keep all 63.6. Binning shrinks the pixel count
# without touching the imaged area; cropping throws angle away. Derived from
# the 3.6736 x 2.7597 mm active area at 1.12 um pitch and the datasheet 2.96 mm
# lens, not from marketing copy. Mode numbers vary between the Raspberry Pi and
# Jetson stacks; the capture geometry does not.
IMX219_MODES: Dict[str, Tuple[int, int, float, float]] = {
    "3280x2464": (3280, 2464, 63.6, 50.0),   # full sensor
    "1640x1232": (1640, 1232, 63.6, 50.0),   # 2x2 binned, full FOV -- use this
    "1640x922":  (1640, 922, 63.6, 38.5),    # binned, full width, cropped height
    "1920x1080": (1920, 1080, 39.9, 23.1),   # cropped -- avoid
    "1280x720":  (1280, 720, 51.7, 30.5),    # cropped -- avoid
}


def imx219(mode: str = "1640x1232", **overrides) -> CameraConfig:
    """
    A CameraConfig for a real IMX219 capture mode.

        cam = VirtualCamera(imx219("1640x1232", mount_height=0.22))

    Defaults to the binned full-sensor mode, which is the one that keeps the
    whole field of view while staying cheap to capture.
    """
    if mode not in IMX219_MODES:
        raise ValueError(f"unknown IMX219 mode {mode!r}; "
                         f"choose from {sorted(IMX219_MODES)}")
    _, _, h_fov, v_fov = IMX219_MODES[mode]
    params = dict(fov_deg=h_fov, fov_v_deg=v_fov)
    params.update(overrides)
    return CameraConfig(**params)


class VirtualCamera:
    """
    Pinhole camera rigidly mounted on the vehicle.

        cam = VirtualCamera(CameraConfig())
        uv = cam.ground_to_image(np.array([[1.0, 0.0]]))   # 1 m ahead
        xy = cam.image_to_ground(uv)                       # exact inverse
    """

    def __init__(self, config: Optional[CameraConfig] = None):
        self.config = config or CameraConfig()
        self._build()

    # -- construction --------------------------------------------------------

    def _build(self) -> None:
        cfg = self.config

        # Intrinsics from the two fields of view. fy is derived separately
        # because the capture path rescales without preserving aspect.
        fx = (cfg.image_width / 2.0) / math.tan(math.radians(cfg.fov_deg) / 2.0)
        if cfg.fov_v_deg is None:
            fy = fx
        else:
            fy = (cfg.image_height / 2.0) / math.tan(
                math.radians(cfg.fov_v_deg) / 2.0)
        cx = cfg.image_width / 2.0
        cy = cfg.image_height / 2.0

        self.K = np.array([
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ], dtype=np.float64)

        # Axis permutation: camera X is vehicle -Y, camera Y is vehicle -Z,
        # camera Z is vehicle +X.
        R_base = np.array([
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0],
        ], dtype=np.float64)

        p = math.radians(cfg.pitch_deg)
        R_pitch = np.array([
            [1.0, 0.0, 0.0],
            [0.0, math.cos(p), -math.sin(p)],
            [0.0, math.sin(p), math.cos(p)],
        ], dtype=np.float64)

        self.R = R_pitch @ R_base

        # Ground-plane homography, built from the rotation columns.
        r1 = self.R[:, 0]
        r2 = self.R[:, 1]
        r3 = self.R[:, 2]
        M = np.column_stack([r1, r2, -cfg.mount_height * r3])
        self.H_ground_to_image = self.K @ M
        self.H_image_to_ground = np.linalg.inv(self.H_ground_to_image)

    # -- projection ----------------------------------------------------------

    def project(self, points_vehicle: np.ndarray
                ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Project 3-D vehicle-frame points into the image.

        Args:
            points_vehicle: (N, 3) array of X forward, Y left, Z up, relative to
                the mount point on the ground.

        Returns:
            (uv, valid) where uv is (N, 2) pixel coordinates and valid marks the
            points that lie in front of the camera. Points behind the camera are
            returned as NaN rather than silently wrapping to a plausible-looking
            pixel, which is the failure mode that corrupts a ground-truth mask.
        """
        pts = np.atleast_2d(np.asarray(points_vehicle, dtype=np.float64))
        if pts.shape[1] != 3:
            raise ValueError("points_vehicle must be (N, 3)")

        cfg = self.config
        rel = pts - np.array([cfg.x_offset, 0.0, cfg.mount_height])
        cam = rel @ self.R.T

        z = cam[:, 2]
        valid = z > 1e-6

        uv = np.full((len(pts), 2), np.nan, dtype=np.float64)
        if np.any(valid):
            zc = z[valid]
            uv[valid, 0] = self.K[0, 0] * cam[valid, 0] / zc + self.K[0, 2]
            uv[valid, 1] = self.K[1, 1] * cam[valid, 1] / zc + self.K[1, 2]

        return uv, valid

    def ground_to_image(self, points_xy: np.ndarray
                        ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Project ground-plane points (Z = 0) into the image via the homography.

        Args:
            points_xy: (N, 2) array of X forward, Y left, in metres.

        Returns:
            (uv, valid), as for ``project``.
        """
        pts = np.atleast_2d(np.asarray(points_xy, dtype=np.float64))
        if pts.shape[1] != 2:
            raise ValueError("points_xy must be (N, 2)")

        # The homography is defined about the mount point, so remove any
        # forward offset before applying it.
        shifted = pts - np.array([self.config.x_offset, 0.0])
        homo = np.column_stack([shifted, np.ones(len(shifted))])
        proj = homo @ self.H_ground_to_image.T

        w = proj[:, 2]
        valid = w > 1e-9

        uv = np.full((len(pts), 2), np.nan, dtype=np.float64)
        if np.any(valid):
            uv[valid, 0] = proj[valid, 0] / w[valid]
            uv[valid, 1] = proj[valid, 1] / w[valid]

        return uv, valid

    def image_to_ground(self, points_uv: np.ndarray
                        ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Back-project pixels onto the ground plane.

        This is the operation that turns a segmentation mask into a metric path,
        and the one that needs a calibrated homography on the real car.

        Returns:
            (xy, valid) in vehicle-frame metres. Pixels on or above the horizon
            have no ground intersection and come back NaN.
        """
        pts = np.atleast_2d(np.asarray(points_uv, dtype=np.float64))
        if pts.shape[1] != 2:
            raise ValueError("points_uv must be (N, 2)")

        homo = np.column_stack([pts, np.ones(len(pts))])
        ground = homo @ self.H_image_to_ground.T

        w = ground[:, 2]
        valid = np.abs(w) > 1e-9

        xy = np.full((len(pts), 2), np.nan, dtype=np.float64)
        if np.any(valid):
            xy[valid, 0] = ground[valid, 0] / w[valid]
            xy[valid, 1] = ground[valid, 1] / w[valid]

        # Only points ahead of the camera are physically meaningful.
        ahead = valid & (xy[:, 0] > 0)
        xy[~ahead] = np.nan
        xy[ahead, 0] += self.config.x_offset

        return xy, ahead

    # -- geometry helpers ----------------------------------------------------

    def horizon_v(self) -> float:
        """
        Image row of the horizon, in pixels.

        Ground points infinitely far away converge here, so nothing below the
        horizon in a drivable-area mask can be real road.
        """
        p = math.radians(self.config.pitch_deg)
        return float(self.K[1, 2] - self.K[1, 1] * math.tan(p))

    def ground_range_at_row(self, v: float) -> float:
        """Forward distance of the ground point imaged at row ``v``, metres."""
        xy, valid = self.image_to_ground(np.array([[self.K[0, 2], v]]))
        return float(xy[0, 0]) if valid[0] else float("inf")

    def lane_width_px_at_row(self, v: float, lane_width_m: float) -> float:
        """
        Apparent width in pixels of a lane of ``lane_width_m`` imaged at row ``v``.

        CenterlineExtractor scores candidate lane pairs against a linear
        perspective model with hardcoded endpoints (250 px at the bottom, 80 px
        near the horizon). Those were tuned for BDD100K: a 3.5 m lane seen from
        about 1.5 m. An RC car looks at a 0.6 m lane from about 0.2 m, which
        images very differently, so the endpoints have to be derived from the
        actual mounting geometry rather than inherited.

        Returns 0.0 for rows at or above the horizon, where no ground exists.
        """
        rng = self.ground_range_at_row(v)
        if not math.isfinite(rng) or rng <= 0:
            return 0.0

        half = lane_width_m / 2.0
        uv, valid = self.ground_to_image(np.array([[rng, half], [rng, -half]]))
        if not valid.all():
            return 0.0
        return float(abs(uv[1, 0] - uv[0, 0]))

    def lane_width_model(self, lane_width_m: float,
                         top_margin_px: int = 20) -> Tuple[float, float]:
        """
        Endpoints for CenterlineExtractor's linear lane-width model.

        Returns (width_at_bottom_row, width_just_below_the_horizon), so the
        extractor can be configured from geometry instead of from constants
        carried over from a different camera on a different vehicle.
        """
        bottom = self.lane_width_px_at_row(self.config.image_height - 1, lane_width_m)
        top = self.lane_width_px_at_row(self.horizon_v() + top_margin_px, lane_width_m)
        return bottom, top

    def lane_width_slope(self, lane_width_m: float) -> Tuple[float, float]:
        """
        Exact lane-width model: ``width_px = slope * (row - horizon_row)``.

        Returns ``(slope_px_per_row, horizon_row)``.

        For a pinhole above a flat plane the apparent width of a fixed ground
        width is ``f * W / Z``, and ``Z`` is proportional to
        ``1 / (v - horizon)``, so width is exactly LINEAR IN ``v - horizon``.
        One parameter, no interpolation, no clamped region.

        This replaces the two-endpoint fit in ``lane_width_model``, whose
        endpoints CenterlineExtractor anchored at the wrong rows: it measured
        the upper endpoint just below the horizon but applied it at
        ``0.5 * image_height``, then clamped everything above that. The result
        under-estimated the true width by 17% at the nearest scan row and by
        150% at the furthest, and since the pair score is Gaussian about the
        expected width, a pair of HALF the true width scored up to 11x higher
        than the correct one -- the extractor preferred one edge plus the
        centre marking over the two real edges. That is the source of the
        measured +19 cm cross-track bias.
        """
        horizon = self.horizon_v()
        v = float(self.config.image_height - 1)
        span = v - horizon
        if span <= 0:
            return 0.0, horizon
        return self.lane_width_px_at_row(v, lane_width_m) / span, horizon

    def recommended_scan_rows(self, lane_width_m: float, n_rows: int = 12,
                              min_px: float = 50.0,
                              max_px: Optional[float] = None
                              ) -> Tuple[float, ...]:
        """
        Image-height fractions at which the lane is actually resolvable.

        CenterlineExtractor scans fixed fractions inherited from BDD100K
        (0.95, 0.85, 0.75, 0.65, 0.50). Those assume a 3.5 m lane viewed from
        1.5 m. With a 0.6 m lane and a 0.2 m mount the near rows see a lane
        wider than the frame -- both edges are outside the image -- so no lane
        pair can be found there however good the segmentation is, and the
        extractor silently falls back to the drivable-area tier on every row.

        This returns fractions spanning the band where the apparent lane width
        lies between ``min_px`` (too far to resolve) and ``max_px`` (so near
        that the edges leave the frame), defaulting the upper bound to 85% of
        the image width.

        The default of 12 rows is not the extractor's 5. Five is too few once
        anything goes wrong: on a bend or with the vehicle yawed, rows whose
        road is clipped by the frame have to be discarded, and from five there
        is nothing left to steer on -- a 15 degree heading error produced an
        unusable path on every frame. Twelve rows survive that, and more than
        double the usable path length, 1.1 m to 2.4 m, because the surviving
        rows reach further. Measured cost in CenterlineExtractor.extract is
        2.6 ms to 3.0 ms, which against a 27 ms pipeline budget is not the
        constraint.

        Returns an empty tuple if no row qualifies, which is itself the answer:
        the mounting geometry needs changing, not the thresholds.
        """
        if max_px is None:
            max_px = 0.85 * self.config.image_width

        h = self.config.image_height
        usable = []
        for v in range(int(math.ceil(self.horizon_v())) + 1, h):
            w_px = self.lane_width_px_at_row(v, lane_width_m)
            if min_px <= w_px <= max_px:
                usable.append(v)

        if not usable:
            return ()

        lo, hi = min(usable), max(usable)
        if n_rows == 1:
            picks = [(lo + hi) // 2]
        else:
            picks = [int(round(hi - i * (hi - lo) / (n_rows - 1)))
                     for i in range(n_rows)]

        return tuple(round(v / (h - 1), 3) for v in picks)

    def in_image(self, uv: np.ndarray) -> np.ndarray:
        """Boolean mask of which pixel coordinates fall inside the frame."""
        uv = np.atleast_2d(uv)
        return (
            (uv[:, 0] >= 0) & (uv[:, 0] < self.config.image_width)
            & (uv[:, 1] >= 0) & (uv[:, 1] < self.config.image_height)
            & np.isfinite(uv[:, 0]) & np.isfinite(uv[:, 1])
        )

    def __repr__(self) -> str:
        c = self.config
        return (f"VirtualCamera(h={c.mount_height:.2f} m, "
                f"pitch={c.pitch_deg:.1f} deg, fov={c.fov_deg:.0f} deg, "
                f"{c.image_width}x{c.image_height}, horizon_v={self.horizon_v():.1f})")
