"""
Phase D: Time-to-Collision (TTC) Estimator
==========================================
Monocular TTC proxy from bounding-box height expansion. No depth sensor and no
optical flow — a few microseconds of CPU per obstacle.

Principle (Stein, Mano & Shashua, IEEE IV 2003): for a fixed-size object the
imaged height is inversely proportional to range, h ~ 1/Z. Differentiating,

    TTC = Z / Z_dot = -h / h_dot

so the rate at which a box grows is a direct proxy for time-to-contact.

The filter runs on *inverse* height s = 1/h rather than on h itself. This is
not a detail: for a constant closing speed,

    s = 1/h = Z / (f * H)     and     Z = Z0 - v * t

so s is exactly linear in time, while h is not. A constant-velocity model is
therefore exact in s and systematically lags in h — and lagging under-estimates
the growth rate, which *over*-estimates TTC, failing in the unsafe direction.
In inverse space,

    TTC = -s / s_dot

Measurement noise is mapped accordingly: a height jitter of sigma_h pixels
becomes sigma_h / h^2 in s, so R is recomputed per frame.

Implementation notes (frozen spec v3.1 section F1):
  * The derivative uses *measured timestamps*, never a fixed frame period. The
    perception loop runs at a variable 27-37 FPS, so assuming 30 would bias
    every estimate by up to 20%.
  * Height is filtered by a 2-state Kalman filter, not an EMA. An EMA lags for
    the same reason a constant-velocity model in h does.
  * A track must be confirmed over several consistent detections before any TTC
    is reported, and tracks survive brief detection dropouts by coasting.
  * The "is it really growing?" gate is statistical, not a fixed pixel step. A
    fixed pixel threshold silently caps the largest reportable TTC at
    dt * h / threshold, which with the old defaults (30 FPS, 2 px) was 1.65 s
    for a 100 px box — below the CAUTION and WARNING bands, making those states
    unreachable. Gating on the Kalman's own rate uncertainty removes the cap
    while still rejecting detector jitter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class TTCConfig:
    """Configuration for TTC estimation. All values are calibrate-later defaults."""

    # --- Timing -------------------------------------------------------------
    fps: float = 30.0
    """Fallback frame rate, used only when update() is called without a
    timestamp. Real timestamps always take precedence."""

    # --- Kalman filter on inverse bbox height ------------------------------
    measurement_noise_px: float = 3.0
    """Standard deviation of bounding-box height jitter from the detector, in
    pixels. Mapped into inverse-height space per frame as sigma_h / h^2."""

    process_noise_inv_s2: float = 0.01
    """Expected magnitude of d2s/dt2 where s = 1/h, in (1/px)/s^2. Non-zero
    only when the closing speed itself changes; a decelerating ego at 5 m/s^2
    with f*H ~ 900 px*m gives about 0.006, so this default carries margin."""

    initial_rate_var: float = 1e-3
    """Initial variance of the s_dot state, ((1/px)/s)^2. Deliberately large so
    the first few measurements dominate."""

    # --- Gating on "is it approaching?" -------------------------------------
    rate_sigma_gate: float = 2.0
    """Require h_dot to exceed this many standard deviations of its own
    estimated uncertainty. This is what replaces the old fixed pixel threshold,
    and it relaxes automatically as a track matures."""

    min_height_rate_px_s: float = 2.0
    """Absolute floor on h_dot, px/s. Guards against a degenerate covariance.
    Keep this small: it sets the TTC ceiling at h / min_height_rate_px_s."""

    min_consecutive_growth: int = 2
    """Frames in a row that must pass the rate gate before TTC is reported."""

    max_ttc: float = 10.0
    """Reported TTC is capped here; also the value returned when no estimate is
    available."""

    # --- Detection filtering ------------------------------------------------
    relevance_check_enabled: bool = True
    obstacle_classes: Tuple[str, ...] = ()
    """Class whitelist. EMPTY MEANS ACCEPT EVERY CLASS, which is the default.

    It used to list road users -- car, truck, bus, motorcycle, bicycle, person,
    rider. That is a reasonable prior on a road and a silent failure on an
    indoor track, where the obstacles are boxes, bottles and chairs. YOLO
    detects them; the whitelist then dropped them before they reached this
    estimator, and a detected cardboard box produced nine collisions in
    simulation with no brake event at all.

    Nothing about a collision depends on the label. What matters is where the
    object is, how big it is, whether it is in the path and whether it is
    closing -- all of which this estimator and ``obstacle_assessor.py`` measure
    directly. Set a whitelist only if a specific deployment needs one."""
    min_confidence: float = 0.35

    reject_clipped_boxes: bool = True
    """Stop trusting scale-based TTC once the box touches the frame edge.

    The estimator infers closing time from how fast the box grows. That stops
    working the moment the box stops being able to grow. At the IMX219-77's
    modelled optics -- 63.6 x 50.0 degrees, mounted 0.2 m up -- a 0.35 m object
    fills the frame height at roughly half a metre, which is exactly when
    braking matters.
    Measured on an approach at 0.8 m/s, the reported TTC at a true 0.42 s was
    1.48 s: over-estimated by a second, in the direction that brakes too late.

    It was invisible under the 120-degree camera model this was first written
    against, because there the box peaked at 262 px and never clipped.

    A clipped track keeps being tracked and reported; it is only excluded from
    supplying the frame's TTC. The near field is covered instead by the
    proximity brake in ``obstacle_assessor.py``, which ranges from the ground
    contact point and does not care how large the box is."""

    clip_margin_px: int = 2

    # --- Data association ---------------------------------------------------
    iou_match_threshold: float = 0.3
    """Minimum IoU for a detection to be associated with a track."""

    max_track_distance_px: float = 80.0
    """Centre-distance fallback, used only when IoU is zero for every pair (for
    example a fast small object that jumps clear of its previous box)."""

    min_frames_for_ttc: int = 3
    """Track confirmation: consistent detections required before TTC is trusted
    (spec F1)."""

    max_coast_frames: int = 3
    """How many consecutive missed detections a track survives before being
    dropped. Without this, one dropped frame destroys the track and restarts
    confirmation from zero."""

    # --- Deprecated ---------------------------------------------------------
    height_ema_alpha: float = 0.3
    """Unused. Retained so older calibration scripts keep importing."""

    min_height_change_px: float = 2.0
    """Unused. Superseded by rate_sigma_gate / min_height_rate_px_s. Retained
    so older calibration scripts keep importing. See the module docstring for
    why a fixed pixel threshold caps the reportable TTC."""

    min_warmup_frames: int = 8
    """Unused. Superseded by min_frames_for_ttc plus the statistical rate gate."""


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TrackedObstacle:
    """State for a single tracked obstacle across frames."""

    track_id: int
    class_name: str
    bbox: Tuple[int, int, int, int]          # x1, y1, x2, y2
    height_raw: float                        # current raw bbox height
    height_filtered: float                   # Kalman height estimate
    height_prev_filtered: float              # previous frame's estimate
    ttc: float                               # current TTC estimate (seconds)
    frames_tracked: int = 1
    relevant: bool = False                   # is the foot on drivable area?
    bbox_clipped: bool = False               # box touches the frame edge
    confidence: float = 0.0
    consecutive_growth_count: int = 0        # frames passing the rate gate

    # Kalman state, in inverse-height space s = 1/h --------------------------
    inv_height: float = 0.0                  # s estimate, 1/px
    inv_height_rate: float = 0.0             # s_dot estimate, (1/px)/s
    inv_rate_std: float = 0.0                # sqrt of s_dot variance
    height_rate: float = 0.0                 # h_dot, px/s — derived, for display
    height_rate_std: float = 0.0             # h_dot std, px/s — derived
    _p00: float = 0.0                        # covariance, s/s
    _p01: float = 0.0
    _p10: float = 0.0
    _p11: float = 0.0
    misses: int = 0                          # consecutive frames without a match
    coasting: bool = False                   # predicted, not measured, this frame

    @property
    def center_x(self) -> float:
        return (self.bbox[0] + self.bbox[2]) / 2.0

    @property
    def center_y(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2.0

    @property
    def foot_x(self) -> int:
        """Bottom-centre x of the bounding box (approximate ground contact)."""
        return int((self.bbox[0] + self.bbox[2]) / 2)

    @property
    def foot_y(self) -> int:
        """Bottom y of the bounding box."""
        return int(self.bbox[3])

    @property
    def confirmed(self) -> bool:
        """Whether the track has survived enough frames to be trusted."""
        return self.frames_tracked >= 3


@dataclass
class TTCResult:
    """Output of the TTC estimator for one frame."""

    closest_ttc: float                          # TTC of the most dangerous obstacle
    closest_obstacle: Optional[TrackedObstacle]  # obstacle with the smallest TTC
    all_tracked: List[TrackedObstacle]           # every currently tracked obstacle
    num_relevant: int                            # how many are on-road
    ttc_valid: bool                              # whether closest_ttc is trustworthy
    dt: float = 0.0                              # frame period actually used, seconds


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _iou(a: Tuple[float, float, float, float],
         b: Tuple[float, float, float, float]) -> float:
    """Intersection-over-union of two x1,y1,x2,y2 boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = ix2 - ix1
    ih = iy2 - iy1
    if iw <= 0 or ih <= 0:
        return 0.0

    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


# ---------------------------------------------------------------------------
# TTC Estimator
# ---------------------------------------------------------------------------

class TTCEstimator:
    """
    Frame-by-frame TTC estimator using monocular bbox height expansion.

    Usage:
        ttc = TTCEstimator(TTCConfig())
        result = ttc.update(detections, da_mask, timestamp=time.perf_counter())
        print(result.closest_ttc)

    Passing ``timestamp`` is strongly preferred. Without it the configured
    ``fps`` is assumed, which biases every estimate when the real loop rate
    differs.
    """

    def __init__(self, config: Optional[TTCConfig] = None) -> None:
        self.config = config or TTCConfig()
        self._tracked: List[TrackedObstacle] = []
        self._next_id: int = 0
        self._prev_timestamp: Optional[float] = None

    def reset(self) -> None:
        """Clear all tracked obstacles and the timestamp history."""
        self._tracked.clear()
        self._next_id = 0
        self._prev_timestamp = None

    # -- main entry point ----------------------------------------------------

    def update(
        self,
        detections: Optional[List[dict]] = None,
        da_mask: Optional[np.ndarray] = None,
        timestamp: Optional[float] = None,
    ) -> TTCResult:
        """
        Process one frame's detections and compute TTC.

        Args:
            detections: dicts with keys x1, y1, x2, y2, confidence, class_name.
            da_mask: binary drivable-area mask (H x W), used to decide whether
                an obstacle is actually on the road.
            timestamp: monotonic capture time in seconds. When omitted the
                configured fps is assumed.

        Returns:
            TTCResult for this frame.
        """
        if detections is None:
            detections = []

        dt = self._elapsed(timestamp)

        valid_dets = self._filter_detections(detections)
        matched, unmatched_dets, unmatched_tracks = self._match(valid_dets)

        new_tracked: List[TrackedObstacle] = []

        # Tracks with a detection this frame: predict then correct.
        for track, det in matched:
            new_tracked.append(self._update_track(track, det, dt))

        # Tracks without a detection: coast on the prediction for a few frames
        # rather than destroying the track and restarting confirmation.
        for track in unmatched_tracks:
            coasted = self._coast_track(track, dt)
            if coasted is not None:
                new_tracked.append(coasted)

        # Detections with no track: start a new one.
        for det in unmatched_dets:
            new_tracked.append(self._create_track(det))

        for track in new_tracked:
            track.relevant = self._check_relevance(track, da_mask)
            track.bbox_clipped = self._is_clipped(track, da_mask)
            track.ttc = self._compute_ttc(track)

        self._tracked = new_tracked

        relevant_tracks = [t for t in new_tracked if t.relevant]
        num_relevant = len(relevant_tracks)

        candidates = [
            t for t in relevant_tracks
            if t.ttc < self.config.max_ttc
            and t.frames_tracked >= self.config.min_frames_for_ttc
            and not (self.config.reject_clipped_boxes and t.bbox_clipped)
        ]

        if candidates:
            closest = min(candidates, key=lambda t: t.ttc)
            return TTCResult(
                closest_ttc=closest.ttc,
                closest_obstacle=closest,
                all_tracked=new_tracked,
                num_relevant=num_relevant,
                ttc_valid=True,
                dt=dt,
            )

        return TTCResult(
            closest_ttc=self.config.max_ttc,
            closest_obstacle=None,
            all_tracked=new_tracked,
            num_relevant=num_relevant,
            ttc_valid=False,
            dt=dt,
        )

    # -- timing --------------------------------------------------------------

    def _elapsed(self, timestamp: Optional[float]) -> float:
        """
        Seconds since the previous update.

        Falls back to 1/fps when no timestamp is supplied, or when the supplied
        timestamps are non-monotonic or implausibly far apart (for example after
        a pause in an offline replay).
        """
        nominal = 1.0 / max(self.config.fps, 1e-6)

        if timestamp is None:
            self._prev_timestamp = None
            return nominal

        prev = self._prev_timestamp
        self._prev_timestamp = timestamp

        if prev is None:
            return nominal

        dt = timestamp - prev
        if dt <= 0.0 or dt > 10.0 * nominal:
            return nominal
        return dt

    # -- detection filtering -------------------------------------------------

    def _filter_detections(self, detections: List[dict]) -> List[dict]:
        """Keep only obstacle-class detections above the confidence threshold."""
        obstacle_classes = set(c.lower() for c in self.config.obstacle_classes)
        result = []
        for det in detections:
            conf = det.get("confidence", 0.0)
            if conf < self.config.min_confidence:
                continue
            # An empty whitelist accepts everything: the semantic label is not
            # what determines whether an object can be collided with.
            if obstacle_classes:
                if str(det.get("class_name", "")).lower() not in obstacle_classes:
                    continue
            result.append(det)
        return result

    # -- data association ----------------------------------------------------

    def _match(
        self, detections: List[dict]
    ) -> Tuple[
        List[Tuple[TrackedObstacle, dict]],
        List[dict],
        List[TrackedObstacle],
    ]:
        """
        Associate detections to tracks by IoU, highest overlap first.

        IoU is preferred over centre distance because it is scale-aware: a box
        that is growing quickly still overlaps its predecessor heavily, whereas
        a fixed pixel radius either rejects large fast obstacles or wrongly
        links small adjacent ones. A centre-distance fallback covers the case
        where a small fast object clears its previous box entirely.
        """
        if not self._tracked or not detections:
            return [], list(detections), list(self._tracked)

        det_boxes = [
            (float(d["x1"]), float(d["y1"]), float(d["x2"]), float(d["y2"]))
            for d in detections
        ]

        pairs: List[Tuple[float, int, int]] = []
        for ti, track in enumerate(self._tracked):
            for di, box in enumerate(det_boxes):
                score = _iou(track.bbox, box)
                if score >= self.config.iou_match_threshold:
                    pairs.append((score, ti, di))

        pairs.sort(reverse=True)

        matched: List[Tuple[TrackedObstacle, dict]] = []
        used_tracks: set = set()
        used_dets: set = set()

        for _score, ti, di in pairs:
            if ti in used_tracks or di in used_dets:
                continue
            matched.append((self._tracked[ti], detections[di]))
            used_tracks.add(ti)
            used_dets.add(di)

        # Fallback: centre distance for anything IoU could not pair.
        leftover_tracks = [i for i in range(len(self._tracked)) if i not in used_tracks]
        leftover_dets = [i for i in range(len(detections)) if i not in used_dets]

        for ti in leftover_tracks:
            track = self._tracked[ti]
            best_di = -1
            best_dist = self.config.max_track_distance_px
            for di in leftover_dets:
                if di in used_dets:
                    continue
                bx1, by1, bx2, by2 = det_boxes[di]
                dx = (bx1 + bx2) / 2.0 - track.center_x
                dy = (by1 + by2) / 2.0 - track.center_y
                dist = math.hypot(dx, dy)
                if dist < best_dist:
                    best_dist = dist
                    best_di = di
            if best_di >= 0:
                matched.append((track, detections[best_di]))
                used_tracks.add(ti)
                used_dets.add(best_di)

        unmatched_dets = [d for i, d in enumerate(detections) if i not in used_dets]
        unmatched_tracks = [t for i, t in enumerate(self._tracked) if i not in used_tracks]

        return matched, unmatched_dets, unmatched_tracks

    # -- Kalman filter on inverse bbox height -------------------------------

    def _kalman_predict(self, track: TrackedObstacle, dt: float
                        ) -> Tuple[float, float, float, float, float, float]:
        """
        Constant-velocity prediction of (s, s_dot) and covariance, s = 1/h.

        F = [[1, dt], [0, 1]] with a piecewise-constant white-acceleration
        process model. Exact for a constant closing speed, which is why the
        filter runs here rather than on h.
        """
        s = track.inv_height + track.inv_height_rate * dt
        sdot = track.inv_height_rate

        p00, p01, p10, p11 = track._p00, track._p01, track._p10, track._p11

        q = self.config.process_noise_inv_s2 ** 2
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2

        n00 = p00 + dt * (p01 + p10) + dt2 * p11 + q * dt4 / 4.0
        n01 = p01 + dt * p11 + q * dt3 / 2.0
        n10 = p10 + dt * p11 + q * dt3 / 2.0
        n11 = p11 + q * dt2

        return s, sdot, n00, n01, n10, n11

    def _measurement_var(self, h_meas: float) -> float:
        """
        Variance of s = 1/h given a height jitter of measurement_noise_px.

        By propagation of uncertainty, ds/dh = -1/h^2, so sigma_s = sigma_h/h^2.
        Small boxes are therefore much noisier in inverse space, which is
        correct: a 2 px wobble on a 20 px box is far more informative-looking
        than the same wobble on a 200 px box, and must not be trusted equally.
        """
        h = max(abs(h_meas), 1.0)
        return (self.config.measurement_noise_px / (h * h)) ** 2

    def _kalman_correct(self, s_pred: float, sdot_pred: float,
                        p00: float, p01: float, p10: float, p11: float,
                        measurement_s: float, r: float
                        ) -> Tuple[float, float, float, float, float, float]:
        """Scalar measurement update on s."""
        innov = p00 + r
        if innov <= 0:
            return s_pred, sdot_pred, p00, p01, p10, p11

        k0 = p00 / innov
        k1 = p10 / innov
        residual = measurement_s - s_pred

        s = s_pred + k0 * residual
        sdot = sdot_pred + k1 * residual

        n00 = (1.0 - k0) * p00
        n01 = (1.0 - k0) * p01
        n10 = p10 - k1 * p00
        n11 = p11 - k1 * p01

        return s, sdot, n00, n01, n10, n11

    # -- track lifecycle -----------------------------------------------------

    def _create_track(self, det: dict) -> TrackedObstacle:
        """Start a new track from an unmatched detection."""
        bbox = (int(det["x1"]), int(det["y1"]), int(det["x2"]), int(det["y2"]))
        h = float(bbox[3] - bbox[1])
        tid = self._next_id
        self._next_id += 1

        h_safe = max(h, 1.0)
        s = 1.0 / h_safe
        r = self._measurement_var(h_safe)

        return TrackedObstacle(
            track_id=tid,
            class_name=det.get("class_name", "unknown"),
            bbox=bbox,
            height_raw=h,
            height_filtered=h,
            height_prev_filtered=h,
            ttc=self.config.max_ttc,
            frames_tracked=1,
            confidence=det.get("confidence", 0.0),
            inv_height=s,
            inv_height_rate=0.0,
            inv_rate_std=math.sqrt(self.config.initial_rate_var),
            height_rate=0.0,
            height_rate_std=0.0,
            _p00=r,
            _p01=0.0,
            _p10=0.0,
            _p11=self.config.initial_rate_var,
        )

    def _update_track(self, track: TrackedObstacle, det: dict,
                      dt: float) -> TrackedObstacle:
        """Advance a track that was matched to a detection this frame."""
        bbox = (int(det["x1"]), int(det["y1"]), int(det["x2"]), int(det["y2"]))
        h_raw = float(bbox[3] - bbox[1])
        h_safe = max(h_raw, 1.0)

        s_pred, sdot_pred, p00, p01, p10, p11 = self._kalman_predict(track, dt)
        s, sdot, p00, p01, p10, p11 = self._kalman_correct(
            s_pred, sdot_pred, p00, p01, p10, p11,
            1.0 / h_safe, self._measurement_var(h_safe),
        )

        sdot_std = math.sqrt(max(p11, 0.0))
        # s decreasing means h growing means the obstacle is closing.
        growth = (track.consecutive_growth_count + 1
                  if -sdot > self._rate_gate(sdot_std) else 0)

        h_filt = 1.0 / s if s > 0 else h_safe
        return TrackedObstacle(
            track_id=track.track_id,
            class_name=det.get("class_name", track.class_name),
            bbox=bbox,
            height_raw=h_raw,
            height_filtered=h_filt,
            height_prev_filtered=track.height_filtered,
            ttc=track.ttc,  # recomputed by the caller
            frames_tracked=track.frames_tracked + 1,
            confidence=det.get("confidence", 0.0),
            consecutive_growth_count=growth,
            inv_height=s,
            inv_height_rate=sdot,
            inv_rate_std=sdot_std,
            height_rate=-sdot * h_filt * h_filt,      # dh/dt = -ds/dt * h^2
            height_rate_std=sdot_std * h_filt * h_filt,
            _p00=p00, _p01=p01, _p10=p10, _p11=p11,
            misses=0,
            coasting=False,
        )

    def _coast_track(self, track: TrackedObstacle,
                     dt: float) -> Optional[TrackedObstacle]:
        """
        Advance a track that had no detection this frame.

        The Kalman prediction is kept and the covariance is allowed to grow, so
        the rate gate tightens naturally the longer the obstacle stays unseen.
        Returns None once the coasting budget is exhausted.
        """
        misses = track.misses + 1
        if misses > self.config.max_coast_frames:
            return None

        s, sdot, p00, p01, p10, p11 = self._kalman_predict(track, dt)
        sdot_std = math.sqrt(max(p11, 0.0))
        h_filt = 1.0 / s if s > 0 else track.height_filtered

        # Shift the box by the predicted height change, anchored at the foot,
        # so the corridor and relevance checks stay meaningful while coasting.
        dh = h_filt - track.height_filtered
        x1, y1, x2, y2 = track.bbox
        y1 = int(round(y1 - dh))

        return TrackedObstacle(
            track_id=track.track_id,
            class_name=track.class_name,
            bbox=(x1, y1, x2, y2),
            height_raw=track.height_raw,
            height_filtered=h_filt,
            height_prev_filtered=track.height_filtered,
            ttc=track.ttc,
            frames_tracked=track.frames_tracked + 1,
            confidence=track.confidence,
            consecutive_growth_count=track.consecutive_growth_count,
            inv_height=s,
            inv_height_rate=sdot,
            inv_rate_std=sdot_std,
            height_rate=-sdot * h_filt * h_filt,
            height_rate_std=sdot_std * h_filt * h_filt,
            _p00=p00, _p01=p01, _p10=p10, _p11=p11,
            misses=misses,
            coasting=True,
        )

    # -- TTC -----------------------------------------------------------------

    def _rate_gate(self, sdot_std: float, height: float = 0.0) -> float:
        """
        Minimum |s_dot| that counts as genuine approach, in (1/px)/s.

        Two terms: a statistical one scaling with the filter's own uncertainty
        — strict early in a track, relaxing as evidence accumulates — and a
        small absolute floor guarding against a collapsed covariance. The floor
        is specified in pixels per second for readability and converted here,
        since ds = -dh / h^2.
        """
        statistical = self.config.rate_sigma_gate * sdot_std
        if height > 1.0:
            floor = self.config.min_height_rate_px_s / (height * height)
        else:
            floor = 0.0
        return max(floor, statistical)

    def _compute_ttc(self, track: TrackedObstacle) -> float:
        """
        TTC from the inverse-height state: TTC = -s / s_dot.

        Guards, in order:
          1. the track must be confirmed over min_frames_for_ttc detections;
          2. |s_dot| must clear the statistical rate gate, with s decreasing
             (a growing box);
          3. it must have cleared that gate on consecutive frames.
        """
        cfg = self.config

        if track.frames_tracked < cfg.min_frames_for_ttc:
            return cfg.max_ttc

        s = track.inv_height
        sdot = track.inv_height_rate
        if s <= 0.0:
            return cfg.max_ttc

        # s must be shrinking for the obstacle to be closing.
        if -sdot <= self._rate_gate(track.inv_rate_std, track.height_filtered):
            return cfg.max_ttc

        if track.consecutive_growth_count < cfg.min_consecutive_growth:
            return cfg.max_ttc

        ttc = s / (-sdot)
        if ttc < 0.0:
            return cfg.max_ttc
        return min(ttc, cfg.max_ttc)

    # -- relevance -----------------------------------------------------------

    def _is_clipped(
        self, track: "TrackedObstacle", da_mask: Optional[np.ndarray]
    ) -> bool:
        """
        Whether the track's box touches a frame edge.

        A clipped box cannot grow in the clipped direction, so its scale stops
        reflecting range and the growth rate collapses towards zero. See
        ``TTCConfig.reject_clipped_boxes``.
        """
        h, w = (da_mask.shape[:2] if da_mask is not None else (384, 640))
        m = max(0, int(self.config.clip_margin_px))
        x1, y1, x2, y2 = track.bbox
        return bool(x1 <= m or y1 <= m or x2 >= w - 1 - m or y2 >= h - 1 - m)

    def _check_relevance(
        self, track: TrackedObstacle, da_mask: Optional[np.ndarray]
    ) -> bool:
        """
        Whether the obstacle's foot (bottom-centre) sits on drivable area.

        An object whose ground contact point is not on the road — a sign, a
        parked car on the verge, a false positive in the sky — cannot be hit,
        so it should not drive the speed command.
        """
        if not self.config.relevance_check_enabled:
            return True
        if da_mask is None:
            return True

        h, w = da_mask.shape[:2]
        fx = track.foot_x
        fy = track.foot_y

        if fx < 0 or fx >= w or fy < 0 or fy >= h:
            return False

        # Sample a small patch: the mask is noisy at object boundaries.
        y_start = max(0, fy - 3)
        y_end = min(h, fy + 1)
        x_start = max(0, fx - 5)
        x_end = min(w, fx + 6)

        roi = da_mask[y_start:y_end, x_start:x_end]
        return int(np.sum(roi > 0)) > 0
