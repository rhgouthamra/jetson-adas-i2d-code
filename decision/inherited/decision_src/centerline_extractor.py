from __future__ import annotations
import numpy as np
import cv2
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

@dataclass
class CenterlineConfig:
    """Configuration for centerline extraction."""
    mask_h: int = 384
    mask_w: int = 640
    scan_row_fractions: Tuple[float, ...] = (0.95, 0.85, 0.75, 0.65, 0.50)
    
    # Perspective-aware lane width
    expected_lane_width_bottom_px: int = 250
    expected_lane_width_top_px: int = 80
    lane_width_sigma_ratio: float = 0.4

    # Exact perspective model, used when both are set (see _get_expected_width).
    # width_px = lane_width_slope_px * (row - horizon_row_px)
    lane_width_slope_px: Optional[float] = None
    horizon_row_px: Optional[float] = None

    # Accept a pair only if its width is this multiple of the expected lane
    # width. Only applied when the exact model above is configured, because a
    # ratio test is meaningless against an interpolated guess. See
    # _width_plausible.
    lane_width_ratio_min: float = 0.70
    lane_width_ratio_max: float = 1.30

    # Number of lanes on the road. Above 1, the extractor stops trying to
    # deduce WHICH lane it is in from pair geometry and instead counts lanes
    # inward from the road's right-hand edge, with the lane index supplied by
    # the caller. See CenterlineExtractor.target_lane.
    num_lanes: int = 1
    # How close a lane-line cluster must sit to the drivable area's right-hand
    # boundary to be accepted as the road edge rather than an inner marking.
    edge_snap_frac: float = 0.35     # of one lane width
    # Frames the last road-edge fit may be reused for when a frame yields none.
    edge_fit_max_age: int = 8

    min_lane_width_px: int = 40
    max_lane_width_px: int = 450
    
    # Lane tracking across rows
    track_tolerance_px: int = 60  # max lateral shift to still consider "same lane line"
    
    # Pair selection weights
    weight_proximity: float = 0.4
    weight_width: float = 0.4
    weight_continuity: float = 0.2
    hysteresis_bonus: float = 0.2  # bonus for keeping previous frame's lane
    hysteresis_radius_px: int = 30
    
    min_road_width_px: int = 20
    min_ll_cluster_px: int = 3
    
    da_corridor_threshold: float = 0.6
    da_corridor_samples: int = 5
    
    ema_alpha: float = 0.3
    poly_degree: int = 2
    morph_kernel_size: int = 7
    max_stale_frames: int = 10
    
    # Obstacle footprint masking
    obstacle_mask_enabled: bool = True
    obstacle_min_confidence: float = 0.35   # ignore low-confidence false positives
    obstacle_footprint_frac: float = 1.0    # mask FULL bbox (applied to ego_component_mask
    ego_width_px: int = 60                  # width of ego vehicle in pixels for collision checking
    obstacle_classes: Tuple[str, ...] = (    # only ground-level obstacles
        "car", "truck", "bus", "motorcycle", "bicycle",
        "person", "pedestrian", "rider", "two_wheeler", "vehicle"
    )


@dataclass
class LanePair:
    """Candidate lane pair for a scan row."""
    x_left: float
    x_right: float
    width: float
    score: float = 0.0


@dataclass
class EgoLaneCorridor:
    """The selected ego-lane corridor across all valid scan rows."""
    left_boundary: List[Tuple[float, float]]
    right_boundary: List[Tuple[float, float]]
    centerline: List[Tuple[float, float]]
    width_px: List[float]
    source: str          # 'lane_lines', 'll_degraded', 'da_constrained', 'last_valid'
    da_overlap_ratio: float


@dataclass
class CenterlineResult:
    """Results of centerline extraction."""
    corridor: Optional[EgoLaneCorridor]
    centerline_points: List[Tuple[float, float]]
    left_boundaries: List[Tuple[float, float]]
    right_boundaries: List[Tuple[float, float]]
    ego_component_mask: np.ndarray
    poly_coeffs: Optional[np.ndarray]
    curvature_image_space: Optional[float]
    valid_rows: int
    total_rows: int
    is_valid: bool                  # True if a valid centerline was extracted or recovered via fallback
    obstacle_in_path: bool = False  # True if planned path intersects an obstacle bbox
    stale_frames: int = 0           # Extractor-level stale frame count (0 when normal)


class CenterlineExtractor:
    """Extracts ego-lane centerline using LL-constrained DA corridor architecture.
    
    Key design decisions (from review):
    1. ego_reference_x is FIXED at image center. It never drifts with detections.
    2. prev_lane_center is a temporal hypothesis used for hysteresis only.
    3. Lane pair identity is tracked bottom-up across rows (not re-selected independently).
    4. DA fallback constrains width around the predicted lane position.
    """
    
    def __init__(self, config: CenterlineConfig):
        self.config = config
        self.centerline_ema: Optional[List[Tuple[float, float]]] = None
        self.last_valid_corridor: Optional[EgoLaneCorridor] = None
        self.stale_frames: int = 0
        
        # FIXED ego reference — calibrated vehicle position in image.
        # Does NOT drift with detections. (Fix #1)
        self.ego_reference_x: float = config.mask_w / 2.0
        
        # Temporal lane hypothesis — where we LAST found the ego lane center.
        # Used ONLY for hysteresis bonus, NOT as the primary proximity anchor.
        self.prev_lane_center: Optional[float] = None

        # Which lane to follow, counted from the road's right-hand edge:
        # 0.0 is the rightmost lane, 1.0 the next one in. Fractional values are
        # legitimate and are how a lane change is expressed -- ramping 0 -> 1
        # over a metre of travel produces the lane-change S curve directly,
        # with no path offset applied afterwards.
        #
        # Set by the planner. The extractor does not choose it, and that is the
        # point: on a two-lane road the ego lane cannot be deduced from image
        # geometry, because the correct pair of lines is fully visible on only
        # 43.7% of scan rows and the vehicle's own position is what the
        # measurement is trying to establish.
        self.target_lane: float = 0.0

        # Last usable road-edge fit, and how many frames ago it was measured.
        self._edge_fit: Optional[Tuple[float, float]] = None
        self._edge_fit_age: int = 0

    def reset(self) -> None:
        self._edge_fit = None
        self._edge_fit_age = 0
        self.centerline_ema = None
        self.last_valid_corridor = None
        self.stale_frames = 0
        self.prev_lane_center = None

    def _get_expected_width(self, row_y: float) -> float:
        """Expected lane width in pixels at image row ``row_y``.

        When the caller knows the camera geometry it supplies the exact model
        -- width is linear in (row - horizon) for a pinhole over a flat plane --
        and no interpolation is involved. See ``VirtualCamera.lane_width_slope``.

        Otherwise fall back to interpolating between two measured endpoints,
        which is all the real-camera path can do before calibration.
        """
        slope = self.config.lane_width_slope_px
        horizon = self.config.horizon_row_px
        if slope is not None and horizon is not None:
            return max(slope * (row_y - horizon), 1.0)

        y_bottom = self.config.mask_h
        y_top = self.config.mask_h * 0.50

        y_clamped = max(y_top, min(y_bottom, row_y))
        ratio = (y_clamped - y_top) / (y_bottom - y_top)
        return self.config.expected_lane_width_top_px + ratio * (
            self.config.expected_lane_width_bottom_px - self.config.expected_lane_width_top_px
        )

    def _width_plausible(self, width: float, row_y: float) -> bool:
        """Could a pair this wide be the ego lane at this row?

        The absolute min/max gate cannot answer this: a lane subtends 546 px
        near the vehicle and 52 px near the horizon, so any fixed window wide
        enough for the near rows also admits a HALF-width pair there. Measured
        consequence: 57.7% of accepted pairs were one boundary plus the centre
        marking rather than the two boundaries, and their midpoint sits a
        quarter of a lane off centre -- the +19 cm cross-track bias.

        A ratio against the exact per-row expectation separates them cleanly,
        since the impostor sits at ~0.5. Applied only when the exact model is
        configured; against an interpolated guess the ratio means nothing, so
        the real-camera path keeps the absolute gate alone until calibration.
        """
        if (self.config.lane_width_slope_px is None
                or self.config.horizon_row_px is None):
            return True
        expected = self._get_expected_width(row_y)
        if expected <= 1.0:
            return True
        ratio = width / expected
        return (self.config.lane_width_ratio_min <= ratio
                <= self.config.lane_width_ratio_max)

    def _fit_road_edge(self, closed_ll, ego_mask, rows) -> Optional[Tuple[float, float]]:
        """
        Fit the road's right-hand edge as a line across the scan rows.

        Returns (slope, intercept) for ``u = slope * row + intercept``, or None.

        WHY A FIT RATHER THAN A PER-ROW CHOICE. Letting each row pick its own
        edge -- the rightmost cluster on that row -- holds only while the
        vehicle sits in the right-hand lane. Move left and the rightmost line
        in view becomes the DIVIDER, the row re-labels the adjacent lane as the
        ego lane, and the error is a full lane. Measured: started 15 cm to the
        left, the vehicle settled 41 cm off; started 15 cm right, where the
        shortcut happens to hold, it converged to 0.85 cm. A lane change is a
        leftward drift by definition, so this breaks the manoeuvre it is needed
        for.

        The fit uses only rows where the drivable area does NOT reach the frame
        border. There the whole road is imaged, every line is present, and the
        rightmost one is unambiguously the road edge. Those rows are far ones:
        a 0.90 m road is not fully in frame closer than 0.73 m. Near rows then
        inherit the answer instead of guessing it.

        A straight line is the right model because the demonstration road is
        straight, so its edge projects to a straight line exactly.
        """
        samples = []
        for row in rows:
            px = np.where(ego_mask[row, :] > 0)[0]
            if len(px) < self.config.min_road_width_px:
                continue
            if px.max() >= self.config.mask_w - 5:
                # Clipped on the RIGHT: the run ends at the frame border, so
                # its rightmost line may not be the road edge. Left-hand
                # clipping is NOT disqualifying -- only the right edge is being
                # identified here, and the road running off the left of frame
                # says nothing about it.
                #
                # Requiring both sides was too strict and broke the manoeuvre
                # this exists for: moving into the left lane clips the left
                # side by construction, so the fit lost its rows mid-change,
                # fell back to per-row "rightmost cluster", picked the DIVIDER,
                # and the lane offset was then applied on top of an already
                # shifted reference. Measured, heading error climbed
                # monotonically 1.9 -> 34.5 degrees and the vehicle drove off
                # the road.
                continue
            clusters = self._extract_ll_clusters(closed_ll[row, :])
            if not clusters:
                continue
            samples.append((float(row), max(clusters)))
        if len(samples) < 2:
            return None
        r = np.array([a for a, _ in samples])
        u = np.array([b for _, b in samples])
        if np.ptp(r) < 1e-6:
            return None
        slope, intercept = np.polyfit(r, u, 1)
        return float(slope), float(intercept)

    def _lane_from_right_edge(self, clusters: List[float],
                              da_left: Optional[float],
                              da_right: Optional[float],
                              row_y: float,
                              predicted_edge: Optional[float] = None
                              ) -> Optional[Tuple[float, float]]:
        """
        Locate the ego lane by counting inward from the road's RIGHT EDGE.

        Returns (x_left, x_right) of the selected lane, or None.

        WHY THE RIGHT EDGE. Measured on a straight two-lane road with the real
        models, per scan row:

            right road edge detected   92.0%
            lane divider detected      40.5%
            left road edge detected     5.7%

        The right edge is the only feature in the scene that is reliably there,
        and it is corroborated independently by the drivable area, which ends
        at the same place. Everything else is intermittent.

        WHY NOT PAIRING. Two lane lines bracket a lane, but on a three-line
        road three pairs exist and nothing in their geometry says which one the
        vehicle is in. Both lines of the ego-lane pair were visible together on
        only 43.7% of rows, and the fallback used on the rest put the centre
        half a lane out -- 16-18 cm rmse on a 0.50 m lane, with path-invalid at
        0.0% the whole time. A confident wrong answer.

        So lane identity is COMMANDED rather than deduced: ``target_lane`` says
        which lane to follow and this finds it. A fractional value is a lane
        change in progress, and produces the transition curve directly.
        """
        expected = self._get_expected_width(row_y)
        if expected <= 1.0:
            return None

        # The road's right edge is a PAINTED LINE, not the end of the drivable
        # area.
        #
        # Those are not the same thing here. On an indoor track the road is
        # tape on a floor, so the road surface and the surrounding floor are
        # the same colour and there is no visual boundary for the
        # drivable-area head to stop at. Measured: taking the edge from the
        # drivable-area boundary put it 19.7 cm OUTBOARD of the true road edge,
        # consistently, and the resulting 18.5 cm cross-track error was almost
        # exactly that. The lane-line head, by contrast, finds the right edge
        # on 92% of scan rows.
        #
        # So lines first, drivable area only as a fallback and a sanity bound.
        # The RIGHTMOST line is the right road edge. There is no ambiguity to
        # resolve: every other line on the road -- divider, far edge -- lies to
        # its left by construction, and the near scan rows clip the road on the
        # LEFT, never the right, which is why the right edge is seen on 92% of
        # rows and the left edge on 5.7%.
        #
        # Deliberately NOT validated against where the vehicle was last
        # believed to be. A plausibility window centred on the vehicle's own
        # column was tried and is worse: once the vehicle drifts, the window
        # rejects the true edge and falls back to the drivable-area boundary,
        # which is biased outward, and the error then sustains itself. Every
        # self-referential shortcut in this module has failed the same way.
        # WHICH line is the road edge comes from the drivable area; WHERE it is
        # comes from the line itself.
        #
        # Those are different accuracy requirements. The drivable-area boundary
        # is biased about 20 cm outboard on an indoor track, which is useless
        # for position but perfectly adequate for identification, because the
        # lines it has to tell apart are a full lane -- 45 cm -- apart.
        #
        # KNOWN LIMITATION, not yet fixed. Taking the rightmost line holds only
        # while the vehicle is in the right-hand lane. Started 15 cm to the
        # LEFT, the rightmost line in view becomes the DIVIDER, the vehicle
        # locks onto the lane beyond it and settles 41 cm off -- almost exactly
        # one lane width. From 15 cm to the right, where the shortcut happens
        # to hold, the same run converges to 0.85 cm.
        #
        # Choosing by nearness to the drivable-area boundary, below, does not
        # rescue it: a 0.90 m road is wider than the frame on the near scan
        # rows, so that boundary is the image border there and identifies
        # nothing. The fix needs the lane assignment decided once per frame on
        # the FAR rows, where the road does fit in frame, and then applied to
        # the near ones -- rather than each row deciding for itself.
        # THE NEAREST LINE TO THE RIGHT OF THE VEHICLE bounds the lane the
        # vehicle is in, and it is always observable. In the right-hand lane
        # that line is the road edge; in the left-hand lane it is the divider.
        #
        # Anchoring on the ROAD EDGE specifically cannot work through a left
        # lane change, because the manoeuvre moves the vehicle away from that
        # edge until it leaves the frame -- the reference is destroyed by the
        # very motion it is meant to guide. Measured, every variant of that
        # anchoring failed the same way, at commanded lane-change angles from
        # 14 to 20 degrees, ending 63-73 cm off.
        #
        # ego_reference_x is the fixed image column the vehicle occupies: a
        # calibration constant, not an estimate, so this is an observation of
        # where the vehicle sits relative to the lines rather than a guess
        # refined from its own output.
        right_of_ego = [c for c in clusters if c > self.ego_reference_x + 4]
        if right_of_ego:
            edge = min(right_of_ego)
        elif predicted_edge is not None:
            # The frame-level fit says where the road edge is at this row.
            # Snap to a real line if one is close; otherwise trust the fit.
            snap = self.config.edge_snap_frac * expected
            near = [c for c in clusters if abs(c - predicted_edge) <= snap]
            edge = min(near, key=lambda c: abs(c - predicted_edge)) if near                 else predicted_edge
        elif clusters and da_right is not None:
            edge = min(clusters, key=lambda c: abs(c - da_right))
        elif clusters:
            edge = max(clusters)
        elif da_right is not None and da_right < self.config.mask_w - 5:
            edge = da_right          # biased outward, but better than nothing
        else:
            return None

        half = expected / 2.0
        # target_lane stays 0 here: the anchor already identifies the lane the
        # vehicle occupies, so a lane CHANGE is expressed by the path profile
        # in the planner and not by asking for a different lane index.
        #
        # Asking for a lane index does NOT work here and was measured. The
        # anchor is the nearest line to the RIGHT OF THE VEHICLE, so the index
        # is relative to the vehicle, not to the road: as soon as the vehicle
        # crosses the divider the anchor re-anchors and lane 1 names the lane
        # BEYOND the target. Commanding lane 1 from the ego lane ran the
        # vehicle to -0.62 m, and from the adjacent lane to -0.97 m, on a road
        # whose left edge is -0.675.
        centre = edge - 0.5 * expected
        # The target lane's centre must actually be in the picture. During a
        # lane change the adjacent lane runs off the left of the frame on the
        # near rows -- a 0.90 m road is not fully imaged closer than 0.73 m --
        # and a centre outside the image cannot be back-projected to the
        # ground. Rejecting the row here drops it cleanly; letting it through
        # loses it silently further down and takes the path below its minimum
        # point count, which stops the vehicle mid-manoeuvre.
        if not (0.0 <= centre < self.config.mask_w):
            return None
        return centre - half, centre + half

    def _extract_ll_clusters(self, ll_row: np.ndarray) -> List[float]:
        """Extract lane-line cluster centers from a single row, filtering noise."""
        ll_pixels = np.where(ll_row > 0)[0]
        if len(ll_pixels) == 0:
            return []
        
        diffs = np.diff(ll_pixels)
        split_indices = np.where(diffs > 1)[0] + 1
        clusters = np.split(ll_pixels, split_indices)
        
        # Filter tiny noise clusters and return their mean positions
        return [float(np.mean(c)) for c in clusters if len(c) >= self.config.min_ll_cluster_px]

    def _mask_obstacle_footprints(self, da_mask: np.ndarray, 
                                   detections: List[dict]) -> np.ndarray:
        """Erase obstacle ground footprints from DA mask.
        
        For each high-confidence obstacle detection, zeros out the bottom
        portion of the bounding box (approximating where the obstacle sits
        on the road). This prevents the centerline from going through obstacles.
        
        Args:
            da_mask: Binary DA mask (will be modified in-place)
            detections: List of dicts with x1,y1,x2,y2,confidence,class_name
        
        Returns:
            Modified DA mask with obstacle footprints removed
        """
        if not self.config.obstacle_mask_enabled or not detections:
            return da_mask
        
        obstacle_classes = set(c.lower() for c in self.config.obstacle_classes)
        
        for det in detections:
            cls = det.get("class_name", "").lower()
            conf = det.get("confidence", 0.0)
            
            # Skip non-obstacle classes and low-confidence detections
            if cls not in obstacle_classes:
                continue
            if conf < self.config.obstacle_min_confidence:
                continue
            
            x1 = max(0, int(det["x1"]))
            y1 = max(0, int(det["y1"]))
            x2 = min(self.config.mask_w, int(det["x2"]))
            y2 = min(self.config.mask_h, int(det["y2"]))
            
            # Bottom portion = ground footprint
            bbox_h = y2 - y1
            footprint_top = y2 - int(bbox_h * self.config.obstacle_footprint_frac)
            
            # Zero out the footprint region
            da_mask[footprint_top:y2, x1:x2] = 0
        
        return da_mask

    def _score_pair(self, pair: LanePair, row_y: float, prev_row_center: Optional[float]) -> float:
        """Score a lane pair using fixed ego reference + width + continuity + hysteresis.
        
        Fix #1: Proximity is measured to self.ego_reference_x (FIXED),
        NOT to a drifting anchor. Temporal hysteresis is a separate bonus.
        """
        expected_w = self._get_expected_width(row_y)
        sigma = expected_w * self.config.lane_width_sigma_ratio
        
        # 1. Width plausibility (Gaussian)
        width_score = np.exp(-0.5 * ((pair.width - expected_w) / max(sigma, 1.0))**2)
        
        # 2. Proximity to FIXED ego reference (NOT drifting anchor)
        center = (pair.x_left + pair.x_right) / 2.0
        prox_score = max(0.0, 1.0 - abs(center - self.ego_reference_x) / (self.config.mask_w / 2.0))
        
        # 3. Spatial continuity with previous row
        cont_score = 1.0
        if prev_row_center is not None:
            cont_score = max(0.0, 1.0 - abs(center - prev_row_center) / 100.0)
        
        # Base score
        score = (self.config.weight_proximity * prox_score +
                 self.config.weight_width * width_score +
                 self.config.weight_continuity * cont_score)
        
        # 4. Temporal hysteresis bonus (separate from proximity)
        # This prevents lane-switching between frames, but does NOT
        # redefine where the vehicle physically is.
        if self.prev_lane_center is not None:
            if abs(center - self.prev_lane_center) < self.config.hysteresis_radius_px:
                score += self.config.hysteresis_bonus
        
        return score

    def _validate_pair_with_da(self, pair: LanePair, row_idx: int, 
                                ego_component_mask: np.ndarray) -> float:
        """Check what fraction of the pair corridor overlaps with DA mask."""
        samples = np.linspace(pair.x_left, pair.x_right, self.config.da_corridor_samples).astype(int)
        samples = np.clip(samples, 0, self.config.mask_w - 1)
        hits = np.sum(ego_component_mask[row_idx, samples] > 0)
        return hits / self.config.da_corridor_samples

    def extract(self, da_mask: np.ndarray, ll_mask: Optional[np.ndarray] = None,
                detections: Optional[List[dict]] = None) -> CenterlineResult:
        """Extract ego-lane centerline using the 3-tier architecture.
        
        Tier 1: LL pair + DA validation → ego-lane corridor
        Tier 2: LL pair without DA (degraded)
        Tier 3: DA-only constrained corridor (degraded)
        Fallback: last valid corridor (time-limited)
        
        Args:
            da_mask: Drivable area mask (H, W), binary or 0/255
            ll_mask: Lane line mask (H, W), optional
            detections: YOLO detections list, optional. Each dict has
                        x1,y1,x2,y2,confidence,class_name
        """
        # === Step 1: Clean masks and extract DA ego component ===
        binary_da = (da_mask > 0).astype(np.uint8) * 255
        kernel = np.ones((self.config.morph_kernel_size, self.config.morph_kernel_size), np.uint8)
        closed_da = cv2.morphologyEx(binary_da, cv2.MORPH_CLOSE, kernel)
        
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed_da, connectivity=8)
        ego_component_mask = np.zeros_like(closed_da)
        if num_labels > 1:
            bottom_rows = closed_da[-3:, :]
            bottom_labels = labels[-3:, :]
            valid_labels_at_bottom = set(bottom_labels[bottom_rows > 0])
            valid_labels_at_bottom.discard(0)
            
            best_label = -1
            max_area = 0
            search_labels = valid_labels_at_bottom if valid_labels_at_bottom else range(1, num_labels)
            for label in search_labels:
                area = stats[label, cv2.CC_STAT_AREA]
                if area > max_area:
                    max_area = area
                    best_label = label
            if best_label != -1:
                ego_component_mask = (labels == best_label).astype(np.uint8)

        # === Step 1b: Obstacle footprint masking ===
        # Applied AFTER morphology close (which fills small gaps) and AFTER
        # connected component extraction, so the holes actually persist.
        if detections:
            self._mask_obstacle_footprints(ego_component_mask, detections)

        # Clean LL mask
        closed_ll = None
        if ll_mask is not None:
            binary_ll = (ll_mask > 0).astype(np.uint8) * 255
            closed_ll = cv2.morphologyEx(binary_ll, cv2.MORPH_CLOSE, kernel)

        # === Step 2: Bottom-up scan with lane tracking (Fix #4) ===
        corridor_left = []
        corridor_right = []
        corridor_center = []
        corridor_widths = []
        sources = []
        blocked_rows = 0          # rows whose centre has an obstacle on it
        # Rows whose drivable-area run is clipped at BOTH frame edges, so its
        # midpoint measures the visible strip rather than the lane. Kept aside
        # and merged only if too few real observations survive.
        weak_rows = []

        da_overlap_hits = 0
        da_overlap_total = 0
        
        # Scan bottom-up for spatial continuity
        row_fractions = sorted(self.config.scan_row_fractions, reverse=True)
        
        # One road-edge fit per FRAME, on the rows where the road is fully in
        # frame, then shared by every row. See _fit_road_edge.
        edge_fit = None
        if self.config.num_lanes > 1 and closed_ll is not None:
            edge_fit = self._fit_road_edge(
                closed_ll, ego_component_mask,
                [min(int(f * self.config.mask_h), self.config.mask_h - 1)
                 for f in self.config.scan_row_fractions])
            if edge_fit is not None:
                self._edge_fit, self._edge_fit_age = edge_fit, 0
            elif (self._edge_fit is not None
                  and self._edge_fit_age < self.config.edge_fit_max_age):
                # HOLD the last measurement rather than guess per row.
                #
                # Without this the fallback is "rightmost cluster on this row",
                # which during a lane change picks the DIVIDER and jumps the
                # reference a full lane. That extra offset increases the yaw,
                # the yaw swings the road diagonally across the frame until the
                # right edge clips, which breaks the fit again -- a feedback
                # loop. Measured, heading error ran away to 39.7 degrees and
                # the vehicle stalled with 1 of 12 scan rows usable.
                #
                # A road edge moves slowly between frames at 30 Hz, so holding
                # a real measurement for a few frames is far better evidence
                # than a fresh guess. It is bounded so that a genuinely lost
                # edge does not persist indefinitely.
                self._edge_fit_age += 1
                edge_fit = self._edge_fit

        # Lane tracking state across rows (Fix #4)
        tracked_left = None   # x-position of the left lane boundary we're tracking
        tracked_right = None  # x-position of the right lane boundary we're tracking
        prev_row_center = None
        
        for row_frac in row_fractions:
            row_idx = int(row_frac * self.config.mask_h)
            row_idx = min(row_idx, self.config.mask_h - 1)
            
            # --- DA bounds at this row ---
            row_pixels_da = np.where(ego_component_mask[row_idx, :] > 0)[0]
            
            # --- Exclude obstacle bboxes from DA pixels at this row ---
            if len(row_pixels_da) > 0 and detections and self.config.obstacle_mask_enabled:
                obstacle_classes = set(c.lower() for c in self.config.obstacle_classes)
                exclude_mask = np.ones(len(row_pixels_da), dtype=bool)
                for det in detections:
                    cls = det.get("class_name", "").lower()
                    conf = det.get("confidence", 0.0)
                    if cls not in obstacle_classes or conf < self.config.obstacle_min_confidence:
                        continue
                    # Extend bbox by a safety margin for perspective
                    safety_y = 30
                    safety_x = 25  # lateral margin
                    dy1 = int(det["y1"]) - safety_y
                    dy2 = int(det["y2"]) + safety_y
                    dx1 = int(det["x1"]) - safety_x
                    dx2 = int(det["x2"]) + safety_x
                    if dy1 <= row_idx <= dy2:
                        # Mark pixels within this obstacle's x-range for exclusion
                        exclude_mask &= ~((row_pixels_da >= dx1) & (row_pixels_da <= dx2))
                row_pixels_da = row_pixels_da[exclude_mask]
            
            da_width = len(row_pixels_da)
            da_left, da_right = None, None
            if da_width >= self.config.min_road_width_px:
                da_left = float(np.min(row_pixels_da))
                da_right = float(np.max(row_pixels_da))
            
            # --- LL clusters at this row ---
            ll_clusters = []
            if closed_ll is not None:
                ll_clusters = self._extract_ll_clusters(closed_ll[row_idx, :])
            
            best_pair = None
            overlap = 0.0
            lane_indexed = False

            # === Tier 0: multi-lane roads are indexed, not deduced ===
            # On a road with more than one lane, which lane the vehicle is in
            # cannot be read off the geometry of a pair of lines. Count inward
            # from the road's right edge instead, with the lane index supplied
            # by the planner. See _lane_from_right_edge.
            if self.config.num_lanes > 1:
                predicted = (edge_fit[0] * row_idx + edge_fit[1]
                             if edge_fit is not None else None)
                bounds = self._lane_from_right_edge(
                    ll_clusters, da_left, da_right, row_idx, predicted)
                if bounds is not None:
                    xl, xr = bounds
                    best_pair = LanePair(x_left=xl, x_right=xr, width=xr - xl)
                    overlap = self._validate_pair_with_da(
                        best_pair, row_idx, ego_component_mask)
                    lane_indexed = True

            # === Tier 1/2: LL-based ego-lane selection ===
            if best_pair is None and len(ll_clusters) >= 2:
                
                # --- Fix #4: TRACKING MODE ---
                # If we already selected a pair at a lower row, try to track
                # those same physical lane lines upward.
                if tracked_left is not None and tracked_right is not None:
                    nearest_left = min(ll_clusters, key=lambda c: abs(c - tracked_left))
                    nearest_right = min(ll_clusters, key=lambda c: abs(c - tracked_right))
                    
                    left_ok = abs(nearest_left - tracked_left) < self.config.track_tolerance_px
                    right_ok = abs(nearest_right - tracked_right) < self.config.track_tolerance_px
                    different = nearest_left < nearest_right  # must be distinct boundaries
                    
                    if left_ok and right_ok and different:
                        w = nearest_right - nearest_left
                        if (self.config.min_lane_width_px <= w <= self.config.max_lane_width_px
                                and self._width_plausible(w, row_idx)):
                            tracked_pair = LanePair(x_left=nearest_left, x_right=nearest_right, width=w)
                            # Validate with DA
                            overlap = self._validate_pair_with_da(tracked_pair, row_idx, ego_component_mask)
                            if overlap >= self.config.da_corridor_threshold:
                                best_pair = tracked_pair
                            elif da_width < self.config.min_road_width_px:
                                # DA weak, but tracking succeeded — accept degraded
                                best_pair = tracked_pair
                                overlap = 0.0
                
                # --- SELECTION MODE ---
                # First row (no tracking yet), or tracking failed.
                if best_pair is None:
                    # Generate all valid pairs
                    pairs = []
                    for i in range(len(ll_clusters)):
                        for j in range(i + 1, len(ll_clusters)):
                            w = ll_clusters[j] - ll_clusters[i]
                            if (self.config.min_lane_width_px <= w <= self.config.max_lane_width_px
                                    and self._width_plausible(w, row_idx)):
                                p = LanePair(x_left=ll_clusters[i], x_right=ll_clusters[j], width=w)
                                p.score = self._score_pair(p, row_idx, prev_row_center)
                                pairs.append(p)
                    
                    # Sort by score descending
                    pairs.sort(key=lambda p: p.score, reverse=True)
                    
                    # DA validation: try top pairs until one validates
                    for p in pairs:
                        overlap = self._validate_pair_with_da(p, row_idx, ego_component_mask)
                        if overlap >= self.config.da_corridor_threshold:
                            best_pair = p
                            break
                    
                    # Degraded: LL pair without DA validation
                    if best_pair is None and len(pairs) > 0 and da_width < self.config.min_road_width_px:
                        best_pair = pairs[0]
                        overlap = 0.0

            # === Tier 2b: one visible line + the known lane width ===
            #
            # Pairing needs BOTH boundaries inside the frame. At RC scale that
            # holds on 7.2% of scan rows (measured in the closed loop: the left
            # boundary is off-frame 66.8% of the time, the right 51.0%), so on
            # most rows the pairing tiers above have no input at all and the
            # extractor drops to the drivable-area fallback.
            #
            # One line is enough. The lane centre is half a lane away from a
            # boundary, and _get_expected_width gives that offset in pixels
            # exactly -- width is linear in (row - horizon) for a pinhole over
            # a flat plane. A centre marking needs no offset at all.
            #
            # Which line a cluster IS gets decided against the DRIVABLE-AREA
            # mask, never against prev_row_center: a cluster sitting at the
            # edge of the road is a boundary, one well inside it is an in-lane
            # marking. Classifying by "closest to where I thought I was" would
            # make any lateral error self-sustaining, which is the failure this
            # tier exists to remove. prev_row_center only breaks ties between
            # equally plausible clusters.
            single_cue = None
            if best_pair is None and ll_clusters:
                expected_px = self._get_expected_width(row_idx)
                half = expected_px / 2.0
                anchor = (prev_row_center if prev_row_center is not None
                          else self.ego_reference_x)
                edge_tol = max(half / 2.0, 8.0)
                # A drivable-area run that reaches the frame edge is clipped,
                # so its end is the image border and not a road boundary.
                road_l = da_left if (da_left is not None and da_left > 4) else None
                road_r = (da_right if (da_right is not None
                                       and da_right < self.config.mask_w - 5)
                          else None)

                best_c, best_score = None, -1.0
                for cu in ll_clusters:
                    if road_l is not None and abs(cu - road_l) <= edge_tol:
                        cand, kind = cu + half, 'left_edge'
                    elif road_r is not None and abs(cu - road_r) <= edge_tol:
                        cand, kind = cu - half, 'right_edge'
                    elif road_l is not None or road_r is not None:
                        # A line well inside the road is either an in-lane
                        # centre marking or a LANE DIVIDER, and by position
                        # alone the two are identical -- the drivable-area head
                        # is binary and marks both lanes as one region. They
                        # differ in one measurable way: the nearest road edge
                        # is HALF a lane from a centre marking and a FULL lane
                        # from a divider.
                        #
                        # Getting this wrong costs exactly half a lane:
                        # measured on a two-lane track, taking the divider as a
                        # centre marking gave 19.35 cm rmse on a 0.45 m lane
                        # with the vehicle tracking the divider itself.
                        dl = (cu - road_l) if road_l is not None else float('inf')
                        dr = (road_r - cu) if road_r is not None else float('inf')
                        near = min(dl, dr)
                        tol = 0.35 * expected_px
                        if abs(near - half) <= tol:
                            cand, kind = cu, 'centre_mark'
                        elif abs(near - expected_px) <= tol:
                            # A divider. The ego lane is whichever side of it
                            # the vehicle is on, and ego_reference_x is where
                            # the vehicle is -- a calibration constant, not an
                            # estimate that could drift.
                            if self.ego_reference_x < cu:
                                cand, kind = cu - half, 'divider_left'
                            else:
                                cand, kind = cu + half, 'divider_right'
                        else:
                            continue  # neither: no safe interpretation
                    else:
                        continue  # no DA evidence: refuse to guess
                    if not (0 <= cand < self.config.mask_w):
                        continue
                    if road_l is not None and road_r is not None:
                        if not (road_l - edge_tol <= cand <= road_r + edge_tol):
                            continue
                    score = 1.0 - min(abs(cand - anchor) /
                                      (self.config.mask_w / 2.0), 1.0)
                    if kind == 'centre_mark':
                        score += 0.1   # a marking on the path beats an inferred offset
                    if score > best_score:
                        best_score, best_c, single_cue = score, cand, kind

                if best_c is not None:
                    best_pair = LanePair(x_left=best_c - half,
                                         x_right=best_c + half,
                                         width=2.0 * half)
                    overlap = self._validate_pair_with_da(
                        best_pair, row_idx, ego_component_mask)
                else:
                    single_cue = None

            # === Record result for this row ===
            if best_pair is not None:
                # LL-based result (Tier 1 or 2)
                c = (best_pair.x_left + best_pair.x_right) / 2.0
                
                # --- OBSTACLE CHECK: skip if center is inside an obstacle bbox ---
                center_blocked = False
                if detections and self.config.obstacle_mask_enabled:
                    obstacle_classes = set(cl.lower() for cl in self.config.obstacle_classes)
                    for det in detections:
                        cls = det.get("class_name", "").lower()
                        conf = det.get("confidence", 0.0)
                        if cls not in obstacle_classes or conf < self.config.obstacle_min_confidence:
                            continue
                        safety_y, safety_x = 30, 25
                        if (int(det["y1"]) - safety_y <= row_idx <= int(det["y2"]) + safety_y and
                            int(det["x1"]) - safety_x <= c <= int(det["x2"]) + safety_x):
                            center_blocked = True
                            break
                
                if center_blocked:
                    # The lane is still THERE; something is standing on it.
                    #
                    # This used to drop the row. That conflates two different
                    # questions -- "where is the lane" and "is the lane usable"
                    # -- and the second one already has an owner: the result
                    # carries obstacle_in_path, and the safety supervisor
                    # brakes on it as its top priority.
                    #
                    # Deleting the geometry instead leaves nothing to reason
                    # with. On a two-lane road it is fatal: the corridor the
                    # overtake needs to shift into the adjacent lane is gone,
                    # so no path exists, so the vehicle stops, so the manoeuvre
                    # never starts. Measured with the real models, 90.7% of
                    # frames with no valid path and the vehicle stalled 2.03 m
                    # into a 4.30 m road.
                    blocked_rows += 1
                
                corridor_left.append((best_pair.x_left, float(row_idx)))
                corridor_right.append((best_pair.x_right, float(row_idx)))
                corridor_center.append((c, float(row_idx)))
                corridor_widths.append(best_pair.width)
                prev_row_center = c
                
                # Update tracking state for next row (Fix #4).
                # Single-cue bounds are inferred, not observed lane lines, so
                # they must not become tracking targets -- the next row would
                # hunt for a line that was never detected.
                if single_cue is None and not lane_indexed:
                    tracked_left = best_pair.x_left
                    tracked_right = best_pair.x_right
                
                da_overlap_hits += overlap * self.config.da_corridor_samples
                da_overlap_total += self.config.da_corridor_samples
                
                if lane_indexed:
                    sources.append('lane_indexed')
                elif single_cue is not None:
                    sources.append('ll_' + single_cue)
                elif overlap >= self.config.da_corridor_threshold:
                    sources.append('lane_lines')
                else:
                    sources.append('ll_degraded')
                    
            elif da_left is not None:
                # === Tier 3: DA fallback — CONSTRAINED corridor (Fix #3) ===
                raw_da_center = (da_left + da_right) / 2.0
                raw_da_width = da_right - da_left
                expected_w = self._get_expected_width(row_idx)
                
                # --- Is either end of this run a real road boundary? ---
                #
                # A drivable-area run that reaches the frame edge is CLIPPED:
                # its end is the image border, not the road. At RC scale that
                # is the normal case, because a 0.6 m lane subtends 860 px in a
                # 640 px frame at 0.34 m ahead -- the boundaries are simply
                # outside the picture on the near rows. Taking the midpoint of
                # a clipped run measures the middle of the VISIBLE STRIP, which
                # is wherever the camera happens to point, so it cannot correct
                # a lateral offset and quietly behaves as "follow your nose".
                #
                # Measured: both boundaries lie inside the frame on 7.2% of
                # scan rows; the left is off-frame 66.8% of the time, the
                # right 51.0%.
                edge = 4.0
                left_real = da_left > edge
                right_real = da_right < self.config.mask_w - 1 - edge

                if not left_real and not right_real:
                    # Both ends clipped: this row carries no lateral
                    # information, so its midpoint is not a measurement of
                    # anything. Set it aside rather than discarding it.
                    #
                    # Discarding outright was tried and is worse: on a 0.36 m
                    # lane it took path-invalid frames from 5.0% to 44.2%,
                    # because the narrow road is clipped on most rows. A
                    # vehicle with no path at all is not safer than one with a
                    # weak path -- it simply stops. These rows are merged back
                    # below if, and only if, too few real observations survive.
                    weak_rows.append((row_idx, da_left, da_right,
                                      (da_left + da_right) / 2.0))
                    continue

                if left_real != right_real:
                    # Exactly one true boundary. The lane centre is half a lane
                    # inwards from it, and the exact perspective model gives
                    # that offset in pixels. This is a real observation, unlike
                    # a midpoint taken around our own previous estimate.
                    half_w = expected_w / 2.0
                    if left_real:
                        c_est = da_left + half_w
                    else:
                        c_est = da_right - half_w
                    constrained_left = c_est - half_w
                    constrained_right = c_est + half_w
                    da_source = 'da_left_edge' if left_real else 'da_right_edge'
                elif raw_da_width > expected_w * 1.3:  # 30% margin before constraining
                    # Multi-lane scenario: crop to one lane. WHICH lane is the
                    # whole question, and the answer is the one the vehicle is
                    # standing in.
                    #
                    # Within a frame, the row below has already identified it,
                    # so continue upward from there. With no row below --
                    # the bottom scan row -- anchor on ego_reference_x, the
                    # fixed image column the vehicle occupies. That is a
                    # calibration constant, not an estimate.
                    #
                    # It previously fell back to raw_da_center, the midpoint of
                    # the whole road, and then to the previous FRAME's centre.
                    # On a two-lane road the first of those puts the path on
                    # the lane DIVIDER and the second holds it there: measured
                    # rmse 19.35 cm and max 19.68 cm on a 0.45 m lane, a nearly
                    # constant offset of half a lane, with the vehicle
                    # straddling the divider and covering 0.09 laps in 30 s.
                    predict_center = prev_row_center
                    if predict_center is None:
                        predict_center = self.ego_reference_x
                    
                    half_w = expected_w / 2.0
                    constrained_left = max(da_left, predict_center - half_w)
                    constrained_right = min(da_right, predict_center + half_w)
                    
                    if constrained_right - constrained_left < self.config.min_lane_width_px:
                        constrained_left = da_left
                        constrained_right = da_right
                    # Both road edges are real but the run is wider than one
                    # lane, so this is a multi-lane road and the crop needs to
                    # know WHICH lane is ours. prev_row_center is the only
                    # available identity signal until the overtake state
                    # machine supplies a target lane.
                    da_source = 'da_constrained'
                else:
                    # Both boundaries visible and about one lane apart: the
                    # run IS the ego lane, so its midpoint is the centre.
                    constrained_left = da_left
                    constrained_right = da_right
                    da_source = 'da_both_edges'
                
                c = (constrained_left + constrained_right) / 2.0
                
                # --- OBSTACLE CHECK: skip if center is inside an obstacle bbox ---
                center_blocked = False
                if detections and self.config.obstacle_mask_enabled:
                    obstacle_classes = set(cl.lower() for cl in self.config.obstacle_classes)
                    for det in detections:
                        cls = det.get("class_name", "").lower()
                        conf = det.get("confidence", 0.0)
                        if cls not in obstacle_classes or conf < self.config.obstacle_min_confidence:
                            continue
                        safety_y, safety_x = 30, 25
                        if (int(det["y1"]) - safety_y <= row_idx <= int(det["y2"]) + safety_y and
                            int(det["x1"]) - safety_x <= c <= int(det["x2"]) + safety_x):
                            center_blocked = True
                            break
                
                if center_blocked:
                    # The lane is still THERE; something is standing on it.
                    #
                    # This used to drop the row. That conflates two different
                    # questions -- "where is the lane" and "is the lane usable"
                    # -- and the second one already has an owner: the result
                    # carries obstacle_in_path, and the safety supervisor
                    # brakes on it as its top priority.
                    #
                    # Deleting the geometry instead leaves nothing to reason
                    # with. On a two-lane road it is fatal: the corridor the
                    # overtake needs to shift into the adjacent lane is gone,
                    # so no path exists, so the vehicle stops, so the manoeuvre
                    # never starts. Measured with the real models, 90.7% of
                    # frames with no valid path and the vehicle stalled 2.03 m
                    # into a 4.30 m road.
                    blocked_rows += 1
                
                corridor_left.append((constrained_left, float(row_idx)))
                corridor_right.append((constrained_right, float(row_idx)))
                corridor_center.append((c, float(row_idx)))
                corridor_widths.append(constrained_right - constrained_left)
                prev_row_center = c
                
                da_overlap_hits += self.config.da_corridor_samples
                da_overlap_total += self.config.da_corridor_samples
                sources.append(da_source)
        
        # === Step 2b: fall back to the clipped rows only if we must ===
        # A clipped run's midpoint is the centre of the visible strip, so it
        # tends to follow the camera rather than correct toward the lane. It is
        # still better than no path at all, so it is used only when fewer than
        # three real observations survive, and it is tagged so the frame is
        # visibly degraded rather than silently wrong.
        if len(corridor_center) < 3 and weak_rows:
            for row_idx, w_left, w_right, w_c in weak_rows:
                corridor_left.append((w_left, float(row_idx)))
                corridor_right.append((w_right, float(row_idx)))
                corridor_center.append((w_c, float(row_idx)))
                corridor_widths.append(w_right - w_left)
                sources.append('da_clipped')
            # The scan runs bottom-up, so restore that ordering after merging.
            order = sorted(range(len(corridor_center)),
                           key=lambda i: -corridor_center[i][1])
            corridor_left = [corridor_left[i] for i in order]
            corridor_right = [corridor_right[i] for i in order]
            corridor_center = [corridor_center[i] for i in order]
            corridor_widths = [corridor_widths[i] for i in order]
            sources = [sources[i] for i in order]

        # === Step 3: Assemble result ===
        valid_rows = len(corridor_center)
        is_valid = valid_rows >= 3
        
        corridor = None
        smoothed_center = []
        
        if is_valid:
            # The source that actually carried the frame, meaning the one used
            # by most scan rows.
            #
            # This was a priority ladder -- 'lane_lines' if ANY row paired,
            # else 'll_degraded', else 'da_constrained'. A frame where one row
            # of twelve found a lane pair and the other eleven fell back was
            # therefore reported as lane-line derived, which made the tier mix
            # useless for diagnosis and hid the fallback tiers entirely.
            source_counts = Counter(sources)
            final_source = (source_counts.most_common(1)[0][0]
                            if source_counts else 'da_constrained')
            
            # EMA smoothing on centerline
            if self.centerline_ema is not None and len(self.centerline_ema) == len(corridor_center):
                alpha = self.config.ema_alpha
                for i in range(len(corridor_center)):
                    raw_x, raw_y = corridor_center[i]
                    prev_x, prev_y = self.centerline_ema[i]
                    sx = alpha * raw_x + (1.0 - alpha) * prev_x
                    sy = alpha * raw_y + (1.0 - alpha) * prev_y
                    smoothed_center.append((sx, sy))
            else:
                smoothed_center = list(corridor_center)
            
            self.centerline_ema = smoothed_center
            overlap_ratio = da_overlap_hits / da_overlap_total if da_overlap_total > 0 else 0.0
            
            corridor = EgoLaneCorridor(
                left_boundary=corridor_left,
                right_boundary=corridor_right,
                centerline=smoothed_center,
                width_px=corridor_widths,
                source=final_source,
                da_overlap_ratio=overlap_ratio
            )
            
            self.last_valid_corridor = corridor
            self.stale_frames = 0
            # Update temporal lane hypothesis (Fix #1: this is NOT the proximity anchor)
            self.prev_lane_center = smoothed_center[0][0]
            
        else:
            # === Fallback: use last valid corridor for limited time ===
            if self.last_valid_corridor is not None and self.stale_frames < self.config.max_stale_frames:
                corridor = EgoLaneCorridor(
                    left_boundary=self.last_valid_corridor.left_boundary,
                    right_boundary=self.last_valid_corridor.right_boundary,
                    centerline=self.last_valid_corridor.centerline,
                    width_px=self.last_valid_corridor.width_px,
                    source='last_valid',
                    da_overlap_ratio=self.last_valid_corridor.da_overlap_ratio
                )
                self.stale_frames += 1
                is_valid = True
                smoothed_center = corridor.centerline
                corridor_left = corridor.left_boundary
                corridor_right = corridor.right_boundary
            else:
                corridor = None
                is_valid = False
                smoothed_center = []
                corridor_left = []
                corridor_right = []
                self.prev_lane_center = None

        # === Step 4: Polynomial fit (diagnostic curvature) ===
        poly_coeffs = None
        curvature = None
        if len(smoothed_center) >= 3:
            xs = np.array([p[0] for p in smoothed_center])
            ys = np.array([p[1] for p in smoothed_center])
            try:
                coeffs = np.polyfit(ys, xs, deg=self.config.poly_degree)
                poly_coeffs = coeffs
                if len(ys) > 0:
                    y_eval = ys[0]
                    A, B = coeffs[0], coeffs[1]
                    # IMAGE SPACE ONLY curvature (diagnostic, not for speed control)
                    k = abs(2 * A) / ((1 + (2 * A * y_eval + B)**2)**1.5)
                    curvature = float(k)
            except np.linalg.LinAlgError:
                pass

        # === Step 5: Check if planned path intersects any obstacle ===
        obstacle_in_path = False
        if poly_coeffs is not None and detections:
            obstacle_classes = set(c.lower() for c in self.config.obstacle_classes)
            for det in (detections or []):
                cls = det.get("class_name", "").lower()
                conf = det.get("confidence", 0.0)
                if cls not in obstacle_classes or conf < self.config.obstacle_min_confidence:
                    continue
                
                x1, y1 = int(det["x1"]), int(det["y1"])
                x2, y2 = int(det["x2"]), int(det["y2"])
                
                # Sample the polynomial curve at several y-values within the bbox
                test_ys = np.linspace(y1, y2, 5)
                hw = self.config.ego_width_px / 2.0
                for ty in test_ys:
                    # x = A*y^2 + B*y + C
                    curve_x = np.polyval(poly_coeffs, ty)
                    if (curve_x - hw <= x2) and (curve_x + hw >= x1):
                        obstacle_in_path = True
                        break
                if obstacle_in_path:
                    break

        return CenterlineResult(
            corridor=corridor,
            centerline_points=smoothed_center,
            left_boundaries=corridor_left if is_valid and corridor else [],
            right_boundaries=corridor_right if is_valid and corridor else [],
            ego_component_mask=ego_component_mask,
            poly_coeffs=poly_coeffs,
            curvature_image_space=curvature,
            valid_rows=valid_rows,
            total_rows=len(self.config.scan_row_fractions),
            is_valid=is_valid,
            obstacle_in_path=obstacle_in_path,
            stale_frames=self.stale_frames
        )
