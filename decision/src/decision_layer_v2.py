"""
decision_layer_v2.py -- path_v2 decision layer = the INHERITED DecisionLayer with one substitution.

NEW CODE (path_v2). Subclasses inherited/jetson/decision_layer.py::DecisionLayer without editing it.
The only change: ``self.extractor`` is the Phase 3a SceneCorridorExtractor instead of CenterlineExtractor.
step(), PerceptionMonitor, HomographyPathProvider, TTCEstimator, ObstacleAssessor, OvertakePlanner,
PurePursuitController, the speed law and every parameter are the inherited ones (MD5s in docs/protected_md5.csv).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.environ.setdefault("DECISION_SRC", os.path.join(ROOT, "inherited", "decision_src"))
for p in (HERE, os.path.join(ROOT, "inherited", "jetson")):
    if p not in sys.path:
        sys.path.insert(0, p)

from decision_layer import CarConfig, DecisionLayer, scale_detections  # noqa: E402,F401  (inherited, unmodified)
from scene_corridor import SceneCorridorConfig, SceneCorridorExtractor  # noqa: E402


class DecisionLayerV2(DecisionLayer):
    """Phase 3a: SceneCorridorExtractor."""

    def __init__(self, car: CarConfig = None, scene: SceneCorridorConfig = None):
        super().__init__(car)
        self.extractor = SceneCorridorExtractor(self._derived_config(), scene)
        self.extractor.reset()


class DecisionLayerV3c(DecisionLayer):
    """Phase 3c: scene-validity gate + SceneCorridorExtractor3b."""

    def __init__(self, car: CarConfig = None, scene: SceneCorridorConfig = None, tracker=None, gate=None):
        from scene_gate import SceneCorridorExtractor3c
        super().__init__(car)
        self.extractor = SceneCorridorExtractor3c(self._derived_config(), scene, tracker, gate)
        self.extractor.reset()


class DecisionLayerV4(DecisionLayer):
    """Phase 4: carriageway constraint + scene gate + 3b tracker. traffic_side 'right' (US/UAE) or 'left'."""

    def __init__(self, car: CarConfig = None, traffic_side: str = "right", scene=None, tracker=None, gate=None):
        from carriageway import CarriagewayConfig, SceneCorridorExtractor4
        super().__init__(car)
        self.extractor = SceneCorridorExtractor4(self._derived_config(), scene, tracker, gate,
                                                 CarriagewayConfig(traffic_side=traffic_side))
        self.extractor.reset()


class DecisionLayerV5(DecisionLayer):
    """Phase 5 = the path_v2 FINAL layer:
       Phase 3c corridor (gate + 3b tracker), Phase 4 barrier observation for LABELS ONLY (constraint not enforced),
       Phase 5 detection temporal filter before step(), TTC relevance scene information after step().
       step() itself is the inherited one."""

    def __init__(self, car: CarConfig = None, traffic_side: str = "right", scene_gate: bool = True):
        """scene_gate=False: the Phase 3c gate is bypassed (camera runs; docs/JETSON_JAPAN_RESULT.md).
        True reproduces the 24 Nov road.mp4 results."""
        from carriageway import CarriagewayConfig, SceneCorridorExtractor4
        from scene_gate import GateConfig
        from ttc_support import BoxFilter
        super().__init__(car)
        self.extractor = SceneCorridorExtractor4(self._derived_config(), gate=GateConfig(enabled=scene_gate),
                                                 cw=CarriagewayConfig(traffic_side=traffic_side, enforce=False))
        self.extractor.reset()
        self.box_filter = BoxFilter()
        self._last_assessment = None
        self._install_capture()
        self.scene_ttc = []

    def _install_capture(self) -> None:
        orig = self.assessor.assess

        def capture(*a, **k):                         # instance wrap: read the assessment, change nothing
            r = orig(*a, **k)
            self._last_assessment = r
            return r
        self.assessor.assess = capture

    def reset(self) -> None:
        super().reset()
        if hasattr(self, "box_filter"):
            self.box_filter.reset()

    def step(self, da, ll, detections, t_capture, speed_mps):
        from ttc_support import ttc_scene_info
        out = super().step(da, ll, self.box_filter(detections or []), t_capture, speed_mps)
        self.scene_ttc = ttc_scene_info(self._last_assessment, speed_mps, self.camera)
        return out


class DecisionLayerV6(DecisionLayerV5):
    """Phase 7 (24 Nov, user request) = V5 with the scene gate off + obstacle-aware trajectory and speed
    (src/obstacle_aware.py): footprint corridor test, trajectory cut at the first obstacle on it, per-class
    pedestrian / vehicle slow-brake governor, lane-switch gate on boxes in the target lane.
    The protected step() runs unchanged in between; the governor only lowers speed or adds a brake."""

    def __init__(self, car: CarConfig = None, traffic_side: str = "right", oa=None, cl_geometry=None):
        """cl_geometry (pitch_deg, mount_height_m), optional (user, 25 Nov): the camera geometry used ONLY by the
        centre-line estimator (scan rows, expected lane width, vanishing-point prior) and by the path the car steers
        on (HomographyPathProvider -> overtake shift -> Pure Pursuit). Everything else -- obstacle ranging, TTC,
        assessor, governor, lane-switch gate, closing speed -- uses the CarConfig camera. For the obstacle corridor
        test the assessor gets the SAME centre line projected with the CarConfig camera, so obstacles and corridor
        are in one metric frame. None = one geometry for everything (as before)."""
        from carriageway import CarriagewayConfig
        from obstacle_assessor import ObstacleAssessor
        from obstacle_aware import ExtentAssessor, ObstacleAwareConfig, ObstacleAwareExtractor
        from scene_gate import GateConfig
        from sim.camera import VirtualCamera, imx219
        from sim.path_provider import HomographyPathProvider
        super().__init__(car, traffic_side=traffic_side, scene_gate=False)
        self.oa = oa or ObstacleAwareConfig()
        cfg = self.assessor.config
        self.oa.veh_band_lanes = (cfg.vehicle_half_width_m + cfg.corridor_margin_m) / self.car.lane_width_m
        self.assessor = ExtentAssessor(self.camera, cfg)                            # same (protected) thresholds
        c = self.car
        self.cl_geometry = cl_geometry
        self.provider_obs = None
        if cl_geometry is not None:
            pitch, mount = cl_geometry
            self.cl_camera = VirtualCamera(imx219(c.camera_mode, mount_height=mount, pitch_deg=pitch,
                                                  x_offset=c.camera_x_offset_m))
            cam, self.camera = self.camera, self.cl_camera                       # _derived_config reads self.camera
            try:
                cl_cfg = self._derived_config()
            finally:
                self.camera = cam
            self.provider_obs = self.provider                                       # CarConfig camera: obstacles
            self.provider = HomographyPathProvider(self.cl_camera, max_range_m=c.max_range_m,
                                                   lane_width_m=c.lane_width_m)    # steering path: centre-line camera
            self._install_obstacle_path()
        else:
            cl_cfg = self._derived_config()
        self._install_capture()
        self.extractor = ObstacleAwareExtractor(cl_cfg, gate=GateConfig(enabled=False),
                                                cw=CarriagewayConfig(traffic_side=traffic_side, enforce=False),
                                                oa=self.oa)
        self.extractor.reset()
        self.governor = None
        self._last_cl = self._last_da = None
        if cl_geometry is not None:
            orig = self.extractor.extract
            layer = self

            def extract(*a, **k):                       # stash this frame's centre line for the obstacle path
                r = orig(*a, **k)
                layer._last_cl = r
                return r
            self.extractor.extract = extract

    def _install_obstacle_path(self) -> None:
        """Instance wrap of assessor.assess: replace the steering path (centre-line camera) by the same centre line
        projected with the CarConfig camera, so the corridor test and the obstacle ranges share one geometry."""
        orig = self.assessor.assess
        layer = self

        def assess(detections, path=None, ttc_result=None):
            if layer._last_cl is not None:
                path = layer.provider_obs.from_centerline(layer._last_cl, da_mask=layer._last_da)
            return orig(detections, path, ttc_result)

        self.assessor.assess = assess

    def reset(self) -> None:
        super().reset()
        self._last_cl = None

    def _adjacent_lane_blocked(self, da, gap_m: float):
        from obstacle_aware import target_lane_has_box
        blocked = super()._adjacent_lane_blocked(da, gap_m)
        if self.oa.lane_gate and target_lane_has_box(self, gap_m):
            return True
        return blocked

    def step(self, da, ll, detections, t_capture, speed_mps):
        from obstacle_aware import govern
        self._last_da = da
        out = super().step(da, ll, detections, t_capture, speed_mps)
        govern(self, out)
        return out


class DecisionLayerV3b(DecisionLayer):
    """Phase 3b: SceneCorridorExtractor3b (3a measurement + temporal corridor tracker)."""

    def __init__(self, car: CarConfig = None, scene: SceneCorridorConfig = None, tracker=None):
        from scene_corridor_3b import SceneCorridorExtractor3b
        super().__init__(car)
        self.extractor = SceneCorridorExtractor3b(self._derived_config(), scene, tracker)
        self.extractor.reset()
