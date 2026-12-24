"""
The actual TwinLiteNet+ and YOLOv8n, wrapped for the model-in-the-loop run.

These are the real networks, loaded from the real weights the pipeline ships:

    TwinLiteNet+   twww/weights/medium.pth        PyTorch, 2.0 MB
    YOLOv8n        yolov8n.onnx                   ONNX Runtime, 12.7 MB

They satisfy the ``Segmenter`` and ``Detector`` protocols in
``perception_provider``, so ``ModelPerception`` can drive them without knowing
which is which, and the control stack downstream cannot tell it is no longer
being fed synthetic masks.

Why ONNX for YOLO and PyTorch for TwinLiteNet+
----------------------------------------------
Not consistency for its own sake -- it is the smaller install. YOLOv8n already
exists as ``yolov8n.onnx``, so it needs ``onnxruntime`` (about 50 MB) and not
``ultralytics``, which would pull torchvision, pandas, matplotlib and seaborn
behind it. TwinLiteNet+ has no ONNX export, only ``medium.pth``, so it needs
torch regardless. The pair costs torch plus onnxruntime and nothing else.

The .engine files beside these weights are TensorRT and Jetson-only; they
cannot load on a laptop, which is why the PyTorch and ONNX paths are used here.
That also means **the latency measured by this module is not Jetson latency**.
It is the same graph and the same weights, on different hardware through a
different runtime. Treat it as a relative measure between the two networks and
as an upper bound on the achievable loop rate, never as the deployment figure.

Two import shims
----------------
``twww/model.py`` was written to sit inside a package laid out as
``model/model.py`` with ``model/config.py`` beside it, and it imports
``matplotlib.pyplot`` at the top without ever using it. Rather than edit a
vendored model definition -- which would make the weights harder to trust --
both are satisfied at import time, in ``_import_twinlite``.
"""

from __future__ import annotations

import os
import sys
import types
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TWINLITE_WEIGHTS = os.path.join(HERE, "twww", "weights", "medium.pth")
YOLO_ONNX_CANDIDATES = (
    os.path.join(HERE, "yolov8n.onnx"),
    os.path.join(os.path.dirname(HERE), "sequential_pipeline_extracted",
                 "sequential_pipeline", "yolov8n.onnx"),
)

# The 80 COCO names, in the order YOLOv8 emits them. Kept here rather than
# imported from ultralytics so that package is not a dependency.
COCO_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
)


def _load_postprocess():
    """
    Borrow ``postprocess_yolo`` from ``parallel_pipeline`` without importing it.

    That module is the on-vehicle pipeline and imports ``pycuda.driver`` at the
    top, so it cannot load on a laptop. Its YOLO decode and per-class NMS are
    exactly what produced the boxes in ``recorded_data``, though, and writing a
    second copy here would put two NMS implementations in the project and
    invite them to drift apart -- at which point the replay and this experiment
    would no longer be comparable.

    So the three functions are lifted out of the source by name, through the
    AST, and executed on their own. They depend on numpy and nothing else.
    Picking them out by name rather than by line number means they keep working
    if the file is rearranged, and raise immediately if one is renamed.
    """
    import ast

    source = os.path.join(HERE, "parallel_pipeline.py")
    with open(source, "r", encoding="utf-8", errors="replace") as fh:
        tree = ast.parse(fh.read(), filename=source)

    wanted = ("_xywh_to_xyxy", "_nms", "postprocess_yolo")
    found = {n.name: n for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name in wanted}
    missing = [w for w in wanted if w not in found]
    if missing:
        raise ImportError(
            f"{source} no longer defines {missing}. The YOLO post-processing "
            f"moved or was renamed; this experiment must use the same decode "
            f"as the recorded frames, so fix the reference rather than "
            f"writing another one.")

    module = ast.Module(body=[found[w] for w in wanted], type_ignores=[])
    namespace = {"np": np}
    exec(compile(ast.fix_missing_locations(module), source, "exec"), namespace)
    return namespace["postprocess_yolo"]


def _import_twinlite():
    """
    Import ``TwinLiteNetPlus`` from the vendored definition, unedited.

    ``twww/model.py`` does ``from model import config as cfg`` and
    ``import matplotlib.pyplot as plt``. The first expects a package layout
    this repository does not have; the second is dead -- ``plt`` appears
    nowhere in the file. Both are satisfied here rather than by editing a
    vendored file, because a model definition that has been hand-modified is a
    model whose weights need re-verifying.
    """
    if "matplotlib" not in sys.modules:
        mpl = types.ModuleType("matplotlib")
        pyplot = types.ModuleType("matplotlib.pyplot")
        mpl.pyplot = pyplot
        sys.modules["matplotlib"] = mpl
        sys.modules["matplotlib.pyplot"] = pyplot

    if "model" not in sys.modules:
        pkg = types.ModuleType("model")
        pkg.__path__ = [os.path.join(HERE, "twww")]
        sys.modules["model"] = pkg
    if "model.config" not in sys.modules:
        from twww import config as twww_config
        sys.modules["model.config"] = twww_config

    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    from twww.model import TwinLiteNetPlus
    return TwinLiteNetPlus


class _Args:
    """TwinLiteNetPlus reads its width from ``args.config``."""

    def __init__(self, config: str = "medium"):
        self.config = config


class TwinLiteSegmenter:
    """
    The real TwinLiteNet+ drivable-area and lane-line segmenter.

        seg = TwinLiteSegmenter()
        da, ll = seg.segment(bgr)       # uint8 (384, 640), values 0 or 1
    """

    def __init__(self, weights: Optional[str] = None, config: str = "medium",
                 device: str = "auto"):
        import torch

        self.torch = torch
        self.weights = weights or TWINLITE_WEIGHTS
        if not os.path.exists(self.weights):
            raise FileNotFoundError(f"TwinLiteNet+ weights not at {self.weights}")

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        TwinLiteNetPlus = _import_twinlite()
        self.model = TwinLiteNetPlus(_Args(config))
        state = torch.load(self.weights, map_location=self.device)
        # Weights saved from a DataParallel wrapper carry a "module." prefix.
        if any(k.startswith("module.") for k in state):
            state = {k.replace("module.", "", 1): v for k, v in state.items()}
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.name = f"TwinLiteNet+ {config} ({self.device.type})"

    def segment(self, bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Drivable-area and lane-line masks for one BGR frame.

        The scene is rendered at 640x384, which is the network's input size, so
        there is no resize between the camera and the network -- one fewer
        difference between this and the recorded-frame replay.

        The two heads emit **raw logits**, not probabilities: the segmentation
        head has no softmax, which the frozen spec asked to be confirmed and
        which the shipped ``twww/detector.py`` and ``sequential_v4_optimized``
        both rely on. Taking argmax over the channel axis is therefore correct
        and needs no temperature or threshold.
        """
        torch = self.torch
        h, w = bgr.shape[:2]
        img = bgr if (w, h) == (640, 384) else cv2.resize(bgr, (640, 384))

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        tensor = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0)
        tensor = tensor.to(self.device)

        with torch.no_grad():
            road_out, lane_out = self.model(tensor)

        da = torch.argmax(road_out, dim=1).squeeze(0).to("cpu").numpy()
        ll = torch.argmax(lane_out, dim=1).squeeze(0).to("cpu").numpy()

        da = np.ascontiguousarray(da.astype(np.uint8))
        ll = np.ascontiguousarray(ll.astype(np.uint8))
        if da.shape != (h, w):
            da = cv2.resize(da, (w, h), interpolation=cv2.INTER_NEAREST)
            ll = cv2.resize(ll, (w, h), interpolation=cv2.INTER_NEAREST)
        return da, ll


class YoloOnnxDetector:
    """
    The real YOLOv8n, through ONNX Runtime.

        det = YoloOnnxDetector()
        detections = det.detect(bgr)    # recorded-schema dicts

    Post-processing is imported from ``parallel_pipeline`` rather than written
    again, so the boxes this produces come out of exactly the same decode and
    per-class NMS as the ones in ``recorded_data``. Reimplementing it would put
    a second NMS in the project and invite the two to drift.
    """

    def __init__(self, onnx_path: Optional[str] = None, device: str = "auto",
                 conf: float = 0.25, iou: float = 0.45, size: int = 640):
        import onnxruntime as ort

        self.path = onnx_path or self._find_onnx()
        providers = list(ort.get_available_providers())
        if device == "cpu":
            providers = ["CPUExecutionProvider"]
        elif device == "cuda":
            providers = [p for p in providers if p != "CPUExecutionProvider"] \
                        + ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(self.path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.conf = float(conf)
        self.iou = float(iou)
        self.size = int(size)
        used = self.session.get_providers()[0].replace("ExecutionProvider", "")
        self.name = f"YOLOv8n onnx ({used})"

        self._postprocess = _load_postprocess()

    @staticmethod
    def _find_onnx() -> str:
        for path in YOLO_ONNX_CANDIDATES:
            if os.path.exists(path):
                return path
        raise FileNotFoundError(
            "yolov8n.onnx not found. Looked in:\n  "
            + "\n  ".join(YOLO_ONNX_CANDIDATES))

    def _letterbox(self, bgr: np.ndarray):
        """Resize keeping aspect, pad to square. Returns (image, ratio, pad)."""
        h, w = bgr.shape[:2]
        r = min(self.size / h, self.size / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
        top, left = (self.size - nh) // 2, (self.size - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, r, (left, top)

    def detect(self, bgr: np.ndarray) -> List[Dict]:
        canvas, r, pad = self._letterbox(bgr)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])

        raw = self.session.run(None, {self.input_name: blob})[0]

        # roi_coords is (x, y, w, h) of the crop the frame came from. Here it
        # is the whole frame at the origin: the ROI crop belongs to the
        # on-vehicle pipeline, not to this experiment, so there is no offset to
        # add back.
        h, w = bgr.shape[:2]
        boxes = self._postprocess(raw, self.conf, self.iou, (0, 0, w, h),
                                  self.size, COCO_NAMES, r, pad)
        return [self._to_schema(b) for b in boxes]

    @staticmethod
    def _to_schema(box) -> Dict:
        """
        Normalise whatever postprocess_yolo returns into the recorded schema.

        The control stack reads ``x1,y1,x2,y2,confidence,class_id,class_name``
        from the recorded frames, and ``PerceptionFrame.validate`` enforces it.
        """
        if isinstance(box, dict):
            out = dict(box)
        else:
            x1, y1, x2, y2, conf, cid = box[:6]
            out = {"x1": float(x1), "y1": float(y1),
                   "x2": float(x2), "y2": float(y2),
                   "confidence": float(conf), "class_id": int(cid)}
        out.setdefault("class_name",
                       COCO_NAMES[int(out["class_id"])]
                       if 0 <= int(out["class_id"]) < len(COCO_NAMES)
                       else "unknown")
        return {k: out[k] for k in ("x1", "y1", "x2", "y2", "confidence",
                                    "class_id", "class_name")}


def load_segmenter(device: str = "auto", **kw) -> TwinLiteSegmenter:
    return TwinLiteSegmenter(device=device, **kw)


def load_detector(device: str = "auto", conf: float = 0.25,
                  **kw) -> YoloOnnxDetector:
    return YoloOnnxDetector(device=device, conf=conf, **kw)


def check_environment() -> Dict[str, str]:
    """
    What is installed, what is missing, and where the weights are.

        python -c "from sim.models_real import check_environment as c; \\
                   [print(f'{k:16} {v}') for k,v in c().items()]"

    Written to be runnable before anything is installed, so the answer to
    "what does this actually need?" does not itself need the dependencies.
    """
    out: Dict[str, str] = {}
    try:
        import torch
        out["torch"] = (f"{torch.__version__}, cuda="
                        f"{torch.cuda.is_available()}")
    except ImportError:
        out["torch"] = "MISSING (needed for TwinLiteNet+)"
    try:
        import onnxruntime as ort
        out["onnxruntime"] = f"{ort.__version__}, {ort.get_available_providers()}"
    except ImportError:
        out["onnxruntime"] = "MISSING (needed for YOLOv8n)"

    out["twinlite weights"] = (TWINLITE_WEIGHTS if os.path.exists(TWINLITE_WEIGHTS)
                               else f"NOT FOUND at {TWINLITE_WEIGHTS}")
    found = [p for p in YOLO_ONNX_CANDIDATES if os.path.exists(p)]
    out["yolo onnx"] = found[0] if found else "NOT FOUND"
    return out
