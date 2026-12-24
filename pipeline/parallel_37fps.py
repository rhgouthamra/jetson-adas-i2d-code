"""
Parallel ADAS Perception Pipeline — Architecture A + GPU ROI
=============================================================
Architecture:  TwinLiteNet+ Medium (INT8) --(stream0)--> mask
               YOLOv8n (INT8) --(stream1)--> detections
               (stream0 and stream1 run concurrently across adjacent frames)

ROI Strategy: Same-frame: YOLO *always* uses the mask from the CURRENT frame.
              Frame N's detection uses ROI(Frame N). No temporal approximation.

GPU ROI:      Morphological closing runs on GPU via cv2.cuda (with CPU fallback).
              Bounding-box extraction uses row/col projection instead of
              findContours — faster for axis-aligned bounding rects.
              YOLO ROI cropping, resize, letterbox, and color conversion are
              GPU-accelerated via cv2.cuda_GpuMat (with CPU fallback).

Concurrency:  While YOLO processes Frame N on stream1, TwinLiteNet+ begins
              processing Frame N+1 on stream0. Both networks process every
              frame — concurrency is achieved by preventing TwinLiteNet+ from
              sitting idle during YOLO execution.

Memory:        Pinned (page-locked) host buffers via cudaHostAlloc
Input:         Video file (road.mp4) or camera stream

Pipeline Stages (overlapped across frames):
  Stage 0 [Frame Read]:    Read current frame + look-ahead next frame
  Stage 1 [Segmentation]:  TwinLiteNet+ on stream0 (current frame — or reuse
                           result pre-computed during previous YOLO)
  Stage 2 [ROI]:           Compute ROI from CURRENT frame's mask (GPU morph +
                           row/col projection)
  Stage 3 [Detection]:     YOLOv8n on stream1 (GPU-cropped with current ROI)
  Stage 3b [Overlap]:      TwinLiteNet+ on stream0 (NEXT frame) runs concurrently
  Stage 4 [Sync]:          Wait for YOLO to finish; TwinLiteNet+ may continue
  Stage 5 [Visualize]:     2x2 grid output with latency dashboard

Fallback Mechanisms:
  1. Segmentation fallback (from GPUROIComputer):
     - No road detected → full frame ROI
     - No contour found → full frame ROI
     - ROI too small → full frame ROI
  2. GPU fallback: if cv2.cuda is unavailable, all operations fall back to CPU.
  3. Latency-based: if TwinLiteNet+ is slow, YOLO waits — latency increases
     but perception is NEVER incorrect. Safe degradation by design.

Hardware Target: NVIDIA Jetson Orin Nano 8GB + JetPack 5.x
Camera:         Sony IMX219 (3280x2464) via MIPI CSI-2

Part of: Heterogeneous Edge-ADAS Pipeline
Authors: Chenchupalli Ravi Shankar, Pedapenki Rohith Pranay, R Hemathri Goutham Raj
Mentor:  Dr. Ramanathan R
"""

import numpy as np
import cv2
import os
import sys
import time
import json
import argparse
import csv
import threading

import pycuda.driver as cuda
import pycuda.autoinit

from trt_engine import TRTEngine


# =============================================================================
#  GPU TRACKER (for monitoring GPU load)
# =============================================================================
class GPUTracker:
    def __init__(self):
        self.running = False
        self.loads = []
        self.thread = None

    def _track(self):
        load_file = "/sys/devices/gpu.0/load"
        while self.running:
            if os.path.exists(load_file):
                try:
                    with open(load_file, 'r') as f:
                        val = float(f.read().strip())
                        self.loads.append(val / 10.0)
                except Exception:
                    pass
            time.sleep(0.05)  # 50ms sampling for better granularity

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._track, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1.0)
        if len(self.loads) > 0:
            return sum(self.loads) / len(self.loads)
        return 0.0


# =============================================================================
#  CONFIGURATION
# =============================================================================
class PipelineConfig:
    """All pipeline parameters in one place."""

    # --- Model Engine Paths ---
    TWIN_ENGINE = "./twinlite_384x640_int8.engine"
    YOLO_ENGINE = "./yolov8n_int8_old.engine"

    # --- Video Input ---
    VIDEO_PATH = "./road.mp4"
    OUTPUT_DIR = "./output_parallel/"

    # --- TwinLiteNet+ Medium Native Resolution ---
    TWIN_H = 384
    TWIN_W = 640
    TWIN_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    TWIN_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    TWIN_INVERT_MASK = False
    TWIN_USE_BGR = False

    # --- YOLOv8n ---
    YOLO_SIZE = 640
    YOLO_CONF_THRESH = 0.25
    YOLO_IOU_THRESH  = 0.45

    # --- ROI Parameters ---
    MORPH_KERNEL_SIZE = 9
    ROI_TOP_IGNORE = 0.20
    ROI_MARGIN_PIXELS = 20                 # Fixed pixel margin (was hardcoded)
    ROI_POSITION_THRESH = 20
    ROI_SIZE_THRESH = 20
    ROI_EMA_ALPHA = 0.2
    ROI_MIN_AREA_RATIO = 0.05

    # --- Debug / Logging ---
    DEBUG = False                # Set True for verbose debug prints

    # --- Output ---
    SHOW_WINDOW = True
    SAVE_VIDEO = True
    GRID_WIDTH = 1280
    GRID_HEIGHT = 720

    # --- Class Names ---
    BDD_NAMES = ["pedestrian", "rider", "two_wheeler", "vehicle"]
    COCO_NAMES = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
        "truck", "boat", "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
        "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
        "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
        "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
        "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv",
        "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush",
    ]


# =============================================================================
#  GPU ROI COMPUTER — GPU-accelerated morphology + row/col projection
# =============================================================================
class GPUROIComputer:
    """
    GPU-accelerated ROI computation from TwinLiteNet+'s drivable area mask.

    The ROI is used to crop the ORIGINAL high-resolution frame before
    feeding to YOLOv8n. The mask is only a GUIDE for where to crop.

    GPU Acceleration:
      - Morphological closing runs on GPU via cv2.cuda.createMorphologyFilter
        (falls back to CPU cv2.morphologyEx if cv2.cuda is unavailable).
      - Bounding-box extraction uses row/col projection (np.any + np.where)
        instead of cv2.findContours — faster for axis-aligned bounding rects
        and avoids contour memory allocation overhead.

    Architecture A: Each frame's ROI is computed from that frame's own
    segmentation mask. EMA smoothing is applied to reduce frame-to-frame
    jitter in the ROI coordinates — this is signal smoothing, not
    temporal decoupling.

    State:
      - self.previous_smoothed_roi → smoothed ROI from previous frame
        (used only by EMA to reduce jitter)

    Returns (x, y, w, h) format for the cropping region.
    Also returns the cleaned binary mask for visualization.

    Fallbacks (segmentation quality, not architecture-specific):
      - No road detected → full frame ROI
      - No pixels after top cutoff → full frame ROI
      - ROI too small → full frame ROI
    """

    def __init__(self, config):
        self.cfg = config
        self.previous_smoothed_roi = None

        self.mask_w = config.TWIN_W
        self.mask_h = config.TWIN_H

        # Pre-allocated buffer for largest-component extraction
        self._largest_buf = np.zeros((self.mask_h, self.mask_w), dtype=np.uint8)

        # Cached scale factors (set on first frame)
        self._scale_x = None
        self._scale_y = None

        # CPU morphology kernel (used as fallback and for GPU filter creation)
        k = config.MORPH_KERNEL_SIZE
        self.morph_kernel_cpu = np.ones((k, k), np.uint8)

        # Attempt GPU morphology setup
        self._use_gpu_morph = False
        try:
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self._gpu_mask = cv2.cuda_GpuMat()
                self._morph_filter = cv2.cuda.createMorphologyFilter(
                    cv2.MORPH_CLOSE, cv2.CV_8UC1, self.morph_kernel_cpu)
                self._use_gpu_morph = True
                print("[GPUROI] GPU morphology enabled")
        except (AttributeError, cv2.error):
            print("[GPUROI] GPU morphology unavailable — using CPU fallback")

    def compute(self, drivable_mask, orig_h, orig_w):
        """
        Compute EMA-smoothed ROI from a binary drivable-area mask.

        GPU-accelerated steps:
          1. Morphological closing (GPU or CPU fallback)
          2. Largest connected component (CPU — no GPU equivalent in OpenCV)
          3. Row/col projection for bounding rect (replaces findContours)

        Returns:
            smoothed_roi: (x, y, w, h) after EMA — for YOLO cropping
            cleaned_mask: binary mask for visualization
        """
        # Cache scale factors on first call
        if self._scale_x is None:
            self._scale_x = orig_w / self.mask_w
            self._scale_y = orig_h / self.mask_h

        mask = drivable_mask.astype(np.uint8)

        # ---- Step 1: Morphological Closing (GPU or CPU) ----
        if self._use_gpu_morph:
            self._gpu_mask.upload(mask)
            self._morph_filter.apply(self._gpu_mask, self._gpu_mask)
            mask = self._gpu_mask.download()
        else:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.morph_kernel_cpu)

        # ---- Step 2: Largest Connected Component (CPU) ----
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=8
        )

        largest = self._largest_buf
        largest[:] = 0
        if num_labels > 1:
            largest_id = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            np.equal(labels, largest_id, out=largest)
        else:
            # No road detected → Full frame ROI
            full_roi = (0, 0, orig_w, orig_h)
            self.previous_smoothed_roi = full_roi
            return full_roi, largest

        # ---- Step 3: Top cutoff (ignore upper 20%) ----
        cut = int(self.mask_h * self.cfg.ROI_TOP_IGNORE)
        largest[:cut, :] = 0

        # ---- Step 4: Row/Col Projection for bounding rect ----
        # Replaces findContours + boundingRect — faster for AABB extraction
        rows = np.any(largest, axis=1)
        cols = np.any(largest, axis=0)

        if not np.any(rows):
            full_roi = (0, 0, orig_w, orig_h)
            self.previous_smoothed_roi = full_roi
            return full_roi, largest

        ri = np.where(rows)[0]
        ci = np.where(cols)[0]
        y = int(ri[0])
        h = int(ri[-1] - ri[0] + 1)
        x = int(ci[0])
        w = int(ci[-1] - ci[0] + 1)

        # ---- Step 5: Reject extremely small road masks ----
        if (w * h) / (self.mask_w * self.mask_h) < self.cfg.ROI_MIN_AREA_RATIO:
            full_roi = (0, 0, orig_w, orig_h)
            self.previous_smoothed_roi = full_roi
            return full_roi, largest

        # ---- Step 6: Scale mask coords → original frame coords ----
        x = int(x * self._scale_x)
        y = int(y * self._scale_y)
        w = int(w * self._scale_x)
        h = int(h * self._scale_y)

        # ---- Step 7: Tight Crop with Margin (configurable) ----
        margin = self.cfg.ROI_MARGIN_PIXELS
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(w + margin * 2, orig_w - x)
        h = min(h + margin * 2, orig_h - y)

        raw_roi = (int(x), int(y), int(w), int(h))

        # ---- Step 8: Apply EMA smoothing (jitter reduction only) ----
        smoothed_roi = self._smooth_roi(raw_roi)

        # ---- Store for next frame's EMA computation ----
        self.previous_smoothed_roi = smoothed_roi

        return smoothed_roi, largest

    def _smooth_roi(self, current_roi):
        """Apply dead-zone + EMA smoothing to reduce frame-to-frame jitter."""
        if self.previous_smoothed_roi is None:
            return current_roi

        px, py, pw, ph = self.previous_smoothed_roi
        cx, cy, cw, ch = current_roi

        dx = abs(cx - px)
        dy = abs(cy - py)
        dw = abs(cw - pw)
        dh = abs(ch - ph)

        # Dead-zone: if barely changed, reuse previous exactly
        if (dx < self.cfg.ROI_POSITION_THRESH and
            dy < self.cfg.ROI_POSITION_THRESH and
            dw < self.cfg.ROI_SIZE_THRESH and
            dh < self.cfg.ROI_SIZE_THRESH):
            return self.previous_smoothed_roi

        # Significant movement: EMA update
        a = self.cfg.ROI_EMA_ALPHA
        sx = int((1 - a) * px + a * cx)
        sy = int((1 - a) * py + a * cy)
        sw = int((1 - a) * pw + a * cw)
        sh = int((1 - a) * ph + a * ch)

        return (sx, sy, sw, sh)

    def reset(self):
        """Reset all state. Call when switching scenes/videos."""
        self.previous_smoothed_roi = None
        self._scale_x = None
        self._scale_y = None


# =============================================================================
#  YOLO POST-PROCESSING (Identical to sequential pipeline)
# =============================================================================
def _xywh_to_xyxy(boxes):
    """Convert [cx, cy, w, h] --> [x1, y1, x2, y2]."""
    out = np.empty_like(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2
    return out


def _nms(boxes, scores, iou_thresh):
    """Standard greedy Non-Maximum Suppression."""
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    order = scores.argsort()[::-1]
    keep = []

    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        remaining = np.where(iou <= iou_thresh)[0]
        order = order[remaining + 1]

    return keep


def postprocess_yolo(raw_output, conf_thresh, iou_thresh,
                     roi_coords, yolo_size, class_names, r, pad):
    """
    Post-process YOLOv8 output tensor with PER-CLASS NMS.
    """
    preds = raw_output[0].T

    boxes_xywh = preds[:, :4]
    class_probs = preds[:, 4:]

    max_scores = class_probs.max(axis=1)
    class_ids = class_probs.argmax(axis=1)

    mask = max_scores > conf_thresh
    if not np.any(mask):
        return []

    boxes_xywh = boxes_xywh[mask]
    max_scores = max_scores[mask]
    class_ids = class_ids[mask]

    boxes_xyxy = _xywh_to_xyxy(boxes_xywh)

    # Per-Class NMS (Ultralytics trick)
    CLASS_OFFSET = 4096.0
    offset = class_ids.astype(np.float64) * CLASS_OFFSET
    boxes_offset = boxes_xyxy.copy()
    boxes_offset[:, 0] += offset
    boxes_offset[:, 1] += offset
    boxes_offset[:, 2] += offset
    boxes_offset[:, 3] += offset

    keep = _nms(boxes_offset, max_scores, iou_thresh)

    boxes_xyxy = boxes_xyxy[keep]
    max_scores = max_scores[keep]
    class_ids = class_ids[keep]

    # Map from YOLO input space → original frame coordinates
    rx, ry, rw, rh = roi_coords
    dw, dh = pad

    detections = []
    for box, score, cid in zip(boxes_xyxy, max_scores, class_ids):
        bx1 = (box[0] - dw) / r
        by1 = (box[1] - dh) / r
        bx2 = (box[2] - dw) / r
        by2 = (box[3] - dh) / r

        ox1 = rx + bx1
        oy1 = ry + by1
        ox2 = rx + bx2
        oy2 = ry + by2

        cid = int(cid)
        name = class_names[cid] if cid < len(class_names) else f"class_{cid}"

        detections.append({
            "x1": int(ox1), "y1": int(oy1),
            "x2": int(ox2), "y2": int(oy2),
            "confidence": round(float(score), 4),
            "class_id": cid,
            "class_name": name,
        })

    return detections


# =============================================================================
#  PARALLEL PIPELINE
# =============================================================================
class ParallelPipeline:
    """
    Parallel ADAS Perception Pipeline — Architecture A + GPU ROI.

    Key features:
      - Two streams: stream0 for TwinLiteNet+, stream1 for YOLOv8n.
      - YOLO ALWAYS uses the ROI from the CURRENT frame's segmentation.
      - Concurrency: while YOLO processes Frame N, TwinLiteNet+ pre-computes
        the segmentation for Frame N+1 on stream0.
      - GPU-accelerated ROI computation (morphology + row/col projection).
      - GPU-accelerated YOLO preprocessing (crop, resize, letterbox, cvtColor).
      - No temporal decoupling, no scene-change recovery needed.
      - Degradation under load appears as increased latency, never as
        incorrect perception.
    """

    def __init__(self, config):
        self.cfg = config

        # ---- Create two independent CUDA streams ----
        self.stream_twin = cuda.Stream()
        self.stream_yolo = cuda.Stream()

        # ---- Load TensorRT engines (each bound to its own stream) ----
        print("\n[Pipeline] Loading TwinLiteNet+ Medium engine (stream0)...")
        self.twin_engine = TRTEngine(config.TWIN_ENGINE, self.stream_twin)

        print("[Pipeline] Loading YOLOv8n engine (stream1)...")
        self.yolo_engine = TRTEngine(config.YOLO_ENGINE, self.stream_yolo)

        # ---- GPU ROI computer ----
        self.roi = GPUROIComputer(config)

        # ---- State for cross-frame overlap ----
        self._twin_async_pending = False   # True if TwinLiteNet+ was launched
                                           # async for current frame during
                                           # the previous frame's YOLO exec

        # ---- GPU cropping support (cv2.cuda) ----
        self._use_gpu_crop = False
        try:
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self._gpu_frame = cv2.cuda_GpuMat()
                self._gpu_crop = cv2.cuda_GpuMat()
                self._gpu_resized = cv2.cuda_GpuMat()
                self._use_gpu_crop = True
                print("[Pipeline] GPU cropping enabled")
        except (AttributeError, cv2.error):
            print("[Pipeline] GPU cropping unavailable — using CPU fallback")

        # ---- Latency log ----
        self.latency_log = []

        # ---- Determine class names ----
        yolo_out_shape = list(self.yolo_engine.outputs.values())[0]["shape"]
        num_classes = yolo_out_shape[1] - 4
        if num_classes == 4:
            self.class_names = config.BDD_NAMES
        elif num_classes == 80:
            self.class_names = config.COCO_NAMES
        else:
            self.class_names = [f"class_{i}" for i in range(num_classes)]

        # ---- Print summary ----
        gpu_morph_str = "GPU" if self.roi._use_gpu_morph else "CPU"
        gpu_crop_str = "GPU" if self._use_gpu_crop else "CPU"
        print("\n" + "=" * 60)
        print("  PARALLEL ADAS PIPELINE — ARCHITECTURE A + GPU ROI")
        print("=" * 60)
        print(f"  TwinLiteNet+ stream:    {config.TWIN_H}x{config.TWIN_W}")
        print(f"  YOLOv8n stream:         {config.YOLO_SIZE}x{config.YOLO_SIZE}")
        print(f"  ROI:                    Same-frame (current frame's own ROI)")
        print(f"  ROI morphology:         {gpu_morph_str}")
        print(f"  YOLO crop/resize:       {gpu_crop_str}")
        print(f"  Overlap strategy:       YOLO(N) || TwinLiteNet+(N+1)")
        print(f"  Video:                  {config.VIDEO_PATH}")
        print("=" * 60 + "\n")

    # ----------------------------------------------------------------
    #  TwinLiteNet+ Preprocessing/Postprocessing
    # ----------------------------------------------------------------
    def _preprocess_twin(self, image):
        resized = cv2.resize(image, (self.cfg.TWIN_W, self.cfg.TWIN_H))
        if not self.cfg.TWIN_USE_BGR:
            img_tensor = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        else:
            img_tensor = resized
        blob = img_tensor.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)
        blob = np.expand_dims(blob, axis=0)
        return np.ascontiguousarray(blob)

    def _postprocess_twin(self, outputs):
        output_names = list(outputs.keys())
        da_out = None
        ll_out = None
        for name in output_names:
            lower = name.lower()
            if "da" in lower or "driv" in lower or "area" in lower:
                da_out = outputs[name]
            elif "ll" in lower or "lane" in lower:
                ll_out = outputs[name]
        if da_out is None:
            da_out = outputs[output_names[0]]
            if len(output_names) >= 2:
                ll_out = outputs[output_names[1]]
        da_mask = self._to_binary_mask(da_out, invert=self.cfg.TWIN_INVERT_MASK)
        ll_mask = self._to_binary_mask(ll_out) if ll_out is not None else None
        return da_mask, ll_mask

    @staticmethod
    def _to_binary_mask(tensor, invert=False):
        if tensor is None:
            return None
        if len(tensor.shape) == 4 and tensor.shape[1] == 2:
            mask = np.argmax(tensor[0], axis=0).astype(np.uint8)
        elif len(tensor.shape) == 4 and tensor.shape[1] == 1:
            mask = (tensor[0, 0] > 0.5).astype(np.uint8)
        elif len(tensor.shape) == 3:
            mask = (tensor[0] > 0.5).astype(np.uint8)
        else:
            mask = (tensor.ravel().reshape(tensor.shape[-2:]) > 0.5).astype(np.uint8)
        if invert:
            mask = 1 - mask
        return mask

    # ----------------------------------------------------------------
    #  YOLO Preprocessing/Postprocessing (GPU-accelerated with CPU fallback)
    # ----------------------------------------------------------------
    def _preprocess_yolo(self, image, roi):
        """
        Crop ROI, resize, letterbox, and prepare YOLO input blob.

        GPU path (cv2.cuda available):
          - Upload full frame to GPU once
          - Crop ROI region on GPU (cv2.cuda_GpuMat.__call__)
          - Resize on GPU (cv2.cuda.resize)
          - Download for letterbox padding (no GPU copyMakeBorder)
          - Color convert + normalize on CPU

        CPU fallback path:
          - All operations on CPU (identical to original)

        Returns:
            blob:          (1,3,H,W) float32 tensor for YOLO
            letterboxed:   BGR letterboxed image for visualization
            r:             scale ratio
            (dw, dh):      letterbox padding
        """
        x, y, w, h = roi

        # ---- Compute letterbox parameters (CPU — arithmetic only) ----
        crop_shape = (h, w)   # (rows, cols)
        yolo_sz = self.cfg.YOLO_SIZE
        new_shape = (yolo_sz, yolo_sz)
        r = min(new_shape[0] / crop_shape[0], new_shape[1] / crop_shape[1])
        new_unpad = int(round(w * r)), int(round(h * r))
        dw = (new_shape[1] - new_unpad[0]) / 2
        dh = (new_shape[0] - new_unpad[1]) / 2

        top = int(round(dh - 0.1))
        bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1))
        right = int(round(dw + 0.1))

        if self._use_gpu_crop:
            # ---- GPU Path ----
            # Upload full frame → GPU crop → GPU resize → download
            self._gpu_frame.upload(image)
            # cv2.cuda_GpuMat ROI: (col_start, row_start, width, height)
            self._gpu_crop = cv2.cuda_GpuMat(self._gpu_frame,
                                              (y, y + h), (x, x + w))

            if crop_shape[::-1] != tuple(new_unpad):
                cv2.cuda.resize(self._gpu_crop, new_unpad,
                                dst=self._gpu_resized,
                                interpolation=cv2.INTER_LINEAR)
                resized = self._gpu_resized.download()
            else:
                resized = self._gpu_crop.download()
        else:
            # ---- CPU Path ----
            cropped = image[y:y+h, x:x+w]
            if crop_shape[::-1] != tuple(new_unpad):
                resized = cv2.resize(cropped, new_unpad,
                                     interpolation=cv2.INTER_LINEAR)
            else:
                resized = cropped.copy()

        # ---- Letterbox padding (CPU — cv2.cuda has no copyMakeBorder) ----
        letterboxed = cv2.copyMakeBorder(resized, top, bottom, left, right,
                                         cv2.BORDER_CONSTANT,
                                         value=(114, 114, 114))

        # ---- Color conversion + normalization (CPU) ----
        rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)
        blob = np.expand_dims(blob, axis=0)

        return np.ascontiguousarray(blob), letterboxed, r, (dw, dh)

    def _postprocess_yolo(self, outputs, roi, r, pad):
        output_name = list(outputs.keys())[0]
        raw = outputs[output_name]
        return postprocess_yolo(
            raw,
            self.cfg.YOLO_CONF_THRESH,
            self.cfg.YOLO_IOU_THRESH,
            roi,
            self.cfg.YOLO_SIZE,
            self.class_names,
            r,
            pad
        )

    # ----------------------------------------------------------------
    #  PROCESS FRAME — Architecture A (Same-Frame ROI, Cross-Frame Overlap)
    # ----------------------------------------------------------------
    def process_frame(self, image, next_image=None, frame_idx=0):
        """
        Process one frame with parallel CUDA streams (Architecture A).

        Temporal Correctness Guarantee:
          Frame N's YOLO detection ALWAYS uses ROI derived from Frame N's
          own TwinLiteNet+ segmentation. No temporal approximation.

        Concurrency Strategy:
          While YOLO runs on Frame N (stream1), TwinLiteNet+ begins
          processing Frame N+1 (stream0) if next_image is provided.
          On the next call, the pre-computed TwinLiteNet+ result is
          retrieved instead of running it from scratch.

        Args:
            image:       Current frame (BGR, HxWx3).
            next_image:  Next frame for look-ahead overlap (or None if last).
            frame_idx:   Frame counter for logging.
        """
        orig_h, orig_w = image.shape[:2]
        latency = {}
        t0 = time.perf_counter()

        twin_input_name = self.twin_engine.get_input_name()
        yolo_input_name = self.yolo_engine.get_input_name()

        # ================================================================
        # Step 1: Obtain TwinLiteNet+ segmentation for CURRENT frame
        # ================================================================
        t_twin_start = time.perf_counter()

        if self._twin_async_pending:
            # TwinLiteNet+ for this frame was launched async during the
            # previous frame's YOLO execution — just sync and collect.
            self.twin_engine.sync()
            twin_raw = self.twin_engine.get_outputs()
            self._twin_async_pending = False
        else:
            # First frame, or no look-ahead was available — run synchronously.
            twin_blob = self._preprocess_twin(image)
            twin_raw = self.twin_engine.infer({twin_input_name: twin_blob})

        da_mask, ll_mask = self._postprocess_twin(twin_raw)

        t_twin_end = time.perf_counter()
        latency["twinlite_ms"] = (t_twin_end - t_twin_start) * 1000.0

        # ================================================================
        # Step 2: Compute ROI from CURRENT frame's segmentation mask
        # ================================================================
        t_roi_start = time.perf_counter()

        smoothed_roi, cleaned_mask = self.roi.compute(
            da_mask, orig_h, orig_w
        )
        roi = smoothed_roi

        t_roi_end = time.perf_counter()
        latency["roi_compute_ms"] = (t_roi_end - t_roi_start) * 1000.0

        # ================================================================
        # Step 3: Preprocess YOLO with the CURRENT frame's ROI
        # ================================================================
        t_pre_start = time.perf_counter()

        yolo_blob, yolo_crop, r, pad = self._preprocess_yolo(image, roi)

        t_pre_end = time.perf_counter()
        latency["yolo_preprocess_ms"] = (t_pre_end - t_pre_start) * 1000.0

        # ================================================================
        # Step 4: Launch YOLO async on stream1
        # ================================================================
        t_launch = time.perf_counter()

        self.yolo_engine.infer_async({yolo_input_name: yolo_blob})

        # ================================================================
        # Step 5: While YOLO runs, launch TwinLiteNet+ for NEXT frame
        #         on stream0 (this is where concurrency is achieved)
        # ================================================================
        if next_image is not None:
            twin_blob_next = self._preprocess_twin(next_image)
            self.twin_engine.infer_async({twin_input_name: twin_blob_next})
            self._twin_async_pending = True

        # ================================================================
        # Step 6: Sync YOLO (TwinLiteNet+ for next frame continues in bg)
        # ================================================================
        self.yolo_engine.sync()

        t_sync_end = time.perf_counter()
        latency["yolo_plus_overlap_ms"] = (t_sync_end - t_launch) * 1000.0

        # ================================================================
        # Step 7: Post-process YOLO detections (D→H copy + NMS)
        # ================================================================
        t_post_start = time.perf_counter()

        yolo_raw = self.yolo_engine.get_outputs()
        detections = self._postprocess_yolo(yolo_raw, roi, r, pad)

        t_post_end = time.perf_counter()
        latency["yolo_postprocess_ms"] = (t_post_end - t_post_start) * 1000.0

        t1 = time.perf_counter()
        latency["total_ms"] = (t1 - t0) * 1000.0
        latency["fps"] = 1000.0 / latency["total_ms"] if latency["total_ms"] > 0 else 0
        latency["overlap_active"] = next_image is not None

        return {
            "da_mask": da_mask,
            "ll_mask": ll_mask,
            "cleaned_mask": cleaned_mask,
            "roi": roi,
            "yolo_crop_bgr": yolo_crop,
            "yolo_letterbox_r": r,
            "yolo_letterbox_pad": pad,
            "detections": detections,
            "latency": latency,
        }

    # ----------------------------------------------------------------
    #  VISUALIZATION (2x2 Grid)
    # ----------------------------------------------------------------
    def visualize_grid(self, image, result, frame_idx=0):
        """Create the EDGE ADAS DASHBOARD layout (same as sequential)."""
        orig_h, orig_w = image.shape[:2]
        gw = self.cfg.GRID_WIDTH
        gh = self.cfg.GRID_HEIGHT

        left_w = int(gw * 0.65)
        right_w = gw - left_w
        right_ph = gh // 3

        grid = np.zeros((gh, gw, 3), dtype=np.uint8)

        # ---- LEFT PANEL: Camera View ----
        cam_vis = image.copy()
        da_mask = result["da_mask"]
        ll_mask = result.get("ll_mask")
        roi = result["roi"]
        rx, ry, rw, rh = roi

        # Overlay drivable area (green, 30% opacity)
        da_full = cv2.resize(da_mask, (orig_w, orig_h),
                             interpolation=cv2.INTER_NEAREST)
        road_pixels = da_full == 1
        if np.any(road_pixels):
            overlay = cam_vis.copy()
            overlay[road_pixels] = [0, 180, 0]
            cv2.addWeighted(overlay, 0.3, cam_vis, 0.7, 0, cam_vis)

        # Overlay lane lines (orange)
        if ll_mask is not None:
            ll_full = cv2.resize(ll_mask, (orig_w, orig_h),
                                 interpolation=cv2.INTER_NEAREST)
            lane_pixels = ll_full == 1
            if np.any(lane_pixels):
                cam_vis[lane_pixels] = [0, 140, 255]

        # Draw ROI rectangle (yellow)
        cv2.rectangle(cam_vis, (rx, ry), (rx + rw, ry + rh),
                      (0, 255, 255), 2)
        cv2.putText(cam_vis, "ROI", (rx + 5, ry - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        # Draw YOLO detections (green boxes)
        for det in result["detections"]:
            color = (0, 255, 0)
            cv2.rectangle(cam_vis,
                          (det["x1"], det["y1"]),
                          (det["x2"], det["y2"]),
                          color, 2)
            label = f'{det["class_name"]} {det["confidence"]:.2f}'
            (tw, th), _ = cv2.getTextSize(label,
                                          cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(cam_vis,
                          (det["x1"], det["y1"] - th - 8),
                          (det["x1"] + tw + 4, det["y1"]),
                          color, -1)
            cv2.putText(cam_vis, label,
                        (det["x1"] + 2, det["y1"] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        # ---- YOLO Crop Inset ----
        yolo_crop = result["yolo_crop_bgr"].copy()
        r = result["yolo_letterbox_r"]
        dw, dh = result["yolo_letterbox_pad"]

        for det in result["detections"]:
            cx1 = det["x1"] - rx
            cy1 = det["y1"] - ry
            cx2 = det["x2"] - rx
            cy2 = det["y2"] - ry
            dx1 = int(cx1 * r + dw)
            dy1 = int(cy1 * r + dh)
            dx2 = int(cx2 * r + dw)
            dy2 = int(cy2 * r + dh)
            cv2.rectangle(yolo_crop, (dx1, dy1), (dx2, dy2), (0, 255, 0), 2)

        inset_h = orig_h // 4
        inset_w = orig_w // 4
        inset = cv2.resize(yolo_crop, (inset_w, inset_h))

        iy = orig_h - inset_h - 10
        ix = 10
        cv2.rectangle(cam_vis, (ix - 2, iy - 2),
                      (ix + inset_w + 2, iy + inset_h + 2),
                      (255, 255, 255), 2)
        cam_vis[iy:iy + inset_h, ix:ix + inset_w] = inset
        cv2.putText(cam_vis, "ROI Crop (YOLO Input)",
                    (ix, iy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        # ---- Latency Dashboard ----
        lat = result["latency"]
        overlap_text = "Yes" if lat.get("overlap_active", False) else "No"

        lines = [
            f"Frame {frame_idx}",
            f"TwinLiteNet+:    {lat.get('twinlite_ms', 0):.2f} ms",
            f"ROI Compute:     {lat.get('roi_compute_ms', 0):.2f} ms",
            f"YOLO Preproc:    {lat.get('yolo_preprocess_ms', 0):.2f} ms",
            f"YOLO+Overlap:    {lat.get('yolo_plus_overlap_ms', 0):.2f} ms",
            f"YOLO Postproc:   {lat.get('yolo_postprocess_ms', 0):.2f} ms",
            f"Total:           {lat['total_ms']:.1f} ms",
            f"FPS:             {lat['fps']:.1f}",
            f"Detections:      {len(result['detections'])}",
            f"Overlap Active:  {overlap_text}",
        ]

        bg_h = 22 * len(lines) + 10
        bg_w = 280
        dash_x = orig_w - bg_w - 10
        cv2.rectangle(cam_vis, (dash_x, 5),
                      (dash_x + bg_w, bg_h), (0, 0, 0), -1)
        for i, line in enumerate(lines):
            cv2.putText(cam_vis, line,
                        (dash_x + 5, 24 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.putText(cam_vis, "Camera View (Arch A)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        grid[0:gh, 0:left_w] = cv2.resize(cam_vis, (left_w, gh))

        # ---- RIGHT PANEL TOP: Road Mask ----
        da_vis = np.zeros((da_mask.shape[0], da_mask.shape[1], 3),
                         dtype=np.uint8)
        da_vis[da_mask == 1] = [0, 255, 0]
        cv2.putText(da_vis, "Road Mask", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        grid[0:right_ph, left_w:gw] = cv2.resize(da_vis, (right_w, right_ph))

        # ---- RIGHT PANEL MIDDLE: Lane Mask ----
        if ll_mask is not None:
            ll_vis = np.zeros((ll_mask.shape[0], ll_mask.shape[1], 3),
                             dtype=np.uint8)
            ll_vis[ll_mask == 1] = [0, 140, 255]
        else:
            ll_vis = np.zeros((self.cfg.TWIN_H, self.cfg.TWIN_W, 3),
                             dtype=np.uint8)
        cv2.putText(ll_vis, "Lane Mask", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        grid[right_ph:right_ph * 2, left_w:gw] = cv2.resize(
            ll_vis, (right_w, right_ph))

        # ---- RIGHT PANEL BOTTOM: Processed Road Mask ----
        cleaned = result["cleaned_mask"]
        proc_vis = np.zeros((cleaned.shape[0], cleaned.shape[1], 3),
                           dtype=np.uint8)
        proc_vis[cleaned == 1] = [0, 255, 0]

        msx = self.cfg.TWIN_W / orig_w
        msy = self.cfg.TWIN_H / orig_h
        mrx1 = int(rx * msx)
        mry1 = int(ry * msy)
        mrx2 = int((rx + rw) * msx)
        mry2 = int((ry + rh) * msy)
        cv2.rectangle(proc_vis, (mrx1, mry1), (mrx2, mry2),
                      (0, 255, 255), 2)

        cv2.putText(proc_vis, "Processed Road Mask", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        grid[right_ph * 2:gh, left_w:gw] = cv2.resize(
            proc_vis, (right_w, gh - right_ph * 2))

        # ---- Panel borders ----
        cv2.line(grid, (left_w, 0), (left_w, gh), (100, 100, 100), 1)
        cv2.line(grid, (left_w, right_ph), (gw, right_ph), (100, 100, 100), 1)
        cv2.line(grid, (left_w, right_ph * 2), (gw, right_ph * 2), (100, 100, 100), 1)

        return grid


# =============================================================================
#  ENTRY POINT
# =============================================================================
def main():
    parser = argparse.ArgumentParser(
        description="Parallel ADAS Pipeline — Architecture A + GPU ROI",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--twin-engine", type=str,
                        default=PipelineConfig.TWIN_ENGINE,
                        help="Path to TwinLiteNet+ TensorRT engine")
    parser.add_argument("--yolo-engine", type=str,
                        default=PipelineConfig.YOLO_ENGINE,
                        help="Path to YOLOv8n TensorRT engine")
    parser.add_argument("--video", type=str,
                        default=PipelineConfig.VIDEO_PATH,
                        help="Path to input video file")
    parser.add_argument("--output", type=str,
                        default=PipelineConfig.OUTPUT_DIR,
                        help="Directory to save output")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Max frames to process (0=all)")
    parser.add_argument("--no-show", action="store_true",
                        help="Disable cv2.imshow display")
    parser.add_argument("--no-save", action="store_true",
                        help="Do not save output video")
    parser.add_argument("--class-names", type=str, default="auto",
                        choices=["auto", "bdd", "coco"],
                        help="Force class names (auto detects from model)")
    parser.add_argument("--debug", action="store_true",
                        help="Enable verbose debug prints")

    args = parser.parse_args()

    # ---- Update config ----
    cfg = PipelineConfig()
    cfg.TWIN_ENGINE = args.twin_engine
    cfg.YOLO_ENGINE = args.yolo_engine
    cfg.VIDEO_PATH = args.video
    cfg.OUTPUT_DIR = args.output
    cfg.SHOW_WINDOW = not args.no_show
    cfg.SAVE_VIDEO = not args.no_save
    cfg.DEBUG = args.debug

    # ---- Create output directory ----
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)

    # ---- Open video ----
    cap = cv2.VideoCapture(cfg.VIDEO_PATH)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {cfg.VIDEO_PATH}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[Main] Video: {cfg.VIDEO_PATH}")
    print(f"[Main] Resolution: {video_w}x{video_h}, "
          f"FPS: {video_fps:.1f}, Frames: {total_frames}")

    if args.max_frames > 0:
        total_frames = min(total_frames, args.max_frames)

    # ---- Initialize pipeline ----
    pipeline = ParallelPipeline(cfg)

    # ---- Force class names if requested ----
    if args.class_names == "bdd":
        pipeline.class_names = cfg.BDD_NAMES
    elif args.class_names == "coco":
        pipeline.class_names = cfg.COCO_NAMES

    # ---- Setup VideoWriter ----
    writer = None
    if cfg.SAVE_VIDEO:
        out_path = os.path.join(cfg.OUTPUT_DIR, "road_annotated.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, video_fps,
                                 (cfg.GRID_WIDTH, cfg.GRID_HEIGHT))
        print(f"[Main] Saving output to: {out_path}")

    # ---- Start GPU tracker ----
    gpu_tracker = GPUTracker()
    gpu_tracker.start()

    # ---- Process all frames with look-ahead ----
    # Architecture A requires reading the NEXT frame before finishing the
    # current one, so that TwinLiteNet+(N+1) can overlap with YOLO(N).
    all_latencies = []
    frame_idx = 0

    # Read the first frame
    ret, image = cap.read()
    if not ret:
        print("[ERROR] Could not read first frame.")
        sys.exit(1)

    while True:
        if args.max_frames > 0 and frame_idx >= args.max_frames:
            break

        # Look-ahead: read the next frame (may be None if end of video)
        ret_next, next_image = cap.read()
        if not ret_next:
            next_image = None
        # Respect max-frames: don't look ahead past the limit
        if args.max_frames > 0 and frame_idx + 1 >= args.max_frames:
            next_image = None

        # Process current frame; pass next_image for overlap
        result = pipeline.process_frame(
            image, next_image=next_image, frame_idx=frame_idx
        )

        # Log
        lat = result["latency"]
        all_latencies.append(lat)

        overlap_str = " [OVL]" if lat.get("overlap_active", False) else ""
        print(
            f"  [{frame_idx+1:4d}/{total_frames}]{overlap_str} "
            f"Total={lat['total_ms']:6.1f}ms  "
            f"FPS={lat['fps']:5.1f}  "
            f"Dets={len(result['detections'])}"
        )

        # Visualize
        grid = pipeline.visualize_grid(image, result, frame_idx=frame_idx)

        if writer is not None:
            writer.write(grid)

        if cfg.SHOW_WINDOW:
            cv2.imshow("EDGE ADAS DASHBOARD (ARCH A + GPU ROI)", grid)
            if cv2.waitKey(1) == 27:   # ESC to quit
                break

        frame_idx += 1

        # Advance: the next frame becomes the current frame
        if next_image is None:
            break
        image = next_image

    # ---- Cleanup ----
    avg_gpu = gpu_tracker.stop()
    cap.release()
    if writer is not None:
        writer.release()
    if cfg.SHOW_WINDOW:
        cv2.destroyAllWindows()

    # ---- Summary Statistics ----
    print("\n" + "=" * 70)
    print("  LATENCY SUMMARY — ARCHITECTURE A + GPU ROI")
    print("=" * 70)

    if len(all_latencies) > 1:
        stats = all_latencies[1:]
    else:
        stats = all_latencies

    header = (f"  {'Metric':<18s}  {'Mean':>8s}  {'Std':>8s}  "
              f"{'Min':>8s}  {'Max':>8s}")
    print(header)
    print("  " + "-" * 54)

    for key in ["total_ms", "fps"]:
        vals = [s[key] for s in stats]
        print(
            f"  {key:<18s}  "
            f"{np.mean(vals):8.2f}  "
            f"{np.std(vals):8.2f}  "
            f"{np.min(vals):8.2f}  "
            f"{np.max(vals):8.2f}"
        )

    # ---- Overlap stats ----
    overlap_count = sum(1 for s in stats if s.get("overlap_active", False))
    print("=" * 70)
    print(f"  Frames with overlap:   {overlap_count}/{len(stats)}")
    print(f"  Avg GPU occupancy:     {avg_gpu:.1f}%")
    print("=" * 70)

    # ---- Save CSV summary ----
    csv_path = os.path.join(cfg.OUTPUT_DIR, "metrics_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer_csv = csv.writer(f)
        writer_csv.writerow(["Metric", "Mean", "Std", "Min", "Max"])
        for key in ["total_ms", "fps"]:
            vals = [s[key] for s in stats]
            writer_csv.writerow([
                key,
                f"{np.mean(vals):.2f}",
                f"{np.std(vals):.2f}",
                f"{np.min(vals):.2f}",
                f"{np.max(vals):.2f}"
            ])
        writer_csv.writerow(["gpu_occupancy_%", f"{avg_gpu:.2f}", "-", "-", "-"])
        writer_csv.writerow(["overlap_frames", f"{overlap_count}", "-", "-", "-"])
    print(f"[Main] CSV metrics summary saved: {csv_path}")

    # ---- Save latency log ----
    log_path = os.path.join(cfg.OUTPUT_DIR, "latency_log.json")
    with open(log_path, "w") as f:
        json.dump(all_latencies, f, indent=2)
    print(f"\n[Main] Latency log saved: {log_path}")

    if cfg.SAVE_VIDEO:
        print(f"[Main] Output video saved: "
              f"{os.path.join(cfg.OUTPUT_DIR, 'road_annotated.mp4')}")

    print(f"[Main] Processed {frame_idx} frames. Pipeline complete.\n")


if __name__ == "__main__":
    main()
