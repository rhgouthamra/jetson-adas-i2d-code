#!/usr/bin/env python3
"""
DVSR -- Detector-Validated Segmentation Reuse  (EXPERIMENTAL PROTOTYPE)
=======================================================================

One harness, four execution arrangements, identical instrumentation:

  --mode seq       TwinLiteNet+(N) -> ROI -> YOLOv8n(N), all synchronous.
  --mode par_orig  parallel_37fps.ParallelPipeline.process_frame, UNMODIFIED
                   (imported from the frozen baseline file, not copied).
  --mode par       the same Architecture A re-expressed with the harness
                   helpers, so that --opt-host can be applied to it.
  --mode dvsr      the proposed method (below).

  --opt-host       engineering layer, applies to seq / par / dvsr:
                   bit-identical host pre/post-processing (no np.argmax over
                   the 2-channel axis, no redundant float copies, YOLO decode on
                   contiguous rows) and zero-copy reads of the pinned buffers.
                   NOT a research contribution; it is ablated separately.

DVSR (the method)
-----------------
YOLOv8n (safety-critical, cheap: ~25 % of GPU time) runs on EVERY frame.
TwinLiteNet+ (layout, expensive: ~75 % of GPU time) is re-run only when its
last output can no longer be trusted by its two consumers:

  * the detector's ROI   -> refresh when the detector itself reports that the
                            ROI derived from the reused mask is cutting an
                            object: a box touches a side of the ROI that is not
                            an image border ("border" trigger);
  * the planner's lanes  -> refresh when the mask is K_MAX-1 frames old
                            ("age" trigger, bounded staleness);
  * an unreliable mask   -> refresh when the last ROI fell back to the full
                            frame ("fallback" trigger).

Between refreshes YOLO uses the ROI of the last mask, widened by a margin that
grows with the mask's age (staleness-aware ROI). A refreshed frame always gets
its OWN same-frame mask (as in Architecture A):
  * age / fallback refreshes of N+1 are decided before YOLO(N) finishes and are
    launched while YOLO(N) is on the GPU (cross-frame overlap kept);
  * a border refresh of N+1 is decided from YOLO(N)'s own detections, right
    after they are decoded, and only when YOLO(N) used a REUSED ROI (age >= 1).

  --k-max 1  ==  every frame refreshed  ==  Architecture A (sanity check).

Timing definitions (all CPU wall-clock, time.perf_counter)
----------------------------------------------------------
  proc_ms     start of this frame's processing -> its detections are ready.
  period_ms   output(N) - output(N-1): the INTER-OUTPUT INTERVAL; FPS = 1000/mean.
  latency_ms  frame available -> its detections ready (capture-to-output).
              Free-run mode: "available" = taken from the reader queue.
              Paced mode (--camera-fps): "available" = emulated camera arrival.
  gpu_*_ms    CUDA-event span of each network on its stream (H2D..D2H). If the
              other network's kernels occupy the SMs, the span includes waiting.
Frames are decoded by a reader thread in ALL harness modes (emulates a camera
driver), so decode is not on the critical path of any mode.

Part of: Heterogeneous Edge-ADAS Pipeline (final-year project).
Status: code prepared; Jetson performance NOT yet measured.
"""
import argparse
import json
import os
import queue
import sys
import threading
import time

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
MOCK = os.environ.get("DVSR_MOCK", "0") == "1"
# blobFromImage pre-processing was SLOWER on the Jetson CPU (5.2 vs 3.6 ms, 5 Oct); off by default
FAST_PRE = os.environ.get("DVSR_FAST_PRE", "0") == "1"


def _setup_backend(baseline_dir):
    """Import the frozen baseline module (and the real or mock GPU backend)."""
    if MOCK:
        sys.path.insert(0, HERE)
        import mock_trt
        mock_trt.install(os.environ.get("DVSR_MOCK_TWIN", "recorded"))
    for d in (baseline_dir, HERE):
        if d and d not in sys.path:
            sys.path.insert(0, d)
    import parallel_37fps as base          # frozen baseline, imported unchanged
    import pycuda.driver as cuda           # real, or the mock registered above
    return base, cuda


# =============================================================================
#  Frame source: reader thread, free-running or paced like a camera
# =============================================================================
class Frame:
    """t_cap  : capture time = latency origin. Paced: the SCHEDULED arrival t0 + k/fps (exact, immune to
                thread wake-up delays). Free-run: = t_take (a file has no capture time).
    t_avail: when the frame became visible to the pipeline (paced: reader wake-up after its sleep).
    t_take : when the pipeline took it (get_next / try_get_next)."""
    __slots__ = ("idx", "image", "t_avail", "t_cap", "t_take")

    def __init__(self, idx, image, t_avail):
        self.idx, self.image, self.t_avail = idx, image, t_avail
        self.t_cap = t_avail
        self.t_take = None


class FrameSource:
    """
    camera_fps == 0 : free-run. Every frame is delivered in order; t_avail is
                      the moment the pipeline takes it.
    camera_fps  > 0 : paced. Frame k "arrives" at t0 + k/fps. get_next() returns
                      the newest arrived frame (older ones are dropped and
                      counted), like a camera with a one-frame buffer.
    """

    def __init__(self, path, max_frames=0, start=0, camera_fps=0.0, inline=False):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video {path}")
        if start:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.start_idx, self.max, self.fps = start, max_frames, camera_fps
        self.inline = inline and camera_fps <= 0
        self.q = queue.Queue(maxsize=16)
        self.cond = threading.Condition()
        self.latest = None
        self.last_taken = start - 1
        self.drops = 0
        self.finished = False
        self.reader_done = False
        self.decode_ms = []
        self._k = start
        self._n = 0
        self.t0 = None

    def start(self):
        self.t0 = time.perf_counter() + 0.05
        if not self.inline:
            threading.Thread(target=self._run, daemon=True).start()

    def _read(self):
        if self.max and self._n >= self.max:
            return None
        t = time.perf_counter()
        ok, img = self.cap.read()
        self.decode_ms.append((time.perf_counter() - t) * 1e3)
        if not ok:
            return None
        f = Frame(self._k, img, None)
        self._k += 1
        self._n += 1
        return f

    def _run(self):
        while True:
            f = self._read()
            if f is None:
                break
            if self.fps > 0:
                t_sched = self.t0 + (f.idx - self.start_idx) / self.fps
                delay = t_sched - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                f.t_avail = time.perf_counter()
                f.t_cap = t_sched
                with self.cond:
                    self.latest = f
                    self.cond.notify_all()
            else:
                self.q.put(f)
        if self.fps > 0:
            with self.cond:
                self.reader_done = True
                self.cond.notify_all()
        else:
            self.q.put(None)

    def _take(self, f):
        if f.idx > self.last_taken + 1:
            self.drops += f.idx - self.last_taken - 1
        self.last_taken = f.idx
        f.t_take = time.perf_counter()
        return f

    def get_next(self):
        """Next frame (blocking). None at end of input."""
        if self.finished:
            return None
        if self.fps <= 0:
            f = self._read() if self.inline else self.q.get()
            if f is None:
                self.finished = True
                return None
            f.t_avail = f.t_cap = time.perf_counter()
            return self._take(f)
        with self.cond:
            while True:
                if self.latest is not None and self.latest.idx > self.last_taken:
                    return self._take(self.latest)
                if self.reader_done:
                    self.finished = True
                    return None
                self.cond.wait(0.5)

    def try_get_next(self):
        """Paced mode: the next frame only if it has already arrived, else None.
        Free-run mode: same as get_next() (a file always has the next frame)."""
        if self.fps <= 0:
            return self.get_next()
        with self.cond:
            if self.latest is not None and self.latest.idx > self.last_taken:
                return self._take(self.latest)
        return None


# =============================================================================
#  DVSR refresh policy (pure Python, unit-tested on the laptop)
# =============================================================================
class RefreshPolicy:
    def __init__(self, k_max=2, sides="LRB", border_px=4, conf=0.4,
                 refresh_on_fallback=True, margin_base=0, margin_per_age=0):
        self.k_max = max(1, int(k_max))
        self.sides = set(sides.upper())
        self.border_px = border_px
        self.conf = conf
        self.refresh_on_fallback = refresh_on_fallback
        self.margin_base = margin_base
        self.margin_per_age = margin_per_age

    def margin(self, age):
        return 0 if age <= 0 else self.margin_base + self.margin_per_age * (age - 1)

    def expand(self, roi, age, W, H):
        m = self.margin(age)
        if m <= 0:
            return tuple(int(v) for v in roi)
        x, y, w, h = roi
        x1, y1 = max(0, x - m), max(0, y - m)
        x2, y2 = min(W, x + w + m), min(H, y + h + m)
        return (int(x1), int(y1), int(x2 - x1), int(y2 - y1))

    def contact_sides(self, det, roi, W, H):
        x, y, w, h = roi
        px = self.border_px
        s = set()
        if x > 0 and det["x1"] <= x + px:
            s.add("L")
        if x + w < W and det["x2"] >= x + w - px:
            s.add("R")
        if y > 0 and det["y1"] <= y + px:
            s.add("T")
        if y + h < H and det["y2"] >= y + h - px:
            s.add("B")
        return s

    def decide_early(self, next_age, mask_ok):
        """Taken BEFORE YOLO(N) finishes, so the refresh can overlap YOLO(N):
        bounded staleness and unreliable masks."""
        if next_age >= self.k_max:
            return True, "age"
        if self.refresh_on_fallback and not mask_ok:
            return True, "fallback"
        return False, None

    def border_hit(self, dets, roi, age, W, H):
        """Taken AFTER YOLO(N): does the detector report that the REUSED ROI
        (age >= 1) cuts an object? Contacts on a fresh ROI (age 0) are ignored:
        they come from the ROI design itself and a refresh would not remove them."""
        if not self.sides or age < 1:
            return False
        for d in dets:
            if d["confidence"] >= self.conf and (self.contact_sides(d, roi, W, H) & self.sides):
                return True
        return False


class GateCalibration:
    """Candidate C4: consumer-calibrated gate (built by analysis/calibrate_gate.py).

    The drivable-area ROI is a SUPPORT region: obstacles stand on it but extend above it, so the
    gate is lifted at the top by a calibrated amount (all frames, all modes). On reused frames
    (age >= 1) the left/right edges are widened by a calibrated, age- and boundary-speed-dependent
    margin so that a stale gate keeps (1 - eps) of what the fresh gate would have contained.
    Both are quantiles learned against the ungated (full-frame) detector on calibration frames.
    Costs no GPU time: the detector input is a fixed 640x640 letterbox.
    """

    def __init__(self, path):
        with open(path) as fh:
            c = json.load(fh)
        self.path = path
        self.top_lift = int(round(c["top_lift"]))
        self.bins = [float(v) for v in c["speed_bins"]]
        self.lat = {int(a): [float(v) for v in row] for a, row in c["lateral"].items()}
        self.max_age = max(self.lat) if self.lat else 0

    def lateral(self, age, speed):
        if age <= 0 or not self.lat:
            return 0
        row = self.lat[min(age, self.max_age)]
        b = int(np.clip(np.digitize(speed, self.bins) - 1, 0, len(row) - 1))
        return int(round(row[b]))

    def apply(self, roi, age, speed, W, H):
        x, y, w, h = (int(v) for v in roi)
        if (x, y, w, h) == (0, 0, W, H):                # fallback gate: already the full frame
            return (x, y, w, h)
        m = self.lateral(age, speed)
        x1, y1 = max(0, x - m), max(0, y - self.top_lift)
        x2, y2 = min(W, x + w + m), min(H, y + h)
        return (x1, y1, x2 - x1, y2 - y1)


# =============================================================================
#  Pipeline
# =============================================================================
def make_pipeline_class(base, cuda):
    ParallelPipeline = base.ParallelPipeline

    class DVSRPipeline(ParallelPipeline):
        """Subclass of the frozen baseline. Baseline methods are not overridden."""

        def __init__(self, cfg, opt_host=False, policy=None, gpu_events=True):
            super().__init__(cfg)
            self.opt = opt_host
            self.full_frame_roi = False
            self.policy = policy or RefreshPolicy()
            self.TE, self.YE = self.twin_engine, self.yolo_engine
            self._tw_in = list(self.TE.inputs.values())[0]
            self._yo_in = list(self.YE.inputs.values())[0]
            self._yo_out = list(self.YE.outputs.values())[0]
            self._da_name, self._ll_name = self._twin_output_names()
            self.ev = None
            if gpu_events:
                try:
                    self.ev = {"twin": (cuda.Event(), cuda.Event()),
                               "yolo": (cuda.Event(), cuda.Event())}
                except Exception as e:                       # pragma: no cover
                    print(f"[DVSR] CUDA events unavailable ({e}); GPU spans not logged")
            self._blob_ok = self._self_test_blob()
            # Capture the RAW ROI measurement that GPUROIComputer.compute() passes to its own
            # dead-zone + EMA filter, so that DVSR can hold the measurement between refreshes
            # while still running the SAME filter at the frame rate (see step_dvsr).
            self._roi_smooth = self.roi._smooth_roi
            self._last_raw = None

            def _capture(raw):
                self._last_raw = raw
                return self._roi_smooth(raw)
            self.roi._smooth_roi = _capture
            self.roi_filter = "hold"           # "hold" (default) or "stale" (filter only at refreshes)
            # arrangement state
            self.pending = None            # frame idx whose TwinLiteNet+ is in flight
            self.pending_reason = None
            self.mask = None               # dict: idx, da, ll, cleaned, roi, ok
            self.gate_cal = None           # GateCalibration (candidate C4) or None = baseline gate
            self._speed = 0.0              # lateral gate-edge speed between the last two refreshes (px/frame)
            self._dec_pending = None       # dec mode: frame whose TwinLiteNet+ runs in the background
            self._dec_last = None          # dec mode: last frame idx sent to TwinLiteNet+
            print(f"[DVSR] opt_host={self.opt} blobFromImage={'on' if self._blob_ok else 'off (numpy path)'} "
                  f"k_max={self.policy.k_max} sides={''.join(sorted(self.policy.sides)) or '-'} "
                  f"margin={self.policy.margin_base}+{self.policy.margin_per_age}/frame "
                  f"fallback_refresh={self.policy.refresh_on_fallback}")

        # ------------------------------------------------------------------
        #  helpers shared by all arrangements
        # ------------------------------------------------------------------
        def _twin_output_names(self):
            names = list(self.TE.outputs.keys())
            da = ll = None
            for n in names:               # same rule as ParallelPipeline._postprocess_twin
                lo = n.lower()
                if "da" in lo or "driv" in lo or "area" in lo:
                    da = n
                elif "ll" in lo or "lane" in lo:
                    ll = n
            if da is None:
                da = names[0]
                ll = names[1] if len(names) >= 2 else None
            return da, ll

        def _self_test_blob(self):
            """Use cv2.dnn.blobFromImage only if it is bit-identical to the
            baseline's  cvtColor -> astype(float32) / 255 -> CHW  here."""
            if not hasattr(cv2, "dnn"):
                return False
            rng = np.random.default_rng(1)
            img = rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)
            ref = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            ref = ref.transpose(2, 0, 1)[None]
            try:
                b = cv2.dnn.blobFromImage(img, 1.0 / 255.0, swapRB=True)
            except Exception:
                return False
            return b.shape == ref.shape and np.array_equal(b, ref)

        def _blob_into(self, bgr, host, swap_rb=True):
            """bgr uint8 HxWx3 -> host buffer as float32 NCHW RGB/255, one pass."""
            h, w = bgr.shape[:2]
            if self._blob_ok and host.dtype == np.float32:
                b = cv2.dnn.blobFromImage(bgr, 1.0 / 255.0, swapRB=swap_rb)
                np.copyto(host[: b.size].reshape(b.shape), b)
            else:
                src = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if swap_rb else bgr
                np.divide(src.transpose(2, 0, 1), np.float32(255.0),
                          out=host[: 3 * h * w].reshape(3, h, w), casting="unsafe")

        def _enqueue(self, eng, which, tag):
            """H2D -> execute -> D2H on the engine's own stream; no host copy
            (the input is already in the pinned buffer)."""
            eng.tag = tag                                   # used only by the mock
            if self.ev:
                self.ev[which][0].record(eng.stream)
            for info in eng.inputs.values():
                cuda.memcpy_htod_async(info["device"], info["host"], eng.stream)
            eng.context.execute_async_v3(stream_handle=eng.stream.handle)
            for info in eng.outputs.values():
                cuda.memcpy_dtoh_async(info["host"], info["device"], eng.stream)
            if self.ev:
                self.ev[which][1].record(eng.stream)

        def _gpu_ms(self, which):
            if not self.ev:
                return None
            try:
                return self.ev[which][0].time_till(self.ev[which][1])
            except Exception:
                return None

        # ---- TwinLiteNet+ ----
        def twin_prepare(self, image):
            info = self._tw_in
            if self.opt and FAST_PRE:
                resized = cv2.resize(image, (self.cfg.TWIN_W, self.cfg.TWIN_H))
                self._blob_into(resized, info["host"], swap_rb=not self.cfg.TWIN_USE_BGR)
            else:                                           # = baseline infer_async copy
                blob = self._preprocess_twin(image)
                np.copyto(info["host"], blob.astype(info["dtype"]).ravel())

        def twin_masks(self):
            if not self.opt:
                return self._postprocess_twin(self.TE.get_outputs())
            outs = {n: i["host"].reshape(i["shape"]) for n, i in self.TE.outputs.items()}
            da = self._bin(outs[self._da_name], self.cfg.TWIN_INVERT_MASK)
            ll = self._bin(outs[self._ll_name]) if self._ll_name else None
            return da, ll

        def _bin(self, t, invert=False):
            if t.ndim == 4 and t.shape[1] == 2:
                # argmax over 2 channels == (c1 > c0); ties -> 0 in both
                m = np.greater(t[0, 1], t[0, 0]).view(np.uint8)
            else:
                m = self._to_binary_mask(t)
            return (1 - m) if invert else m

        # ---- YOLOv8n ----
        def yolo_prepare(self, image, roi):
            info = self._yo_in
            if not (self.opt and FAST_PRE):                 # = baseline path + copy
                blob, _, r, pad = self._preprocess_yolo(image, roi)
                np.copyto(info["host"], blob.astype(info["dtype"]).ravel())
                return r, pad
            x, y, w, h = roi
            S = self.cfg.YOLO_SIZE
            r = min(S / h, S / w)
            new_unpad = int(round(w * r)), int(round(h * r))
            dw = (S - new_unpad[0]) / 2
            dh = (S - new_unpad[1]) / 2
            crop = image[y:y + h, x:x + w]
            if (w, h) != tuple(new_unpad):
                resized = cv2.resize(crop, new_unpad, interpolation=cv2.INTER_LINEAR)
            else:
                resized = crop.copy()
            lb = cv2.copyMakeBorder(resized, int(round(dh - 0.1)), int(round(dh + 0.1)),
                                    int(round(dw - 0.1)), int(round(dw + 0.1)),
                                    cv2.BORDER_CONSTANT, value=(114, 114, 114))
            self._blob_into(lb, info["host"], swap_rb=True)
            return r, (dw, dh)

        def yolo_decode(self, roi, r, pad):
            if not self.opt:
                return self._postprocess_yolo(self.YE.get_outputs(), roi, r, pad)
            raw = self._yo_out["host"].reshape(self._yo_out["shape"])[0]   # (4+C, A) view
            cp = raw[4:]
            ms = cp.max(axis=0)
            idx = np.flatnonzero(ms > self.cfg.YOLO_CONF_THRESH)
            if idx.size == 0:
                return []
            return self._finish_yolo(raw[:4, idx].T, ms[idx], cp[:, idx].argmax(axis=0), roi, r, pad)

        def _finish_yolo(self, boxes_xywh, max_scores, class_ids, roi_coords, r, pad):
            """Lines after the confidence mask in parallel_37fps.postprocess_yolo,
            unchanged (same NMS, same mapping)."""
            boxes_xyxy = base._xywh_to_xyxy(boxes_xywh)
            CLASS_OFFSET = 4096.0
            offset = class_ids.astype(np.float64) * CLASS_OFFSET
            boxes_offset = boxes_xyxy.copy()
            boxes_offset[:, 0] += offset
            boxes_offset[:, 1] += offset
            boxes_offset[:, 2] += offset
            boxes_offset[:, 3] += offset
            keep = base._nms(boxes_offset, max_scores, self.cfg.YOLO_IOU_THRESH)
            boxes_xyxy = boxes_xyxy[keep]
            max_scores = max_scores[keep]
            class_ids = class_ids[keep]
            rx, ry, rw, rh = roi_coords
            dw, dh = pad
            dets = []
            for box, score, cid in zip(boxes_xyxy, max_scores, class_ids):
                bx1 = (box[0] - dw) / r
                by1 = (box[1] - dh) / r
                bx2 = (box[2] - dw) / r
                by2 = (box[3] - dh) / r
                cid = int(cid)
                name = self.class_names[cid] if cid < len(self.class_names) else f"class_{cid}"
                dets.append({"x1": int(rx + bx1), "y1": int(ry + by1),
                             "x2": int(rx + bx2), "y2": int(ry + by2),
                             "confidence": round(float(score), 4),
                             "class_id": cid, "class_name": name})
            return dets

        # ------------------------------------------------------------------
        #  Arrangements. Each returns (dets, info, stages); stages are ms.
        # ------------------------------------------------------------------
        def _seg_now(self, f, S):
            """Synchronous TwinLiteNet+ on frame f (prepare, run, wait)."""
            t = time.perf_counter()
            self.twin_prepare(f.image)
            t1 = time.perf_counter(); S["twin_pre"] = (t1 - t) * 1e3
            self._enqueue(self.TE, "twin", f.idx)
            t2 = time.perf_counter(); S["twin_launch"] = (t2 - t1) * 1e3
            self.TE.stream.synchronize()
            S["twin_wait"] = (time.perf_counter() - t2) * 1e3

        def _collect_and_roi(self, f, S):
            t = time.perf_counter()
            da, ll = self.twin_masks()
            t1 = time.perf_counter(); S["twin_post"] = (t1 - t) * 1e3
            self._last_raw = None
            roi, cleaned = self.roi.compute(da, f.image.shape[0], f.image.shape[1])
            S["roi"] = (time.perf_counter() - t1) * 1e3
            raw = self._last_raw if self._last_raw is not None else tuple(roi)   # None -> fallback
            S["gpu_twin"] = self._gpu_ms("twin")
            ok = tuple(roi) != (0, 0, f.image.shape[1], f.image.shape[0])
            if self.full_frame_roi:                     # analysis reference: detector without ROI
                roi = (0, 0, f.image.shape[1], f.image.shape[0])
            prev = self.mask
            if prev is not None and prev["ok"] and ok and f.idx > prev["idx"]:
                pr, r_ = prev["raw"], raw
                self._speed = max(abs(r_[0] - pr[0]), abs((r_[0] + r_[2]) - (pr[0] + pr[2]))) / (f.idx - prev["idx"])
            else:
                self._speed = 0.0
            self.mask = {"idx": f.idx, "da": da, "ll": ll, "cleaned": cleaned,
                         "roi": tuple(int(v) for v in roi), "raw": tuple(int(v) for v in raw), "ok": ok}

        def _gate(self, roi, age, f):
            """C4 gate correction (no-op unless --gate-cal is given or for the full-frame reference)."""
            if self.gate_cal is None or self.full_frame_roi:
                return tuple(int(v) for v in roi)
            return self.gate_cal.apply(roi, age, self._speed, f.image.shape[1], f.image.shape[0])

        def _yolo(self, f, roi, S, between=None):
            """YOLO prepare + launch; optional work while it runs; wait + decode."""
            t = time.perf_counter()
            r, pad = self.yolo_prepare(f.image, roi)
            t1 = time.perf_counter(); S["yolo_pre"] = (t1 - t) * 1e3
            self._enqueue(self.YE, "yolo", f.idx)
            t2 = time.perf_counter(); S["yolo_launch"] = (t2 - t1) * 1e3
            extra = between() if between else None
            t3 = time.perf_counter()
            self.YE.stream.synchronize()
            t4 = time.perf_counter(); S["yolo_wait"] = (t4 - t3) * 1e3
            dets = self.yolo_decode(roi, r, pad)
            S["yolo_post"] = (time.perf_counter() - t4) * 1e3
            S["gpu_yolo"] = self._gpu_ms("yolo")
            return dets, extra

        def step_seq(self, f):
            S = {}
            self._seg_now(f, S)
            self._collect_and_roi(f, S)
            g = self._gate(self.mask["roi"], 0, f)
            dets, _ = self._yolo(f, g, S)
            return dets, {"key": True, "reason": "every", "age": 0, "roi": g}, S, None, None

        def step_par(self, f, nxt):
            """Architecture A with harness helpers (same order as parallel_37fps)."""
            S = {}
            if self.pending == f.idx:
                t = time.perf_counter()
                self.TE.stream.synchronize()
                S["twin_wait"] = (time.perf_counter() - t) * 1e3
            else:
                self._seg_now(f, S)
            self.pending = None
            self._collect_and_roi(f, S)

            def launch_next():
                if nxt is None:
                    return
                t = time.perf_counter()
                self.twin_prepare(nxt.image)
                t1 = time.perf_counter(); S["twin_pre"] = (t1 - t) * 1e3
                self._enqueue(self.TE, "twin", nxt.idx)
                S["twin_launch"] = (time.perf_counter() - t1) * 1e3
                self.pending = nxt.idx

            g = self._gate(self.mask["roi"], 0, f)
            dets, _ = self._yolo(f, g, S, between=launch_next)
            return dets, {"key": True, "reason": "every", "age": 0, "roi": g}, S, None, None

        def step_dvsr(self, f, src):
            """Proposed method. Returns the look-ahead frame if one was taken."""
            S = {}
            W, H = f.image.shape[1], f.image.shape[0]
            reason = None
            if self.pending == f.idx:                    # refreshed, launched last frame
                t = time.perf_counter()
                self.TE.stream.synchronize()
                S["twin_wait"] = (time.perf_counter() - t) * 1e3
                self._collect_and_roi(f, S)
                reason = self.pending_reason
            elif (self.mask is None or self.pending == -1
                  or f.idx - self.mask["idx"] >= self.policy.k_max):
                # first frame / refresh deferred because the frame had not arrived /
                # age bound reached after dropped frames (paced mode): segment now
                reason = ("init" if self.mask is None else
                          self.pending_reason if self.pending == -1 else "age")
                self._seg_now(f, S)
                self._collect_and_roi(f, S)
            self.pending = None
            age = f.idx - self.mask["idx"]
            key = age == 0
            if key:
                roi = self.mask["roi"]
            elif self.roi_filter == "hold":
                # hold the last raw measurement, run the baseline's dead-zone + EMA filter at the
                # frame rate (exactly what GPUROIComputer.compute() does with a raw ROI)
                if not self.mask["ok"]:
                    roi = (0, 0, W, H)
                    self.roi.previous_smoothed_roi = roi
                else:
                    roi = tuple(int(v) for v in self._roi_smooth(self.mask["raw"]))
                    self.roi.previous_smoothed_roi = roi
                roi = self.policy.expand(roi, age, W, H)
            else:                                   # "stale": last smoothed ROI, filter frozen
                roi = self.policy.expand(self.mask["roi"], age, W, H)
            roi = self._gate(roi, age, f)           # C4: calibrated lift + staleness margin (opt-in)

            # early decision for N+1 (age / fallback): launched while YOLO(N) runs
            refresh, why = self.policy.decide_early(f.idx + 1 - self.mask["idx"], self.mask["ok"])
            box = {"nxt": None}

            def launch_next(reason_):
                nxt = src.try_get_next()          # never blocks in paced mode
                if nxt is None:                   # not arrived yet: segment it
                    self.pending, self.pending_reason = -1, reason_   # synchronously next step
                    return
                t0 = time.perf_counter()
                self.twin_prepare(nxt.image)
                t1 = time.perf_counter(); S["twin_pre"] = (t1 - t0) * 1e3
                self._enqueue(self.TE, "twin", nxt.idx)
                S["twin_launch"] = (time.perf_counter() - t1) * 1e3
                self.pending, self.pending_reason = nxt.idx, reason_
                box["nxt"] = nxt

            dets, _ = self._yolo(f, roi, S, between=(lambda: launch_next(why)) if refresh else None)

            # late decision (detector-validated): YOLO(N) reports the reused ROI cuts an object.
            # The launch is returned as a callback that the caller runs AFTER frame N's output
            # is released, so it never delays frame N; its GPU work overlaps the decision layer.
            late = None
            if not refresh:
                t = time.perf_counter()
                if self.policy.border_hit(dets, roi, age, W, H):
                    refresh, why = True, "border"

                    def late():
                        launch_next("border")
                        return box["nxt"]
                S["policy"] = (time.perf_counter() - t) * 1e3
            info = {"key": key, "reason": reason, "age": age, "roi": tuple(int(v) for v in roi),
                    "next_refresh": why if refresh else None}
            return dets, info, S, box["nxt"], late

        def step_dec(self, f):
            """B3, decoupled: YOLO on the FULL frame first; segmentation is off the detection path.
            TwinLiteNet+ runs every k_max frames, launched AFTER the output is released and collected
            after the NEXT output, so detection never waits for it. 'age' = frames since the frame of the
            newest completed mask (used offline for the on-road label of each detection)."""
            S = {}
            W, H = f.image.shape[1], f.image.shape[0]
            full = (0, 0, W, H)
            dets, _ = self._yolo(f, full, S)
            info = {"key": False, "reason": None, "roi": full,
                    "age": (f.idx - self.mask["idx"]) if self.mask is not None else -1}
            k = self.policy.k_max

            def late():
                if self._dec_pending is not None:          # collect the background segmentation
                    t = time.perf_counter()
                    self.TE.stream.synchronize()
                    S["twin_wait"] = (time.perf_counter() - t) * 1e3
                    self._collect_and_roi(self._dec_pending, S)
                    self._dec_pending = None
                if self._dec_last is None or f.idx - self._dec_last >= k:
                    t0 = time.perf_counter()
                    self.twin_prepare(f.image)
                    t1 = time.perf_counter(); S["twin_pre"] = (t1 - t0) * 1e3
                    self._enqueue(self.TE, "twin", f.idx)
                    S["twin_launch"] = (time.perf_counter() - t1) * 1e3
                    self._dec_pending, self._dec_last = f, f.idx
                    info["key"], info["reason"] = True, "seg_launch"
                return None
            return dets, info, S, None, late

    return DVSRPipeline


# =============================================================================
#  Utilisation probes
# =============================================================================
def read_proc_stat():
    try:
        with open("/proc/stat") as fh:
            v = [float(x) for x in fh.readline().split()[1:]]
        idle = v[3] + (v[4] if len(v) > 4 else 0)
        return sum(v), idle
    except Exception:
        return None


class GPULoadSampler:
    PATHS = ["/sys/devices/platform/17000000.gpu/load", "/sys/devices/platform/17000000.ga10b/load",
             "/sys/devices/gpu.0/load", "/sys/devices/platform/gpu.0/load"]

    def __init__(self, period=0.02):
        self.path = next((p for p in self.PATHS if os.path.exists(p)), None)
        self.vals, self.run, self.period = [], False, period

    def start(self):
        if self.path:
            self.run = True
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while self.run:
            try:
                with open(self.path) as fh:
                    self.vals.append(float(fh.read().strip()) / 10.0)
            except Exception:
                pass
            time.sleep(self.period)

    def stop(self):
        self.run = False
        return (float(np.mean(self.vals)) if self.vals else None), self.path


def busy_wait_ms(ms, mode="busy"):
    """Decision-layer stand-in. 'busy' = pure-Python spin (holds the GIL: can delay the reader thread);
    'sleep' = releases the GIL (use for latency measurements)."""
    if ms <= 0:
        return
    end = time.perf_counter() + ms / 1000.0
    if mode == "sleep":
        while True:
            rem = end - time.perf_counter()
            if rem <= 0:
                return
            time.sleep(rem if rem > 0.002 else 0)   # coarse sleep, then yield until the deadline
    while time.perf_counter() < end:
        pass


try:                                            # optional NVTX ranges for Nsight Systems
    import nvtx as _nvtx

    def rng(name):
        return _nvtx.annotate(name)
except Exception:                               # pragma: no cover
    import contextlib

    def rng(name):
        return contextlib.nullcontext()


def stats(v):
    v = np.asarray([x for x in v if x is not None], float)
    if v.size == 0:
        return None
    return {"mean": float(v.mean()), "sd": float(v.std()), "p50": float(np.percentile(v, 50)),
            "p95": float(np.percentile(v, 95)), "p99": float(np.percentile(v, 99)),
            "max": float(v.max()), "n": int(v.size)}


# =============================================================================
#  Main
# =============================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["seq", "par_orig", "par", "dvsr", "dec"],
                    help="dec = B3: YOLO on the FULL frame first every frame; TwinLiteNet+ every --k-max frames, "
                         "launched after the output and never waited on (segmentation decoupled from detection)")
    ap.add_argument("--opt-host", action="store_true", help="engineering layer (bit-identical host ops)")
    ap.add_argument("--baseline-dir", default=HERE, help="folder holding parallel_37fps.py and trt_engine.py")
    ap.add_argument("--twin-engine", default="./twinlite_384x640_int8.engine")
    ap.add_argument("--yolo-engine", default="./yolov8n_int8_old.engine")
    ap.add_argument("--video", default="./road.mp4")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=50, help="frames excluded from statistics")
    ap.add_argument("--camera-fps", type=float, default=0.0, help="0 = free-run; e.g. 30 = paced camera")
    ap.add_argument("--inline-read", action="store_true", help="decode in the main thread (free-run only)")
    ap.add_argument("--decision-ms", type=float, default=0.0, help="per-frame decision-layer stand-in (ms)")
    ap.add_argument("--decision-mode", default="busy", choices=["busy", "sleep"],
                    help="busy = Python spin holding the GIL (5 Oct runs); sleep = releases the GIL (use for latency)")
    ap.add_argument("--k-max", type=int, default=2)
    ap.add_argument("--sides", default="LRB", help="ROI sides whose contact triggers a refresh ('' = off)")
    ap.add_argument("--border-px", type=int, default=4)
    ap.add_argument("--trigger-conf", type=float, default=0.4)
    ap.add_argument("--margin-base", type=int, default=0,
                    help="extra ROI margin on reused frames (px). Laptop runs: >0 changes the crop and hurts agreement")
    ap.add_argument("--margin-per-age", type=int, default=0)
    ap.add_argument("--roi-filter", default="hold", choices=["hold", "stale"],
                    help="reused frames: hold the raw ROI and run the EMA every frame (hold), or freeze it (stale)")
    ap.add_argument("--no-fallback-refresh", action="store_true")
    ap.add_argument("--no-gpu-events", action="store_true")
    ap.add_argument("--full-frame-roi", action="store_true",
                    help="analysis reference only (seq mode): detector on the full frame, no ROI")
    ap.add_argument("--gate-cal", default=None,
                    help="candidate C4: JSON from analysis/calibrate_gate.py (calibrated gate lift + staleness margins)")
    ap.add_argument("--out", default="./dvsr_runs")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    base, cuda = _setup_backend(a.baseline_dir)
    DVSRPipeline = make_pipeline_class(base, cuda)
    cfg = base.PipelineConfig()
    cfg.TWIN_ENGINE, cfg.YOLO_ENGINE, cfg.VIDEO_PATH = a.twin_engine, a.yolo_engine, a.video
    cfg.SHOW_WINDOW = cfg.SAVE_VIDEO = False
    policy = RefreshPolicy(a.k_max, a.sides, a.border_px, a.trigger_conf,
                           not a.no_fallback_refresh, a.margin_base, a.margin_per_age)
    pipe = DVSRPipeline(cfg, opt_host=a.opt_host, policy=policy, gpu_events=not a.no_gpu_events)
    pipe.full_frame_roi = a.full_frame_roi and a.mode == "seq"
    pipe.roi_filter = a.roi_filter
    if a.gate_cal:
        pipe.gate_cal = GateCalibration(a.gate_cal)
        print(f"[DVSR] C4 gate: {a.gate_cal} top_lift={pipe.gate_cal.top_lift}px lateral={pipe.gate_cal.lat} "
              f"speed_bins={pipe.gate_cal.bins}")

    tag = a.tag or (f"{a.mode}{'_opt' if a.opt_host else ''}"
                    f"{'_k%d' % a.k_max if a.mode in ('dvsr', 'dec') else ''}"
                    f"{'_cam%g' % a.camera_fps if a.camera_fps else ''}"
                    f"{'_dec%g' % a.decision_ms if a.decision_ms else ''}")
    os.makedirs(a.out, exist_ok=True)
    src = FrameSource(a.video, a.max_frames, a.start, a.camera_fps, a.inline_read)

    # mock-only: tell the recorded-mask TwinLiteNet+ which frame it is looking at
    if MOCK and a.mode == "par_orig":
        TE, ctx = pipe.twin_engine, {}
        o_inf, o_async = TE.infer, TE.infer_async
        TE.infer = lambda d: (setattr(TE, "tag", ctx["cur"]), o_inf(d))[1]
        TE.infer_async = lambda d: (setattr(TE, "tag", ctx["nxt"]), o_async(d))[1]

    log, t_prev = [], None
    gpu = GPULoadSampler()
    cpu0, pt0 = read_proc_stat(), time.process_time()
    src.start()
    gpu.start()
    t_wall0 = time.perf_counter()

    def emit(f, dets, info, S, t_start, after=None):
        nonlocal t_prev
        t_out = time.perf_counter()
        with rng("after_output"):
            nxt_late = after() if after else None        # deferred work (DVSR border refresh, dec segmentation)
        t_after = time.perf_counter()
        with rng("decision"):
            busy_wait_ms(a.decision_ms, a.decision_mode)  # decision layer stand-in
        t_done = time.perf_counter()
        rec = {"idx": f.idx, "proc_ms": (t_out - t_start) * 1e3,
               # capture-to-output latency (paced: from the SCHEDULED capture time)
               "latency_ms": (t_out - f.t_cap) * 1e3,
               "latency_wake_ms": (t_out - f.t_avail) * 1e3,        # old definition, for continuity
               "queue_ms": ((f.t_take or t_start) - f.t_cap) * 1e3,  # captured -> taken by the pipeline
               "wait_next_ms": S.get("wait_next", 0.0),              # blocked on a FUTURE frame (look-ahead)
               "after_ms": (t_after - t_out) * 1e3,
               "period_ms": None if t_prev is None else (t_out - t_prev) * 1e3,
               "decision_ms": (t_done - t_out) * 1e3, "stages": S, "n": len(dets),
               "dets": [[d["x1"], d["y1"], d["x2"], d["y2"], d["confidence"], d["class_id"]] for d in dets]}
        rec.update(info)
        log.append(rec)
        t_prev = t_out
        if not a.quiet and len(log) % 100 == 0:
            p = [r["period_ms"] for r in log[-100:] if r["period_ms"]]
            print(f"  [{f.idx:5d}] period {np.mean(p):6.2f} ms  proc {rec['proc_ms']:6.2f}  "
                  f"key={info.get('key')} reason={info.get('reason')} dets={len(dets)}", flush=True)
        return nxt_late

    cur = src.get_next()
    while cur is not None:
        t_start = time.perf_counter()
        nxt = None
        late = None
        rng_f = rng(f"frame {cur.idx}"); rng_f.__enter__()
        if a.mode == "seq":
            dets, info, S, _, _ = pipe.step_seq(cur)
        elif a.mode == "dec":
            dets, info, S, _, late = pipe.step_dec(cur)
        elif a.mode == "par":
            t_w = time.perf_counter()
            with rng("wait_next"):
                nxt = src.get_next()                     # look-ahead read, as in the baseline (BLOCKING)
            wn = (time.perf_counter() - t_w) * 1e3
            dets, info, S, _, _ = pipe.step_par(cur, nxt)
            S["wait_next"] = wn
        elif a.mode == "par_orig":
            t_w = time.perf_counter()
            with rng("wait_next"):
                nxt = src.get_next()                     # BLOCKING look-ahead read, as in parallel_37fps.py
            wn = (time.perf_counter() - t_w) * 1e3
            if MOCK:
                ctx["cur"], ctx["nxt"] = cur.idx, (nxt.idx if nxt else cur.idx)
            res = pipe.process_frame(cur.image, next_image=nxt.image if nxt else None, frame_idx=cur.idx)
            dets, S = res["detections"], dict(res["latency"])
            S["wait_next"] = wn
            info = {"key": True, "reason": "every", "age": 0, "roi": tuple(int(v) for v in res["roi"])}
        else:
            dets, info, S, nxt, late = pipe.step_dvsr(cur, src)
        nxt_late = emit(cur, dets, info, S, t_start, after=late)
        rng_f.__exit__(None, None, None)
        if nxt is None:
            nxt = nxt_late
        cur = nxt if nxt is not None else src.get_next()

    wall = time.perf_counter() - t_wall0
    gpu_load, gpu_path = gpu.stop()
    cpu1, pt1 = read_proc_stat(), time.process_time()
    cpu_util = None
    if cpu0 and cpu1 and cpu1[0] > cpu0[0]:
        cpu_util = 100.0 * (1 - (cpu1[1] - cpu0[1]) / (cpu1[0] - cpu0[0]))

    L = log[a.warmup:] if len(log) > a.warmup else log
    keys = sorted({k for r in L for k in r["stages"]})
    summ = {
        "tag": tag, "mode": a.mode, "opt_host": a.opt_host, "args": vars(a),
        "frames_out": len(log), "frames_in_stats": len(L), "drops": src.drops, "wall_s": wall,
        "period_ms": stats(r["period_ms"] for r in L), "proc_ms": stats(r["proc_ms"] for r in L),
        "latency_ms": stats(r["latency_ms"] for r in L),
        "fps_mean_period": None, "refresh_rate": float(np.mean([r["key"] for r in L])) if L else None,
        "reasons": {}, "stages": {k: stats(r["stages"].get(k) for r in L) for k in keys},
        "cpu_util_all_cores_pct": cpu_util, "process_cpu_cores": (pt1 - pt0) / wall if wall else None,
        "gpu_load_sysfs_pct": gpu_load, "gpu_load_path": gpu_path,
        "decode_ms": stats(src.decode_ms),
    }
    if summ["period_ms"]:
        summ["fps_mean_period"] = 1000.0 / summ["period_ms"]["mean"]
    for r in L:
        if r.get("key"):
            summ["reasons"][str(r.get("reason"))] = summ["reasons"].get(str(r.get("reason")), 0) + 1
    gt = [r["stages"].get("gpu_twin") for r in L]
    gy = [r["stages"].get("gpu_yolo") for r in L]
    if wall and any(x is not None for x in gt + gy):
        busy = sum(x for x in gt if x) + sum(x for x in gy if x)
        summ["gpu_span_busy_pct_est"] = 100.0 * busy / (sum(r["period_ms"] or 0 for r in L) or 1)
    with open(os.path.join(a.out, f"{tag}_log.json"), "w") as fh:
        json.dump(log, fh)
    with open(os.path.join(a.out, f"{tag}_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)

    def fmt(s):
        return "-" if not s else f"{s['mean']:7.2f} {s['sd']:6.2f} {s['p50']:7.2f} {s['p95']:7.2f} {s['max']:7.2f}"
    print("\n" + "=" * 78)
    print(f"  {tag}: {len(L)} frames in stats (warm-up {a.warmup} excluded), drops={src.drops}")
    print(f"  {'metric':22s}{'mean':>8s}{'sd':>7s}{'p50':>8s}{'p95':>8s}{'max':>8s}")
    for k in ("period_ms", "proc_ms", "latency_ms"):
        print(f"  {k:22s}{fmt(summ[k])}")
    for k in keys:
        print(f"    {k:20s}{fmt(summ['stages'][k])}")
    print(f"  FPS (1000/mean period): {summ['fps_mean_period'] and round(summ['fps_mean_period'], 2)}")
    if a.mode == "dvsr":
        print(f"  refresh rate: {summ['refresh_rate']:.3f}  reasons: {summ['reasons']}")
    print(f"  CPU all cores: {cpu_util and round(cpu_util, 1)} %   process cores: "
          f"{summ['process_cpu_cores'] and round(summ['process_cpu_cores'], 2)}   GPU sysfs: {gpu_load} ({gpu_path})")
    print(f"  logs: {os.path.join(a.out, tag)}_log.json / _summary.json")
    print("=" * 78)
    return summ


if __name__ == "__main__":
    main()
