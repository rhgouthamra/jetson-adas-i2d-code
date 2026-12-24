#!/usr/bin/env python3
"""
cpu_lanes_gpu2 (10 Dec 2026 pm): copy of cpu_lanes_gpu/lanes_pipeline.py (md5 d0bf9638) + three options:
  --gpu-serial  (W2-GS-GPU) a lock around the GPU section of the GPU pre/post path (upload .. stream sync), as in
                cpu_lanes_gs; lock wait logged as twin_gpulock / yolo_gpulock and excluded from twin_pre / yolo_pre.
  --gc-log      time every CPython GC (as cpu_lanes_gc) -> TAG_gc.json
  --gc-freeze   gc.collect(); gc.freeze() after set-up, then gc.freeze() every 2 s from a helper thread, so the
                per-frame records the harness keeps are never re-scanned by gen-1/gen-2 collections
  --rss-log     resident memory every 1 s -> TAG_rss.json  [t_s, rss_MB, gc_freeze_count]
  Without these flags the behaviour is identical to cpu_lanes_gpu.

cpu_lanes_gpu (10 Dec 2026): copy of cpu_lanes_dec/lanes_pipeline.py (md5 04b04638) + GPU pre/post-processing.
  --gpu-prepost  Work.segment / Work.detect (no-ROI, full-frame path used by seq_noroi and archc_w2) do the
                 pre-processing (bilinear resize / letterbox, BGR->RGB, /255, CHW) and the post-processing
                 (2-class mask argmax; YOLO max-class + threshold) in CUDA kernels on the engine stream, writing
                 straight into the TensorRT input buffer and copying back only masks / candidate boxes.
                 YOLO NMS + mapping stay on the CPU (same code as parallel_37fps.postprocess_yolo).
  --gpu-verify N for the first N frames also run the original CPU path and log agreement (v_* stage keys).
  Without these flags the behaviour is identical to cpu_lanes_dec.

CPU lanes: per-model CPU cores for pre/post-processing, GPU-only inference  (EXPERIMENTAL PROTOTYPE)
=====================================================================================================

Idea (team, 13 Oct 2026): the parallel arrangements lose latency because ONE Python thread serializes the
CPU side of both networks (pre-processing, TensorRT launch, mask post-processing, ROI, YOLO decode,
decision), and that serialization also keeps the two GPU streams from ever having work at the same time
(Nsight: 0.0 ms co-pending in par_orig / dvsr / dec). Give each model its own CPU lane - a thread pinned to
its own cores - that does only that model's CPU-side work; all inference stays on the GPU.

Arms (--arch)
-------------
  serial     control: segmentation lane work and detection lane work in ONE thread, same functions,
             same camera (= harness --mode seq, rebuilt on this code path).
  same       two-stage lane pipeline, same-frame ROI. Seg lane: newest frame -> TwinLiteNet+ pre ->
             launch -> wait -> masks -> ROI(N); hands (N, ROI(N)) to the det lane and takes the newest
             frame. Det lane: YOLOv8n on ROI(N) -> decode -> output -> decision. Every output still uses
             its OWN frame's mask, as in seq/par_orig, so the detections equal seq's for processed frames.
  async_roi  seg lane segments the newest frame whenever it is free (or every --seg-every frames);
             det lane runs YOLOv8n on every newest frame with the ROI of the newest COMPLETED mask (age >= 0).
  decoupled  det lane runs YOLOv8n on the FULL frame every newest frame; seg lane runs in parallel on its
             own cores (masks for lanes / on-road labels). Lane version of harness dec_k1 / dec_k3.
  par_lanes  Architecture A / B2 (par_orig schedule): YOLO(N) overlapped with TwinLiteNet+(N+1), each model's CPU
             work on its own lane.
  archc      Architecture C (no ROI, SAME frame to both models, archC_sameframe_v4 schedule): the result of frame N is
             released when masks AND full-frame detections of N are ready; latency is measured to that point.
             --archc-workers 1: one thread does it all in v4 order (pre T, pre Y, launch T, launch Y, post-process
             whichever finishes first, then the other) = control.
             --archc-workers 2: the main lane hands frame N to a TwinLiteNet+ lane (--seg-cores) and a YOLOv8n lane
             (--det-cores) at the same moment; each does pre -> launch -> wait -> post on its own cores, so the two
             GPU streams get work together and the two post-processing steps run on different cores.

Measurement is identical to dvsr_pipeline.py: FrameSource camera emulation (frame k captured at
t0 + k/F, one-frame buffer, drops counted), latency = t_out - t_cap, 7.3 ms decision stand-in
(--decision-mode sleep), first --warmup outputs excluded, CUDA-event GPU spans per network.
The pre/post-processing functions are the frozen baseline's own (parallel_37fps.ParallelPipeline:
_preprocess_twin, _postprocess_twin, GPUROIComputer.compute, _preprocess_yolo, _postprocess_yolo),
so the work per frame is the same as harness --mode seq without --opt-host.

Backends (--backend)
--------------------
  jetson   PyCUDA + TensorRT engines (the real system).
  emu      laptop emulation (lanes_emu.py, CuPy): GPU work = kernel sequences confined to 8 SMs and
           calibrated to the Orin Nano's measured kernel counts and times; CPU work = the real baseline
           pre/post-processing on the real video. Validates logic and GIL/overlap behaviour, NOT Jetson timing.

Part of: Heterogeneous Edge-ADAS Pipeline (final-year project). Status: code prepared, Jetson NOT run.
"""
import argparse
import ctypes
import json
import os
import queue
import sys
import threading
import time

import numpy as np
import cv2

# ---------------------------------------------------------------- cpu_lanes_gpu: CUDA pre/post kernels
GPU_PREPOST = False
GPU_VERIFY = 0
import gc
GPU_LOCK = threading.Lock()   # cpu_lanes_gpu2
GPU_SERIAL = False
GC_EVENTS = []
_K = {}
_K_LOCK = threading.Lock()
_KSRC = r"""
extern "C" {
__global__ void resize_norm(const unsigned char* src, int W, int H, float* dst, int OW, int OH,
                            int nw, int nh, int left, int top, float padv, int rgb)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= OW || y >= OH) return;
    int plane = OW * OH; float v[3];
    int xi = x - left, yi = y - top;
    if (xi < 0 || yi < 0 || xi >= nw || yi >= nh) { v[0] = v[1] = v[2] = padv; }
    else {
        /* OpenCV 4.x INTER_LINEAR for 8U, bit-exact: 11-bit fixed-point coefficients (saturate_cast<short>(a*2048)),
           horizontal pass in int, vertical pass as in VResizeLinearVec_32s8u (checked bit-exact vs cv2.resize). */
        float fx = (float)(((double)xi + 0.5) * ((double)W / (double)nw) - 0.5);
        float fy = (float)(((double)yi + 0.5) * ((double)H / (double)nh) - 0.5);
        int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
        fx -= x0; fy -= y0;
        if (x0 < 0) { x0 = 0; fx = 0.f; }
        if (y0 < 0) { y0 = 0; fy = 0.f; }
        if (x0 >= W - 1) { x0 = W - 1; fx = 0.f; }
        if (y0 >= H - 1) { y0 = H - 1; fy = 0.f; }
        int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, H - 1);
        int a0 = __float2int_rn((1.f - fx) * 2048.f), a1 = __float2int_rn(fx * 2048.f);
        int b0 = __float2int_rn((1.f - fy) * 2048.f), b1 = __float2int_rn(fy * 2048.f);
        for (int c = 0; c < 3; c++) {
            int h0 = src[(y0 * W + x0) * 3 + c] * a0 + src[(y0 * W + x1) * 3 + c] * a1;
            int h1 = src[(y1 * W + x0) * 3 + c] * a0 + src[(y1 * W + x1) * 3 + c] * a1;
            int t = (((b0 * (h0 >> 4)) >> 16) + ((b1 * (h1 >> 4)) >> 16) + 2) >> 2;
            t = t < 0 ? 0 : (t > 255 ? 255 : t);
            v[c] = (float)t / 255.f;
        }
    }
    for (int c = 0; c < 3; c++) dst[c * plane + y * OW + x] = v[rgb ? 2 - c : c];
}
__global__ void argmax2(const float* da, const float* ll, unsigned char* out, int n, int inv)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned char a = da[n + i] > da[i];      /* np.argmax over 2 channels: ties -> 0 */
    out[i] = inv ? (unsigned char)(1 - a) : a;
    out[n + i] = ll[n + i] > ll[i];
}
__global__ void yolo_decode(const float* o, int A, int C, float thr, float* cand, int* cnt, int maxc)
{
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= A) return;
    float best = -1e30f; int bc = 0;
    for (int c = 0; c < C; c++) { float s = o[(4 + c) * A + j]; if (s > best) { best = s; bc = c; } }
    if (best > thr) {
        int k = atomicAdd(cnt, 1);
        if (k < maxc) { float* p = cand + k * 6;
            p[0] = o[j]; p[1] = o[A + j]; p[2] = o[2 * A + j]; p[3] = o[3 * A + j]; p[4] = best; p[5] = (float)bc; }
    }
}
}
"""


def _kernels():
    with _K_LOCK:
        if not _K:
            from pycuda.compiler import SourceModule
            m = SourceModule(_KSRC, options=["-O3"], no_extern_c=True)
            _K.update(resize=m.get_function("resize_norm"), argmax=m.get_function("argmax2"),
                      decode=m.get_function("yolo_decode"), mod=m)
        return _K

HERE = os.path.dirname(os.path.abspath(__file__))


def pc():
    return time.perf_counter()


# =============================================================================
#  Thread pinning (Linux: sched_setaffinity on the thread id; Windows: SetThreadAffinityMask)
# =============================================================================
def pin_current_thread(cores):
    """Pin the CALLING thread to `cores` (iterable of logical CPU ids). Returns the applied set or a reason."""
    if not cores:
        return "not pinned"
    cores = sorted(int(c) for c in cores)
    if hasattr(os, "sched_setaffinity"):
        tid = threading.get_native_id()
        os.sched_setaffinity(tid, cores)
        return sorted(os.sched_getaffinity(tid))
    if sys.platform == "win32":
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentThread.restype = ctypes.c_void_p
        k32.SetThreadAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        k32.SetThreadAffinityMask.restype = ctypes.c_size_t
        mask = 0
        for c in cores:
            mask |= 1 << c
        if k32.SetThreadAffinityMask(k32.GetCurrentThread(), mask) == 0:
            return f"failed (winerror {ctypes.get_last_error()})"
        return cores
    return "unsupported on this platform"


def parse_cores(s):
    s = (s or "").strip()
    if not s or s.lower() == "none":
        return []
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


# =============================================================================
#  Priority streams through the CUDA driver API (Jetson backend; PyCUDA streams have no priority)
# =============================================================================
class _DriverStream:
    """A cuStreamCreateWithPriority stream used through ctypes. Same surface the lanes need from a
    pycuda Stream: .handle, .synchronize(), plus async copies and events. Must be created in a thread
    whose CUDA context is current."""
    _lib = None

    @classmethod
    def lib(cls):
        if cls._lib is None:
            L = ctypes.CDLL("libcuda.so.1")
            vp, u64, sz = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t
            L.cuCtxGetStreamPriorityRange.argtypes = [ctypes.POINTER(ctypes.c_int)] * 2
            L.cuStreamCreateWithPriority.argtypes = [ctypes.POINTER(vp), ctypes.c_uint, ctypes.c_int]
            L.cuMemcpyHtoDAsync_v2.argtypes = [u64, vp, sz, vp]
            L.cuMemcpyDtoHAsync_v2.argtypes = [vp, u64, sz, vp]
            L.cuStreamSynchronize.argtypes = [vp]
            L.cuEventCreate.argtypes = [ctypes.POINTER(vp), ctypes.c_uint]
            L.cuEventRecord.argtypes = [vp, vp]
            L.cuEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), vp, vp]
            L.cuEventQuery.argtypes = [vp]
            cls._lib = L
        return cls._lib

    @staticmethod
    def _chk(r, what):
        if r != 0:
            raise RuntimeError(f"{what} failed with CUresult {r}")

    def __init__(self, level):
        L = self.lib()
        least, greatest = ctypes.c_int(), ctypes.c_int()
        self._chk(L.cuCtxGetStreamPriorityRange(ctypes.byref(least), ctypes.byref(greatest)), "priority range")
        self.priority = greatest.value if level == "high" else least.value
        self.range = (least.value, greatest.value)
        s = ctypes.c_void_p()
        self._chk(L.cuStreamCreateWithPriority(ctypes.byref(s), 1, self.priority), "cuStreamCreateWithPriority")
        self.handle = s.value
        self.ev = []
        for _ in range(2):
            e = ctypes.c_void_p()
            self._chk(L.cuEventCreate(ctypes.byref(e), 0), "cuEventCreate")
            self.ev.append(e)

    def htod(self, device, host):
        self._chk(self.lib().cuMemcpyHtoDAsync_v2(int(device), host.ctypes.data, host.nbytes, self.handle), "HtoD")

    def dtoh(self, host, device):
        self._chk(self.lib().cuMemcpyDtoHAsync_v2(host.ctypes.data, int(device), host.nbytes, self.handle), "DtoH")

    def record(self, i):
        self._chk(self.lib().cuEventRecord(self.ev[i], self.handle), "cuEventRecord")

    def synchronize(self):
        self._chk(self.lib().cuStreamSynchronize(self.handle), "cuStreamSynchronize")

    def query(self):
        """True when everything up to the end event has finished (cuEventQuery: 0 = done, 600 = not ready)."""
        return self.lib().cuEventQuery(self.ev[1]) == 0

    def elapsed(self):
        ms = ctypes.c_float()
        self._chk(self.lib().cuEventElapsedTime(ctypes.byref(ms), self.ev[0], self.ev[1]), "cuEventElapsedTime")
        return ms.value


class EngineIO:
    """H2D -> execute -> D2H on one stream, with CUDA-event span (same as dvsr_pipeline._enqueue).
    Default: the engine's own PyCUDA stream. priority='high'/'low': a driver-API priority stream."""

    def __init__(self, eng, cuda, priority=None):
        self.eng, self.cuda = eng, cuda
        self.stream = eng.stream
        emu = getattr(cuda, "EMU", False)
        self.drv = _DriverStream(priority) if (priority and not emu) else None
        if priority and emu:                                   # emulator streams take a priority directly
            self.stream = cuda.Stream(priority=priority)
        if self.drv is None:
            self.handle = self.stream.handle
            try:
                self.ev = (cuda.Event(), cuda.Event())
            except Exception:                                  # pragma: no cover
                self.ev = None
        else:
            self.handle = self.drv.handle

    def enqueue(self, tag):
        e = self.eng
        e.tag = tag                                             # read by the emulator only
        if self.drv:
            self.drv.record(0)
            for info in e.inputs.values():
                self.drv.htod(info["device"], info["host"])
            e.context.execute_async_v3(stream_handle=self.handle)
            for info in e.outputs.values():
                self.drv.dtoh(info["host"], info["device"])
            self.drv.record(1)
            return
        s = self.stream
        if self.ev:
            self.ev[0].record(s)
        for info in e.inputs.values():
            self.cuda.memcpy_htod_async(info["device"], info["host"], s)
        e.context.execute_async_v3(stream_handle=self.handle)
        for info in e.outputs.values():
            self.cuda.memcpy_dtoh_async(info["host"], info["device"], s)
        if self.ev:
            self.ev[1].record(s)

    def sync(self):
        (self.drv or self.stream).synchronize()

    def done(self):
        """Non-blocking: has this engine's last enqueue finished? (backends without event query: True, so the
        caller falls back to synchronising in launch order)"""
        try:
            return self.drv.query() if self.drv else bool(self.ev[1].query())
        except (AttributeError, TypeError):
            return True

    def gpu_ms(self):
        try:
            if self.drv:
                return self.drv.elapsed()
            return self.ev[0].time_till(self.ev[1]) if self.ev else None
        except Exception:
            return None


# =============================================================================
#  The two models' CPU-side work (frozen baseline functions, harness 'seq' path without --opt-host)
# =============================================================================
class Done:
    """cpu_lanes_dec: wraps a finished result so Work.segment / Work.detect just return it (hook point only)."""
    def __init__(self, value):
        self.value = value


class Work:
    def __init__(self, pipe):
        self.pipe = pipe
        self.TE, self.YE = pipe.twin_engine, pipe.yolo_engine
        self.tw_in = list(self.TE.inputs.values())[0]
        self.yo_in = list(self.YE.inputs.values())[0]

    # ------------------------------------------------------------ cpu_lanes_gpu helpers
    def _tl(self):
        tl = self.__dict__.get("_tls")
        if tl is None:
            tl = self.__dict__.setdefault("_tls", threading.local())
        return tl

    def _upload(self, f, stream):
        import pycuda.driver as drv
        tl = self._tl()
        img = f.image
        if getattr(tl, "fshape", None) != img.shape:
            tl.fhost = drv.pagelocked_empty(img.size, np.uint8)
            tl.fdev = drv.mem_alloc(img.nbytes)
            tl.fshape, tl.fidx = img.shape, None
        if tl.fidx != f.idx:                           # S: one upload serves both networks of a frame
            np.copyto(tl.fhost, img.reshape(-1))
            drv.memcpy_htod_async(tl.fdev, tl.fhost, stream)
            tl.fidx = f.idx
        return tl

    def _segment_gpu(self, f, io, S):
        import pycuda.driver as drv
        K = _kernels(); cfg = self.pipe.cfg; st = io.stream
        H, W = f.image.shape[:2]
        OW, OH = cfg.TWIN_W, cfg.TWIN_H
        outs = list(self.TE.outputs.values())
        names = [o["name"].lower() for o in outs]
        da_i = next((i for i, n in enumerate(names) if "da" in n or "driv" in n or "area" in n), 0)
        ll_i = next((i for i, n in enumerate(names) if "ll" in n or "lane" in n), 1 - da_i)
        n = OW * OH
        t0 = pc()
        if GPU_SERIAL:
            GPU_LOCK.acquire()
            tq = pc(); S["twin_gpulock"] = (tq - t0) * 1e3; t0 = tq
        tl = self._upload(f, st)
        if getattr(tl, "mdev", None) is None:
            tl.mdev = drv.mem_alloc(2 * n); tl.mhost = drv.pagelocked_empty(2 * n, np.uint8)
        if io.ev: io.ev[0].record(st)
        K["resize"](tl.fdev, np.int32(W), np.int32(H), self.tw_in["device"], np.int32(OW), np.int32(OH),
                    np.int32(OW), np.int32(OH), np.int32(0), np.int32(0), np.float32(0.0),
                    np.int32(0 if cfg.TWIN_USE_BGR else 1), block=(32, 8, 1),
                    grid=((OW + 31) // 32, (OH + 7) // 8), stream=st)
        t1 = pc(); S["twin_pre"] = (t1 - t0) * 1e3
        self.TE.context.execute_async_v3(stream_handle=st.handle)
        K["argmax"](outs[da_i]["device"], outs[ll_i]["device"], tl.mdev, np.int32(n),
                    np.int32(1 if cfg.TWIN_INVERT_MASK else 0), block=(256, 1, 1), grid=((n + 255) // 256, 1), stream=st)
        drv.memcpy_dtoh_async(tl.mhost, tl.mdev, st)
        if io.ev: io.ev[1].record(st)
        t2 = pc(); S["twin_launch"] = (t2 - t1) * 1e3
        st.synchronize()
        if GPU_SERIAL:
            GPU_LOCK.release()
        t3 = pc(); S["twin_wait"] = (t3 - t2) * 1e3
        da = tl.mhost[:n].reshape(OH, OW).copy(); ll = tl.mhost[n:].reshape(OH, OW).copy()
        t4 = pc(); S["twin_post"] = (t4 - t3) * 1e3
        S["gpu_twin"] = io.gpu_ms()
        return {"idx": f.idx, "t_cap": f.t_cap, "da": da, "ll": ll, "roi": (0, 0, W, H), "ok": False, "t_done": t4}

    def _detect_gpu(self, f, io, S):
        import pycuda.driver as drv
        import parallel_37fps as B
        K = _kernels(); cfg = self.pipe.cfg; st = io.stream
        H, W = f.image.shape[:2]
        Y = cfg.YOLO_SIZE
        r = min(Y / H, Y / W)
        nw, nh = int(round(W * r)), int(round(H * r))
        dw, dh = (Y - nw) / 2, (Y - nh) / 2
        top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
        out = list(self.YE.outputs.values())[0]
        C, A = out["shape"][1] - 4, out["shape"][2]
        MAXC = 4096
        t0 = pc()
        if GPU_SERIAL:
            GPU_LOCK.acquire()
            tq = pc(); S["yolo_gpulock"] = (tq - t0) * 1e3; t0 = tq
        tl = self._upload(f, st)
        if getattr(tl, "cdev", None) is None:
            tl.cdev = drv.mem_alloc(MAXC * 6 * 4); tl.chost = drv.pagelocked_empty(MAXC * 6, np.float32)
            tl.ndev = drv.mem_alloc(4); tl.nhost = drv.pagelocked_empty(1, np.int32)
        if io.ev: io.ev[0].record(st)
        K["resize"](tl.fdev, np.int32(W), np.int32(H), self.yo_in["device"], np.int32(Y), np.int32(Y),
                    np.int32(nw), np.int32(nh), np.int32(left), np.int32(top), np.float32(114.0 / 255.0),
                    np.int32(1), block=(32, 8, 1), grid=((Y + 31) // 32, (Y + 7) // 8), stream=st)
        t1 = pc(); S["yolo_pre"] = (t1 - t0) * 1e3
        self.YE.context.execute_async_v3(stream_handle=st.handle)
        drv.memset_d32_async(tl.ndev, 0, 1, st)
        K["decode"](out["device"], np.int32(A), np.int32(C), np.float32(cfg.YOLO_CONF_THRESH), tl.cdev, tl.ndev,
                    np.int32(MAXC), block=(256, 1, 1), grid=((A + 255) // 256, 1), stream=st)
        drv.memcpy_dtoh_async(tl.nhost, tl.ndev, st)
        drv.memcpy_dtoh_async(tl.chost, tl.cdev, st)
        if io.ev: io.ev[1].record(st)
        t2 = pc(); S["yolo_launch"] = (t2 - t1) * 1e3
        st.synchronize()
        if GPU_SERIAL:
            GPU_LOCK.release()
        t3 = pc(); S["yolo_wait"] = (t3 - t2) * 1e3
        k = int(min(tl.nhost[0], MAXC))
        dets = []
        if k:
            c = tl.chost[:k * 6].reshape(k, 6).astype(np.float64)
            boxes = B._xywh_to_xyxy(c[:, :4]); sc = c[:, 4]; cid = c[:, 5].astype(np.int64)
            off = boxes + (cid.astype(np.float64) * 4096.0)[:, None]
            keep = B._nms(off, sc, cfg.YOLO_IOU_THRESH)
            names = self.pipe.class_names
            for i in keep:
                b = boxes[i]
                ci = int(cid[i])
                dets.append({"x1": int((b[0] - dw) / r), "y1": int((b[1] - dh) / r),
                             "x2": int((b[2] - dw) / r), "y2": int((b[3] - dh) / r),
                             "confidence": round(float(sc[i]), 4), "class_id": ci,
                             "class_name": names[ci] if ci < len(names) else f"class_{ci}"})
        S["yolo_post"] = (pc() - t3) * 1e3
        S["gpu_yolo"] = io.gpu_ms()
        S["yolo_cand"] = k
        return dets

    def segment(self, f, io, S, with_roi=True):
        if isinstance(io, Done):                       # cpu_lanes_dec: result already computed (archc_w1)
            return io.value
        if GPU_PREPOST and not with_roi:
            m = self._segment_gpu(f, io, S)
            if f.idx < GPU_VERIFY:
                S2 = {}
                t1 = self.twin_pre(f, S2); io.enqueue(f.idx); io.sync()
                ref = self.twin_post(f, io, S2, False)
                S["v_da"] = float(np.mean(ref["da"] == m["da"])); S["v_ll"] = float(np.mean(ref["ll"] == m["ll"]))
            return m
        """TwinLiteNet+ on frame f -> masks -> ROI (with_roi=False: no ROI, as in Architecture C).
        Returns the mask record."""
        t1 = self.twin_pre(f, S)
        io.enqueue(f.idx)
        t2 = pc(); S["twin_launch"] = (t2 - t1) * 1e3
        io.sync()
        S["twin_wait"] = (pc() - t2) * 1e3
        return self.twin_post(f, io, S, with_roi)

    def twin_pre(self, f, S):
        t0 = pc()
        blob = self.pipe._preprocess_twin(f.image)
        np.copyto(self.tw_in["host"], blob.astype(self.tw_in["dtype"]).ravel())
        t1 = pc(); S["twin_pre"] = (t1 - t0) * 1e3
        return t1

    def twin_post(self, f, io, S, with_roi=True):
        p = self.pipe
        t3 = pc()
        da, ll = p._postprocess_twin(self.TE.get_outputs())
        t4 = pc(); S["twin_post"] = (t4 - t3) * 1e3
        H, W = f.image.shape[:2]
        if with_roi:
            roi, _ = p.roi.compute(da, H, W)
            t5 = pc(); S["roi"] = (t5 - t4) * 1e3
        else:
            roi, t5 = (0, 0, W, H), t4
        S["gpu_twin"] = io.gpu_ms()
        roi = tuple(int(v) for v in roi)
        return {"idx": f.idx, "t_cap": f.t_cap, "da": da, "ll": ll, "roi": roi,
                "ok": roi != (0, 0, W, H), "t_done": t5}

    def detect(self, f, roi, io, S):
        if isinstance(io, Done):                       # cpu_lanes_dec: result already computed (archc_w1)
            return io.value
        H0, W0 = f.image.shape[:2]
        if GPU_PREPOST and tuple(roi) == (0, 0, W0, H0):
            d = self._detect_gpu(f, io, S)
            if f.idx < GPU_VERIFY:
                S2 = {}
                t1, r, pad = self.yolo_pre(f, roi, S2); io.enqueue(f.idx); io.sync()
                ref = self.yolo_post(roi, r, pad, io, S2)
                def iou(a, b):
                    x1, y1 = max(a["x1"], b["x1"]), max(a["y1"], b["y1"]); x2, y2 = min(a["x2"], b["x2"]), min(a["y2"], b["y2"])
                    i = max(0, x2 - x1) * max(0, y2 - y1)
                    u = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - i
                    return i / u if u > 0 else 0.0
                used, match = set(), 0
                for a in ref:
                    for j, b in enumerate(d):
                        if j not in used and a["class_id"] == b["class_id"] and iou(a, b) > 0.9 \
                                and abs(a["confidence"] - b["confidence"]) < 0.02:
                            used.add(j); match += 1; break
                S["v_det_ref"], S["v_det_gpu"], S["v_det_match"] = len(ref), len(d), match
            return d
        t1, r, pad = self.yolo_pre(f, roi, S)
        io.enqueue(f.idx)
        t2 = pc(); S["yolo_launch"] = (t2 - t1) * 1e3
        io.sync()
        S["yolo_wait"] = (pc() - t2) * 1e3
        return self.yolo_post(roi, r, pad, io, S)

    def yolo_pre(self, f, roi, S):
        t0 = pc()
        blob, _, r, pad = self.pipe._preprocess_yolo(f.image, roi)
        np.copyto(self.yo_in["host"], blob.astype(self.yo_in["dtype"]).ravel())
        t1 = pc(); S["yolo_pre"] = (t1 - t0) * 1e3
        return t1, r, pad

    def yolo_post(self, roi, r, pad, io, S):
        t3 = pc()
        dets = self.pipe._postprocess_yolo(self.YE.get_outputs(), roi, r, pad)
        S["yolo_post"] = (pc() - t3) * 1e3
        S["gpu_yolo"] = io.gpu_ms()
        return dets


# =============================================================================
#  Lanes
# =============================================================================
class Lane(threading.Thread):
    """One CPU lane: a thread pinned to its cores, with the CUDA context pushed (PyCUDA contexts are
    current per thread), its own CPU-time account, and exception capture for the main thread."""

    def __init__(self, name, cores, ctx, body):
        super().__init__(name=name, daemon=True)
        self.cores, self.ctx, self.body = cores, ctx, body
        self.affinity, self.cpu_s, self.wall_s, self.exc = None, None, None, None

    def run(self):
        self.affinity = pin_current_thread(self.cores)
        if self.ctx is not None:
            self.ctx.push()
        c0, w0 = time.thread_time(), pc()
        try:
            self.body(self)
        except BaseException as e:                          # surfaced by main()
            import traceback
            traceback.print_exc()
            self.exc = e
        finally:
            self.cpu_s, self.wall_s = time.thread_time() - c0, pc() - w0
            if self.ctx is not None:
                self.ctx.pop()

    def report(self):
        return {"cores_requested": self.cores, "affinity": self.affinity, "cpu_s": self.cpu_s,
                "wall_s": self.wall_s,
                "cpu_util_one_core": (self.cpu_s / self.wall_s) if self.wall_s else None}


def make_lane_source(FrameSource):
    class LaneSource(FrameSource):
        """FrameSource (same reader thread, same capture schedule t0 + k/F, paced only) that several lanes
        can read: each consumer has its own 'last taken' index and drop count."""

        def __init__(self, path, max_frames, start, camera_fps, consumers):
            if camera_fps <= 0:
                raise ValueError("async_roi / decoupled need a paced camera (--camera-fps > 0)")
            super().__init__(path, max_frames, start, camera_fps, inline=False)
            self.c_last = {c: start - 1 for c in consumers}
            self.c_drops = {c: 0 for c in consumers}

        def take(self, c, min_idx=None):
            """Newest frame not yet taken by consumer c (and >= min_idx). Blocks; (None, None) at the end."""
            with self.cond:
                while True:
                    f = self.latest
                    if f is not None and f.idx > self.c_last[c] and (min_idx is None or f.idx >= min_idx):
                        if min_idx is None and f.idx > self.c_last[c] + 1:
                            self.c_drops[c] += f.idx - self.c_last[c] - 1
                        self.c_last[c] = f.idx
                        return f, pc()
                    if self.reader_done:
                        return None, None
                    self.cond.wait(0.5)
    return LaneSource


# =============================================================================
#  Main
# =============================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True,
                    choices=["serial", "same", "async_roi", "decoupled", "par_lanes", "archc", "seq_noroi"],
                    help="par_lanes = Architecture A (par_orig / par schedule: YOLO(N) overlapped with "
                         "TwinLiteNet+(N+1), next iteration after N's decision) with each model's CPU work on its "
                         "own lane; archc = Architecture C (same frame to both models, no ROI)")
    ap.add_argument("--archc-workers", type=int, default=2, choices=[1, 2],
                    help="archc: 1 = one thread, v4 order (control, on --serial-cores); 2 = one pinned lane per "
                         "model (--seg-cores / --det-cores) + main lane (--main-cores)")
    ap.add_argument("--lookahead", default="blocking", choices=["blocking", "nonblocking"],
                    help="par_lanes: blocking = read frame N+1 before N is processed (as par_orig / par); "
                         "nonblocking = only if N+1 has already arrived (as dvsr_k1)")
    ap.add_argument("--backend", default="jetson", choices=["jetson", "emu", "laptop"],
                    help="emu = calibrated synthetic kernels on 8 SMs; laptop = real models (ONNX Runtime CUDA) on "
                         "an 8-SM green context (lanes_ort.py)")
    ap.add_argument("--baseline-dir", default=".", help="folder with parallel_37fps.py, trt_engine.py")
    ap.add_argument("--harness-dir", default="./dvsr_experiment", help="folder with dvsr_pipeline.py")
    ap.add_argument("--twin-engine", default="./twinlite_384x640_int8.engine")
    ap.add_argument("--yolo-engine", default="./yolov8n_int8_old.engine")
    ap.add_argument("--video", default="./road.mp4")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--camera-fps", type=float, default=30.0, help="0 = free-run (serial / same only)")
    ap.add_argument("--decision-ms", type=float, default=7.3)
    ap.add_argument("--decision-mode", default="sleep", choices=["busy", "sleep"])
    ap.add_argument("--decision-thread", action="store_true",
                    help="run the decision stand-in on its own thread/cores instead of in the det lane")
    ap.add_argument("--seg-every", type=int, default=1,
                    help="async_roi / decoupled: segment a frame only every K camera frames (1 = whenever free)")
    ap.add_argument("--det-cores", default="1,2")
    ap.add_argument("--seg-cores", default="3,4")
    ap.add_argument("--main-cores", default="0", help="main thread + decision thread")
    ap.add_argument("--serial-cores", default="1,2", help="serial arch: the one worker thread")
    ap.add_argument("--no-pin", action="store_true", help="do not pin any thread (pinning ablation)")
    ap.add_argument("--cv-threads", type=int, default=1,
                    help="cv2.setNumThreads; 1 keeps each lane's OpenCV work on its own pinned thread "
                         "(OpenCV's pool is process-wide and would cross lanes)")
    ap.add_argument("--stream-priority", default="none", choices=["none", "det_high"],
                    help="det_high: YOLOv8n on the highest-priority stream, TwinLiteNet+ on the lowest")
    ap.add_argument("--serial-noroi", action="store_true", help="cpu_lanes_dec: --arch serial runs seq_noroi")
    ap.add_argument("--out", default="./lanes_runs")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--gpu-prepost", action="store_true", help="cpu_lanes_gpu: CUDA pre/post-processing")
    ap.add_argument("--gpu-verify", type=int, default=0, help="cpu_lanes_gpu: check vs CPU path for N frames")
    ap.add_argument("--gpu-serial", action="store_true", help="cpu_lanes_gpu2: one network on the GPU at a time")
    ap.add_argument("--gc-log", action="store_true", help="cpu_lanes_gpu2: time every GC -> TAG_gc.json")
    ap.add_argument("--gc-freeze", action="store_true", help="cpu_lanes_gpu2: gc.freeze after set-up and every 2 s")
    ap.add_argument("--rss-log", action="store_true", help="cpu_lanes_gpu2: resident memory every 1 s -> TAG_rss.json")
    a = ap.parse_args(argv)
    global GPU_PREPOST, GPU_VERIFY
    GPU_PREPOST, GPU_VERIFY = bool(a.gpu_prepost), int(a.gpu_verify)
    if GPU_PREPOST:
        print(f"[cpu_lanes_gpu] GPU pre/post: ON (verify first {GPU_VERIFY} frames)", flush=True)
    global GPU_SERIAL
    GPU_SERIAL = bool(a.gpu_serial)
    if GPU_SERIAL:
        print("[cpu_lanes_gpu2] GPU serial: ON (one network on the GPU at a time)", flush=True)
    if a.gc_log or a.gc_freeze:
        _gc_t = {}
        def _gc_cb(phase, info):
            if phase == "start":
                _gc_t["t"] = time.perf_counter()
            elif "t" in _gc_t:
                t = _gc_t.pop("t")
                GC_EVENTS.append([t, (time.perf_counter() - t) * 1e3, info.get("generation"), info.get("collected")])
        gc.callbacks.append(_gc_cb)
        print("[cpu_lanes_gpu2] gc logging ON", flush=True)
    RSS = []

    if a.camera_fps <= 0 and a.arch in ("async_roi", "decoupled"):
        ap.error("async_roi / decoupled need --camera-fps > 0")
    for d in (a.baseline_dir, a.harness_dir, HERE):
        if d and os.path.abspath(d) not in [os.path.abspath(p) for p in sys.path]:
            sys.path.insert(0, d)
    ctx = None
    if a.backend == "emu":
        import lanes_emu
        lanes_emu.install()
    elif a.backend == "laptop":
        import lanes_ort
        lanes_ort.install()
    import parallel_37fps as base                      # frozen baseline, imported unchanged
    import pycuda.driver as cuda
    if a.backend == "jetson":
        import pycuda.autoinit as _ai
        ctx = _ai.context
    from dvsr_pipeline import FrameSource, GPULoadSampler, read_proc_stat, busy_wait_ms, stats, rng

    cv2.setNumThreads(a.cv_threads)
    cfg = base.PipelineConfig()
    cfg.TWIN_ENGINE, cfg.YOLO_ENGINE, cfg.VIDEO_PATH = a.twin_engine, a.yolo_engine, a.video
    cfg.SHOW_WINDOW = cfg.SAVE_VIDEO = False
    pipe = base.ParallelPipeline(cfg)
    work = Work(pipe)
    if a.gc_freeze or a.rss_log:
        if a.gc_freeze:
            gc.collect(); gc.freeze()
            print(f"[cpu_lanes_gpu2] gc.freeze after set-up: {gc.get_freeze_count()} objects", flush=True)
        _page = os.sysconf("SC_PAGE_SIZE")
        def _helper():
            k = 0
            while True:
                time.sleep(1.0); k += 1
                if a.gc_freeze and k % 2 == 0:
                    gc.freeze()
                try:
                    rss = int(open("/proc/self/statm").read().split()[1]) * _page / 2**20
                except Exception:
                    rss = -1.0
                RSS.append([time.perf_counter(), round(rss, 1), gc.get_freeze_count()])
        threading.Thread(target=_helper, daemon=True, name="gc_rss").start()

    det_cores = [] if a.no_pin else parse_cores(a.det_cores)
    seg_cores = [] if a.no_pin else parse_cores(a.seg_cores)
    main_cores = [] if a.no_pin else parse_cores(a.main_cores)
    serial_cores = [] if a.no_pin else parse_cores(a.serial_cores)
    main_aff = pin_current_thread(main_cores)

    tag = a.tag or (f"lanes_{a.arch}{'_' + a.lookahead if a.arch == 'par_lanes' else ''}"
                    f"{'_w%d' % a.archc_workers if a.arch == 'archc' else ''}"
                    f"{'_K%d' % a.seg_every if a.seg_every > 1 else ''}"
                    f"_cam{a.camera_fps:g}{'_nopin' if a.no_pin else ''}"
                    f"{'_prio' if a.stream_priority != 'none' else ''}{'_dthr' if a.decision_thread else ''}"
                    f"_{a.backend}")
    os.makedirs(a.out, exist_ok=True)

    multi = a.arch in ("async_roi", "decoupled")
    src = (make_lane_source(FrameSource)(a.video, a.max_frames, a.start, a.camera_fps, ("det", "seg"))
           if multi else FrameSource(a.video, a.max_frames, a.start, a.camera_fps, False))

    log, seglog = [], []
    lock = threading.Lock()
    latest_mask = {"m": None}
    t_prev = [None]
    dq = queue.Queue() if a.decision_thread else None
    prio = a.stream_priority != "none"

    def decide(rec, t_out, f):
        t0 = pc()
        busy_wait_ms(a.decision_ms, a.decision_mode)
        t_done = pc()
        rec["decision_ms"] = (t_done - t0) * 1e3
        rec["decision_start_delay_ms"] = (t0 - t_out) * 1e3
        rec["c2d_ms"] = (t_done - f.t_cap) * 1e3

    def emit(f, t_take, t_start, dets, S, mask, roi):
        """Detection output for frame f (called by the det lane / serial thread)."""
        t_out = pc()
        rec = {"idx": f.idx, "latency_ms": (t_out - f.t_cap) * 1e3,
               "queue_ms": ((t_take or t_start) - f.t_cap) * 1e3,
               "proc_ms": (t_out - t_start) * 1e3,
               "period_ms": None if t_prev[0] is None else (t_out - t_prev[0]) * 1e3,
               "mask_idx": None if mask is None else mask["idx"],
               "age": None if mask is None else f.idx - mask["idx"],
               "mask_age_ms": None if mask is None else (t_out - mask["t_cap"]) * 1e3,
               "roi": list(roi), "stages": S, "n": len(dets),
               "dets": [[d["x1"], d["y1"], d["x2"], d["y2"], d["confidence"], d["class_id"]] for d in dets],
               "t_out": t_out}
        t_prev[0] = t_out
        log.append(rec)
        if dq is not None:
            dq.put((rec, t_out, f))
        else:
            decide(rec, t_out, f)
        if not a.quiet and len(log) % 100 == 0:
            L = log[-100:]
            print(f"  [{f.idx:5d}] latency {np.mean([r['latency_ms'] for r in L]):6.2f} ms  "
                  f"age {rec['age']}  dets {len(dets)}", flush=True)

    # ---------------------------------------------------------------- lane bodies
    def body_serial(lane):
        tio = EngineIO(work.TE, cuda, "low" if prio else None)
        yio = EngineIO(work.YE, cuda, "high" if prio else None)
        while True:
            f = src.get_next()
            if f is None:
                break
            t_start, S = pc(), {}
            with rng("seg"):
                m = work.segment(f, tio, S)
            with rng("det"):
                dets = work.detect(f, m["roi"], yio, S)
            emit(f, f.t_take, t_start, dets, S, m, m["roi"])

    handoff = queue.Queue(maxsize=1)

    def body_seg_same(lane):
        tio = EngineIO(work.TE, cuda, "low" if prio else None)
        while True:
            f = src.get_next()
            if f is None:
                break
            t_start, S = pc(), {}
            with rng("seg"):
                m = work.segment(f, tio, S)
            t_put = pc()
            handoff.put((f, f.t_take, t_start, m, S))       # blocks while the det lane is busy
            S["handoff_block"] = (pc() - t_put) * 1e3
            seglog.append({"idx": f.idx, "seg_latency_ms": (m["t_done"] - f.t_cap) * 1e3})
        handoff.put(None)

    def body_det_same(lane):
        yio = EngineIO(work.YE, cuda, "high" if prio else None)
        while True:
            item = handoff.get()
            if item is None:
                break
            f, t_take, t_start, m, S = item
            S = dict(S)
            S["handoff_wait"] = (pc() - m["t_done"]) * 1e3
            with rng("det"):
                dets = work.detect(f, m["roi"], yio, S)
            emit(f, t_take, t_start, dets, S, m, m["roi"])

    def body_seg_async(lane):
        tio = EngineIO(work.TE, cuda, "low" if prio else None)
        last = None
        while True:
            f, t_take = src.take("seg", None if last is None or a.seg_every <= 1 else last + a.seg_every)
            if f is None:
                break
            S = {}
            with rng("seg"):
                m = work.segment(f, tio, S)
            with lock:
                latest_mask["m"] = m
            last = f.idx
            seglog.append({"idx": f.idx, "seg_latency_ms": (m["t_done"] - f.t_cap) * 1e3,
                           "queue_ms": (t_take - f.t_cap) * 1e3, "stages": S})

    def body_det_async(lane):
        yio = EngineIO(work.YE, cuda, "high" if prio else None)
        while True:
            f, t_take = src.take("det")
            if f is None:
                break
            t_start, S = pc(), {}
            with lock:
                m = latest_mask["m"]
            H, W = f.image.shape[:2]
            roi = (0, 0, W, H) if (a.arch == "decoupled" or m is None) else m["roi"]
            with rng("det"):
                dets = work.detect(f, roi, yio, S)
            emit(f, t_take, t_start, dets, S, m, roi)

    # ---------------- par_lanes: Architecture A, CPU work split by model ----------------
    twin_q, yolo_q, done_q = queue.Queue(), queue.Queue(), queue.Queue()
    masks, mask_cv = {}, threading.Condition()

    def body_twin_par(lane):
        """TwinLiteNet+ lane: pre -> launch -> wait -> masks -> ROI for each frame it is given (frame N+1
        arrives here while the YOLO lane works on frame N, so the two networks overlap on the GPU)."""
        tio = EngineIO(work.TE, cuda, "low" if prio else None)
        while True:
            f = twin_q.get()
            if f is None:
                break
            S = {}
            with rng("seg"):
                m = work.segment(f, tio, S)
            m["S"] = S
            with mask_cv:
                masks[f.idx] = m
                mask_cv.notify_all()
            seglog.append({"idx": f.idx, "seg_latency_ms": (m["t_done"] - f.t_cap) * 1e3, "stages": S})

    def body_yolo_par(lane):
        """YOLOv8n lane: waits for ROI(N) (same-frame ROI, as par_orig), then pre -> launch -> wait -> decode ->
        output -> decision, then tells the main loop that frame N is finished."""
        yio = EngineIO(work.YE, cuda, "high" if prio else None)
        while True:
            item = yolo_q.get()
            if item is None:
                break
            f, t_take, t_start, wait_next = item
            t0 = pc()
            with mask_cv:
                while f.idx not in masks:
                    mask_cv.wait()
                m = masks.pop(f.idx)
            S = {"wait_next": wait_next, "wait_mask": (pc() - t0) * 1e3}
            S.update({k: v for k, v in m["S"].items()})         # TwinLiteNet+ stages of this frame (seg lane)
            with rng("det"):
                dets = work.detect(f, m["roi"], yio, S)
            emit(f, t_take, t_start, dets, S, m, m["roi"])
            done_q.put(f.idx)

    def control_par():
        """Main loop of Architecture A. Blocking look-ahead exactly as par_orig / par: frame N+1 is read before
        frame N is processed; the next iteration starts after frame N's output and decision."""
        cur = src.get_next()
        if cur is None:
            return
        twin_q.put(cur)
        while cur is not None:
            t_start = pc()
            if a.lookahead == "blocking":
                with rng("wait_next"):
                    nxt = src.get_next()
            else:
                nxt = src.try_get_next()
            wait_next = (pc() - t_start) * 1e3
            if nxt is not None:
                twin_q.put(nxt)                              # TwinLiteNet+(N+1) starts now, overlapping YOLO(N)
            yolo_q.put((cur, cur.t_take, t_start, wait_next))
            done_q.get(timeout=60)                           # frame N output + decision finished
            if nxt is None:                                  # non-blocking and N+1 had not arrived
                nxt = src.get_next()
                if nxt is not None:
                    twin_q.put(nxt)
            cur = nxt
        twin_q.put(None)
        yolo_q.put(None)

    # ---------------- archc: Architecture C, same frame to both models, no ROI ----------------
    def body_archc_w1(lane):
        """One thread, archC_sameframe_v4 order: pre T, pre Y (full frame), launch T, launch Y, then post-process
        whichever model finishes first, then the other; release when both are done."""
        tio = EngineIO(work.TE, cuda, "low" if prio else None)
        yio = EngineIO(work.YE, cuda, "high" if prio else None)
        while True:
            f = src.get_next()
            if f is None:
                break
            t_start, S = pc(), {}
            H, W = f.image.shape[:2]
            full = (0, 0, W, H)
            with rng("pre"):
                work.twin_pre(f, S)
                _, r, pad = work.yolo_pre(f, full, S)
            t1 = pc()
            with rng("launch"):
                tio.enqueue(f.idx)
                yio.enqueue(f.idx)
            t2 = pc(); S["launch"] = (t2 - t1) * 1e3
            m = dets = None
            pending = ["twin", "yolo"]
            while pending:
                ready = [k for k in pending if (tio if k == "twin" else yio).done()]
                if not ready:
                    time.sleep(0.0001)
                    continue
                k = ready[0]                                  # launch order when both are done (or no query)
                if k == "twin":
                    with rng("seg"):
                        tio.sync()
                        m = work.twin_post(f, tio, S, with_roi=False)
                    S["mask_ready_ms"] = (pc() - t_start) * 1e3
                else:
                    with rng("det"):
                        yio.sync()
                        dets = work.yolo_post(full, r, pad, yio, S)
                    S["det_ready_ms"] = (pc() - t_start) * 1e3
                S.setdefault("first_done", 0 if k == "twin" else 1)
                pending.remove(k)
            S["collect"] = (pc() - t2) * 1e3
            m = work.segment(f, Done(m), S, with_roi=False)       # cpu_lanes_dec: hook point, no work
            dets = work.detect(f, full, Done(dets), S)
            emit(f, f.t_take, t_start, dets, S, m, full)

    # ---------------- seq_noroi (added 27 Nov, lanes_pipeline_v2 only): plain sequential, no ROI, no overlap -------
    def body_seq_noroi(lane):
        """One thread, one frame at a time, strictly sequential and without ROI: TwinLiteNet+ pre -> launch ->
        WAIT -> masks (no ROI), then YOLOv8n on the FULL frame pre -> launch -> WAIT -> decode. The second network
        is launched only after the first has finished on the GPU, so there is neither CPU nor GPU overlap.
        Same camera, emit() and logs as archc_w1 / archc_w2: the no-overlap baseline for them."""
        tio = EngineIO(work.TE, cuda, None)
        yio = EngineIO(work.YE, cuda, None)
        while True:
            f = src.get_next()
            if f is None:
                break
            t_start, S = pc(), {}
            H, W = f.image.shape[:2]
            full = (0, 0, W, H)
            with rng("seg"):
                m = work.segment(f, tio, S, with_roi=False)
            S["mask_ready_ms"] = (pc() - t_start) * 1e3
            with rng("det"):
                dets = work.detect(f, full, yio, S)
            S["det_ready_ms"] = (pc() - t_start) * 1e3
            S.setdefault("first_done", 0)
            emit(f, f.t_take, t_start, dets, S, m, full)

    archc_tq, archc_yq, archc_rq = queue.Queue(), queue.Queue(), queue.Queue()

    def body_archc_twin(lane):
        tio = EngineIO(work.TE, cuda, "low" if prio else None)
        while True:
            item = archc_tq.get()
            if item is None:
                break
            f, t_start = item
            S = {}
            with rng("seg"):
                m = work.segment(f, tio, S, with_roi=False)
            S["mask_ready_ms"] = (pc() - t_start) * 1e3
            archc_rq.put(("twin", m, S))

    def body_archc_yolo(lane):
        yio = EngineIO(work.YE, cuda, "high" if prio else None)
        while True:
            item = archc_yq.get()
            if item is None:
                break
            f, t_start = item
            S = {}
            H, W = f.image.shape[:2]
            with rng("det"):
                dets = work.detect(f, (0, 0, W, H), yio, S)
            S["det_ready_ms"] = (pc() - t_start) * 1e3
            archc_rq.put(("yolo", dets, S))

    def control_archc():
        """Main lane: frame N to both model lanes at the same moment, release N when both are back, decision,
        then the next (newest) frame - the archC_sameframe_v4 frame loop."""
        while True:
            f = src.get_next()
            if f is None:
                break
            t_start = pc()
            archc_tq.put((f, t_start))
            archc_yq.put((f, t_start))
            got, S = {}, {}
            while len(got) < 2:
                k, val, s = archc_rq.get(timeout=60)
                got[k] = val
                S.update(s)
                S.setdefault("first_done", 0 if k == "twin" else 1)
            H, W = f.image.shape[:2]
            emit(f, f.t_take, t_start, got["yolo"], S, got["twin"], (0, 0, W, H))
        archc_tq.put(None)
        archc_yq.put(None)

    def body_decision(lane):
        while True:
            item = dq.get()
            if item is None:
                break
            decide(*item)

    # ---------------------------------------------------------------- run
    lanes = []
    if a.arch == "serial" and a.serial_noroi:
        lanes.append(Lane("seq_noroi", serial_cores, ctx, body_seq_noroi))
    elif a.arch == "serial":
        lanes.append(Lane("serial", serial_cores, ctx, body_serial))
    elif a.arch == "same":
        lanes += [Lane("seg", seg_cores, ctx, body_seg_same), Lane("det", det_cores, ctx, body_det_same)]
    elif a.arch == "par_lanes":
        lanes += [Lane("seg", seg_cores, ctx, body_twin_par), Lane("det", det_cores, ctx, body_yolo_par),
                  Lane("main", main_cores, ctx, lambda ln: control_par())]
    elif a.arch == "seq_noroi":
        lanes.append(Lane("seq_noroi", serial_cores, ctx, body_seq_noroi))
    elif a.arch == "archc" and a.archc_workers == 1:
        lanes.append(Lane("archc_w1", serial_cores, ctx, body_archc_w1))
    elif a.arch == "archc":
        lanes += [Lane("seg", seg_cores, ctx, body_archc_twin), Lane("det", det_cores, ctx, body_archc_yolo),
                  Lane("main", main_cores, ctx, lambda ln: control_archc())]
    else:
        lanes += [Lane("seg", seg_cores, ctx, body_seg_async), Lane("det", det_cores, ctx, body_det_async)]
    dlane = Lane("decision", main_cores, None, body_decision) if dq is not None else None

    gpu = GPULoadSampler()
    cpu0 = read_proc_stat()
    src.start()
    gpu.start()
    t_wall0 = pc()
    if dlane:
        dlane.start()
    for ln in lanes:
        ln.start()
    for ln in lanes:
        ln.join()
    if dlane:
        dq.put(None)
        dlane.join()
    wall = pc() - t_wall0
    gpu_load, gpu_path = gpu.stop()
    cpu1 = read_proc_stat()
    errs = [ln for ln in lanes + ([dlane] if dlane else []) if ln.exc]
    if errs:
        raise RuntimeError(f"lane(s) failed: {[ln.name for ln in errs]}") from errs[0].exc
    cpu_util = None
    if cpu0 and cpu1 and cpu1[0] > cpu0[0]:
        cpu_util = 100.0 * (1 - (cpu1[1] - cpu0[1]) / (cpu1[0] - cpu0[0]))

    L = log[a.warmup:] if len(log) > a.warmup else log
    span = (L[-1]["t_out"] - L[0]["t_out"]) if len(L) > 1 else None
    keys = sorted({k for r in L for k in r["stages"]})
    if multi:
        det_drops, seg_drops = src.c_drops["det"], src.c_drops["seg"]
    else:
        det_drops, seg_drops = src.drops, None
    n_in = (L[-1]["idx"] - L[0]["idx"] + 1) if len(L) > 1 else None
    seg_in = [s for s in seglog if L and s["idx"] >= L[0]["idx"]]
    summ = {
        "tag": tag, "arch": a.arch, "backend": a.backend, "args": vars(a),
        "frames_out": len(log), "frames_in_stats": len(L), "wall_s": wall,
        "drops_camera_consumer": det_drops, "drops_seg_consumer": seg_drops,
        "drop_pct_in_stats": (100.0 * (1 - len(L) / n_in)) if n_in else None,
        "det_per_s": (len(L) - 1) / span if span else None,
        "seg_per_s": (len(seg_in) / span) if span else None,
        "latency_ms": stats(r["latency_ms"] for r in L), "c2d_ms": stats(r.get("c2d_ms") for r in L),
        "proc_ms": stats(r["proc_ms"] for r in L), "queue_ms": stats(r["queue_ms"] for r in L),
        "period_ms": stats(r["period_ms"] for r in L),
        "decision_start_delay_ms": stats(r.get("decision_start_delay_ms") for r in L),
        "age_frames": stats(r["age"] for r in L), "mask_age_ms": stats(r["mask_age_ms"] for r in L),
        "seg_latency_ms": stats(s["seg_latency_ms"] for s in seg_in),
        "stages": {k: stats(r["stages"].get(k) for r in L) for k in keys},
        "lanes": {ln.name: ln.report() for ln in lanes + ([dlane] if dlane else [])},
        "main_thread_affinity": main_aff, "cv_threads": a.cv_threads,
        "cpu_util_all_cores_pct": cpu_util, "gpu_load_sysfs_pct": gpu_load, "gpu_load_path": gpu_path,
        "stream_priority": a.stream_priority,
    }
    for r in log:
        r.pop("t_out", None)
    with open(os.path.join(a.out, f"{tag}_log.json"), "w") as fh:
        json.dump(log, fh)
    with open(os.path.join(a.out, f"{tag}_seglog.json"), "w") as fh:
        json.dump(seglog, fh)
    with open(os.path.join(a.out, f"{tag}_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    if a.gc_log or a.gc_freeze:
        with open(os.path.join(a.out, f"{tag}_gc.json"), "w") as fh:
            json.dump(GC_EVENTS, fh)
        big = sorted(GC_EVENTS, key=lambda e: -e[1])[:5]
        print(f"[cpu_lanes_gpu2] {len(GC_EVENTS)} gc collections; longest: "
              + ", ".join(f"gen{g} {d:.1f} ms" for _, d, g, _ in big), flush=True)
    if a.gc_freeze or a.rss_log:
        with open(os.path.join(a.out, f"{tag}_rss.json"), "w") as fh:
            json.dump(RSS, fh)
        if RSS:
            print(f"[cpu_lanes_gpu2] RSS {RSS[0][1]} -> {RSS[-1][1]} MB (max {max(r[1] for r in RSS)})", flush=True)

    def fmt(s):
        return "-" if not s else f"{s['mean']:7.2f} {s['p50']:7.2f} {s['p95']:7.2f} {s['p99']:7.2f} {s['max']:7.2f}"
    print("\n" + "=" * 86)
    print(f"  {tag}: {len(L)} outputs in stats (warm-up {a.warmup}), camera drops {det_drops} "
          f"({summ['drop_pct_in_stats'] and round(summ['drop_pct_in_stats'], 1)} % in stats)")
    print(f"  {'metric':24s}{'mean':>8s}{'p50':>8s}{'p95':>8s}{'p99':>8s}{'max':>8s}")
    for k in ("latency_ms", "c2d_ms", "queue_ms", "proc_ms", "age_frames", "mask_age_ms", "seg_latency_ms"):
        print(f"  {k:24s}{fmt(summ[k])}")
    for k in keys:
        print(f"    {k:22s}{fmt(summ['stages'][k])}")
    print(f"  det/s {summ['det_per_s'] and round(summ['det_per_s'], 2)}   seg/s "
          f"{summ['seg_per_s'] and round(summ['seg_per_s'], 2)}   CPU all cores {cpu_util and round(cpu_util, 1)} %  "
          f"GPU sysfs {gpu_load}")
    for n, r in summ["lanes"].items():
        print(f"  lane {n:9s} cores {r['affinity']}  cpu {r['cpu_s'] and round(r['cpu_s'], 2)} s / wall "
              f"{r['wall_s'] and round(r['wall_s'], 2)} s = {r['cpu_util_one_core'] and round(r['cpu_util_one_core'], 2)} core")
    print(f"  logs: {os.path.join(a.out, tag)}_log.json / _seglog.json / _summary.json")
    print("=" * 86)
    return summ


if __name__ == "__main__":
    main()
