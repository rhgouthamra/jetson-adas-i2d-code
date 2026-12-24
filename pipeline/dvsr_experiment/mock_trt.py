"""
Laptop-only stand-ins for PyCUDA and TensorRT, so that dvsr_pipeline.py can be
tested end to end without a Jetson.

    install(twin="recorded" | "torch")   # call BEFORE importing parallel_37fps

What is mocked, and how faithfully
----------------------------------
* pycuda.driver: Stream, Event, pagelocked_empty, mem_alloc, memcpy_*_async.
  Copies are real numpy copies between separate "host" and "device" arrays, so
  a wrong copy order in the pipeline produces wrong results here too.
  Streams are synchronous: every enqueue finishes before it returns.
  TIMINGS ARE THEREFORE MEANINGLESS. This backend checks logic and outputs only.
* TRTEngine (the class from trt_engine.py), same attributes and methods:
  inputs/outputs dicts with "host", "device", "shape", "dtype"; context with
  execute_async_v3(); infer(), infer_async(), sync(), get_outputs().
* TwinLiteNet+ engine:
    "recorded": returns the masks the Jetson itself produced for that frame
                (recorded_data/, made by parallel_37fps.py through TRT INT8).
                The frame index is read from engine.tag, which the pipeline sets
                before each enqueue. Logits are +1/-1, so argmax == mask.
    "torch":    the real network (twww/weights/medium.pth) on the CPU.
* YOLOv8n engine: the real yolov8n.onnx through onnxruntime (FP32, not INT8).
"""
import os
import sys
import types
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REC_DIR = os.environ.get(
    "DVSR_RECORDED",
    "D:/Final_year/sequential_pipeline/recorded_data_test/recorded_data")
REC_CACHE = os.environ.get(
    "DVSR_REC_CACHE",
    os.path.join(os.environ.get("TEMP", "."), "dvsr_rec_cache"))
YOLO_ONNX = os.environ.get(
    "DVSR_YOLO_ONNX",
    "D:/Final_year/sequential_pipeline_extracted/sequential_pipeline/yolov8n.onnx")
SIM_DIR = "D:/Final_year/sequential_pipeline"

_TWIN_MODE = "recorded"


# --------------------------------------------------------------------------
#  pycuda.driver stand-in
# --------------------------------------------------------------------------
class _Stream:
    def __init__(self, flags=0):
        self.handle = 0

    def synchronize(self):
        pass


class _Event:
    def __init__(self, flags=0):
        self.t = None

    def record(self, stream=None):
        self.t = time.perf_counter()
        return self

    def synchronize(self):
        return self

    def query(self):
        return True

    def time_till(self, other):
        return (other.t - self.t) * 1000.0


def _memcpy(dst, src, stream=None):
    np.copyto(dst.reshape(-1), np.asarray(src).reshape(-1))


def _make_cuda_module():
    m = types.ModuleType("pycuda.driver")
    m.Stream = _Stream
    m.Event = _Event
    m.pagelocked_empty = lambda n, dtype: np.empty(n, dtype)
    m.mem_alloc = lambda nbytes: np.empty(nbytes, np.uint8)
    m.memcpy_htod_async = _memcpy
    m.memcpy_dtoh_async = _memcpy
    m.memcpy_htod = _memcpy
    m.memcpy_dtoh = _memcpy
    m.MOCK = True
    return m


# --------------------------------------------------------------------------
#  Models
# --------------------------------------------------------------------------
class _RecordedTwin:
    """Jetson-recorded masks as +/-1 logits (argmax == recorded mask)."""

    def __init__(self):
        import cv2
        self.cv2 = cv2
        self.da = self.ll = None
        da_p = os.path.join(REC_CACHE, "DA.npy")
        if os.path.exists(da_p):
            self.da = np.load(da_p, mmap_mode="r")
            self.ll = np.load(os.path.join(REC_CACHE, "LL.npy"), mmap_mode="r")

    def _mask(self, kind, idx):
        if self.da is not None:
            arr = self.da if kind == "da" else self.ll
            return np.unpackbits(arr[idx], axis=-1)[:, :640].astype(bool)
        p = os.path.join(REC_DIR, f"{kind}_mask_{idx:04d}.png")
        return self.cv2.imread(p, 0) > 127

    def __call__(self, x, idx):
        out = {}
        for kind in ("da", "ll"):
            m = self._mask(kind, idx)
            t = np.zeros((1, 2, 384, 640), np.float32)
            t[0, 1] = np.where(m, 1.0, -1.0)
            out[kind] = t
        return out


class _TorchTwin:
    def __init__(self):
        if SIM_DIR not in sys.path:
            sys.path.insert(0, SIM_DIR)
        from sim.models_real import TwinLiteSegmenter
        seg = TwinLiteSegmenter(device="cpu")
        self.model, self.torch = seg.model, seg.torch

    def __call__(self, x, idx):
        with self.torch.no_grad():
            d, l = self.model(self.torch.from_numpy(np.ascontiguousarray(x)))
        return {"da": d.numpy().astype(np.float32), "ll": l.numpy().astype(np.float32)}


class _OnnxYolo:
    def __init__(self, path=YOLO_ONNX):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        self.s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.inp = self.s.get_inputs()[0].name
        self.shape = tuple(self.s.get_inputs()[0].shape)

    def __call__(self, x, idx):
        return {"output0": self.s.run(None, {self.inp: x})[0].astype(np.float32)}


# --------------------------------------------------------------------------
#  TRTEngine stand-in
# --------------------------------------------------------------------------
class _Context:
    def __init__(self, eng):
        self.eng = eng

    def execute_async_v3(self, stream_handle=0):
        e = self.eng
        (iname, iinfo), = e.inputs.items()
        x = iinfo["device"].reshape(iinfo["shape"])
        outs = e.model(x, getattr(e, "tag", 0))
        for name, info in e.outputs.items():
            np.copyto(info["device"].reshape(info["shape"]), outs[name])
        e.n_exec += 1
        return True

    def set_tensor_address(self, *a):
        pass


class MockTRTEngine:
    _models = {}

    def __init__(self, engine_path, cuda_stream):
        self.stream = cuda_stream
        self.engine_path = engine_path
        self.n_exec = 0
        self.tag = 0
        is_twin = "twin" in os.path.basename(engine_path).lower()
        if is_twin:
            key = "twin_" + _TWIN_MODE
            if key not in self._models:
                self._models[key] = _RecordedTwin() if _TWIN_MODE == "recorded" else _TorchTwin()
            self.model = self._models[key]
            ins = {"input": (1, 3, 384, 640)}
            outs = {"da": (1, 2, 384, 640), "ll": (1, 2, 384, 640)}
        else:
            if "yolo" not in self._models:
                self._models["yolo"] = _OnnxYolo()
            self.model = self._models["yolo"]
            ins = {"images": (1, 3, 640, 640)}
            outs = {"output0": (1, 84, 8400)}
        self.inputs, self.outputs = {}, {}
        for d, spec in ((self.inputs, ins), (self.outputs, outs)):
            for name, shape in spec.items():
                n = int(np.prod(shape))
                d[name] = {"name": name, "shape": shape, "dtype": np.float32,
                           "host": np.empty(n, np.float32), "device": np.zeros(n, np.float32),
                           "nbytes": n * 4}
        self.context = _Context(self)
        print(f"[mock] engine {os.path.basename(engine_path)} -> "
              f"{'TwinLiteNet+ ' + _TWIN_MODE if is_twin else 'YOLOv8n onnxruntime'}")

    # identical behaviour to trt_engine.TRTEngine
    def infer(self, input_dict):
        self.infer_async(input_dict)
        self.sync()
        return self.get_outputs()

    def infer_async(self, input_dict):
        for name, data in input_dict.items():
            info = self.inputs[name]
            np.copyto(info["host"], data.astype(info["dtype"]).ravel())
            _memcpy(info["device"], info["host"])
        self.context.execute_async_v3(0)
        for info in self.outputs.values():
            _memcpy(info["host"], info["device"])

    def sync(self):
        self.stream.synchronize()

    def get_outputs(self):
        return {n: i["host"].reshape(i["shape"]).copy() for n, i in self.outputs.items()}

    def get_input_name(self):
        return list(self.inputs.keys())[0]

    def get_input_shape(self):
        return list(self.inputs.values())[0]["shape"]

    def get_output_names(self):
        return list(self.outputs.keys())


def install(twin="recorded"):
    """Register the fake pycuda / tensorrt / trt_engine modules."""
    global _TWIN_MODE
    _TWIN_MODE = twin
    cuda = _make_cuda_module()
    pkg = types.ModuleType("pycuda")
    pkg.driver = cuda
    sys.modules["pycuda"] = pkg
    sys.modules["pycuda.driver"] = cuda
    sys.modules["pycuda.autoinit"] = types.ModuleType("pycuda.autoinit")
    sys.modules.setdefault("tensorrt", types.ModuleType("tensorrt"))
    te = types.ModuleType("trt_engine")
    te.TRTEngine = MockTRTEngine
    sys.modules["trt_engine"] = te
    return cuda
