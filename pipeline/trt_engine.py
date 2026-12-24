"""
TensorRT Engine Wrapper — Jetson Orin Nano
==========================================
- Dynamic I/O tensor discovery (no hardcoded binding names)
- Pinned (page-locked) host memory for DMA transfers
- CUDA stream-based async execution
- Compatible with TensorRT 8.5+ (JetPack 5.x)

Part of: Heterogeneous Edge-ADAS Pipeline
Authors: Chenchupalli Ravi Shankar, Pedapenki Rohith Pranay, R Hemathri Goutham Raj
Mentor:  Dr. Ramanathan R
"""

import tensorrt as trt
import pycuda.driver as cuda
import numpy as np

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class TRTEngine:
    """
    Wraps a serialized TensorRT engine with pre-allocated pinned memory
    I/O buffers and single-stream execution.

    Usage:
        stream = cuda.Stream()
        engine = TRTEngine("model.engine", stream)

        input_name = engine.get_input_name()
        results = engine.infer({input_name: preprocessed_numpy_array})
    """

    def __init__(self, engine_path, cuda_stream):
        """
        Load a TensorRT engine and allocate all I/O buffers.

        Args:
            engine_path:  Path to the serialized .engine file.
            cuda_stream:  pycuda.driver.Stream for async execution.
        """
        self.stream = cuda_stream
        self.engine_path = engine_path

        # ---- Deserialize engine from disk ----
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine = runtime.deserialize_cuda_engine(f.read())

        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize engine: {engine_path}")

        self.context = self.engine.create_execution_context()

        # ---- Discover I/O tensors dynamically ----
        # This avoids hardcoding names like "input", "da_seg", "ll_seg"
        # which may differ depending on the ONNX export.
        self.inputs = {}
        self.outputs = {}

        num_tensors = self.engine.num_io_tensors

        for i in range(num_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))

            # Handle dynamic shapes (dimensions marked as -1)
            if -1 in shape:
                shape = self.context.get_tensor_shape(name)

            volume = int(np.prod(shape))
            nbytes = volume * np.dtype(dtype).itemsize

            # ---- Allocate pinned (page-locked) host memory ----
            # cudaHostAlloc equivalent in PyCUDA.
            # Pinned memory prevents Linux from moving the buffer (no page faults).
            # GPU can access it directly via DMA (zero-copy path).
            host_mem = cuda.pagelocked_empty(volume, dtype)

            # ---- Allocate device (GPU) memory ----
            device_mem = cuda.mem_alloc(nbytes)

            info = {
                "name": name,
                "shape": tuple(int(s) for s in shape),
                "dtype": dtype,
                "host": host_mem,
                "device": device_mem,
                "nbytes": nbytes,
            }

            # Classify as input or output
            mode = self.engine.get_tensor_mode(name)
            if mode == trt.TensorIOMode.INPUT:
                self.inputs[name] = info
            else:
                self.outputs[name] = info

            # Register tensor address with the execution context
            self.context.set_tensor_address(name, int(device_mem))

        # ---- Print engine summary ----
        print(f"\n{'='*60}")
        print(f"  Engine: {engine_path}")
        print(f"{'='*60}")
        for name, info in self.inputs.items():
            print(f"  INPUT  '{name}': shape={info['shape']}, "
                  f"dtype={np.dtype(info['dtype']).name}")
        for name, info in self.outputs.items():
            print(f"  OUTPUT '{name}': shape={info['shape']}, "
                  f"dtype={np.dtype(info['dtype']).name}")
        print(f"{'='*60}\n")

    def infer(self, input_dict):
        """
        Run inference on a single CUDA stream (synchronous return).

        Execution order (all on self.stream):
          1. Copy input numpy arrays → pinned host memory
          2. Async Host-to-Device transfer (cudaMemcpyAsync H2D)
          3. Async kernel execution (execute_async_v3)
          4. Async Device-to-Host transfer (cudaMemcpyAsync D2H)
          5. Stream synchronize (block until all ops complete)

        Args:
            input_dict: dict mapping input tensor name → numpy array.
                        The array shape must match the engine's input shape.

        Returns:
            dict mapping output tensor name → numpy array (deep-copied from
            pinned memory, safe to use after this call returns).
        """
        # ---- Step 1–2: Host → Device ----
        for name, data in input_dict.items():
            info = self.inputs[name]
            np.copyto(info["host"], data.astype(info["dtype"]).ravel())
            cuda.memcpy_htod_async(info["device"], info["host"], self.stream)

        # ---- Step 3: Execute inference ----
        self.context.execute_async_v3(stream_handle=self.stream.handle)

        # ---- Step 4: Device → Host ----
        for name, info in self.outputs.items():
            cuda.memcpy_dtoh_async(info["host"], info["device"], self.stream)

        # ---- Step 5: Synchronize ----
        self.stream.synchronize()

        # ---- Return deep-copied results ----
        results = {}
        for name, info in self.outputs.items():
            results[name] = info["host"].reshape(info["shape"]).copy()

        return results

    # ----------------------------------------------------------------
    #  ASYNCHRONOUS INFERENCE (non-blocking)
    # ----------------------------------------------------------------
    def infer_async(self, input_dict):
        """
        Enqueue inference without synchronising. Returns immediately.

        Args:
            input_dict: dict mapping input tensor name → numpy array.

        Note:
            Call sync() later to wait for completion, then get_outputs().
        """
        for name, data in input_dict.items():
            info = self.inputs[name]
            np.copyto(info["host"], data.astype(info["dtype"]).ravel())
            cuda.memcpy_htod_async(info["device"], info["host"], self.stream)

        self.context.execute_async_v3(stream_handle=self.stream.handle)

        for info in self.outputs.values():
            cuda.memcpy_dtoh_async(info["host"], info["device"], self.stream)

        # Do NOT synchronize here.

    def sync(self):
        """Wait for the stream to finish."""
        self.stream.synchronize()

    def get_outputs(self):
        """
        Retrieve results after sync() has been called.

        Returns:
            dict mapping output tensor name → numpy array.
        """
        results = {}
        for name, info in self.outputs.items():
            results[name] = info["host"].reshape(info["shape"]).copy()
        return results

    # ---- Convenience Methods ----

    def get_input_name(self):
        """Return the name of the first (usually only) input tensor."""
        return list(self.inputs.keys())[0]

    def get_input_shape(self):
        """Return the shape of the first input tensor."""
        return list(self.inputs.values())[0]["shape"]

    def get_output_names(self):
        """Return a list of all output tensor names."""
        return list(self.outputs.keys())

    def __del__(self):
        """Free GPU memory on destruction."""
        for info in list(getattr(self, 'inputs', {}).values()) + \
                     list(getattr(self, 'outputs', {}).values()):
            if "device" in info:
                try:
                    info["device"].free()
                except Exception:
                    pass
