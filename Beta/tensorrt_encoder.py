"""One fixed-shape Turbo encoder, compiled on the local GPU. CT2 still owns generation."""
import ctypes as ct
import hashlib
import os
import time

import ctranslate2
import numpy as np
import tensorrt_bindings as trt

from .assets import sha
from server.paths import data_dir


def compile_plan(path, log, notify):
    notify("Building the TensorRT encoder for this GPU. The first run can take several minutes.")
    builder = trt.Builder(log)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, log)
    if not parser.parse_from_file(str(path)):
        raise RuntimeError(str(parser.get_error(0)) if parser.num_errors else "TensorRT could not parse Turbo.")
    network.get_input(0).shape = (1, 128, 3000)
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = 2
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 3 * 2**30)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT could not build the Turbo encoder on this GPU.")
    return bytes(plan)


def cache_key(path):
    import pynvml as nv
    nv.nvmlInit()
    try:
        gpu = nv.nvmlDeviceGetHandleByIndex(0)
        name = nv.nvmlDeviceGetUUID(gpu)
        driver = nv.nvmlSystemGetDriverVersion()
    finally:
        nv.nvmlShutdown()
    key = f"encoder-v1/{name}/{driver}/{trt.__version__}/{sha(path)}"
    return hashlib.sha256(key.encode()).hexdigest()


def checked(status):
    if status:
        raise RuntimeError(f"CUDA runtime error {status} while running TensorRT")


class Encoder:
    def __init__(self, path, notify):
        self.log = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.log)
        # Never deserialize a plan from the model download, the interviews or the application folder.
        folder = data_dir() / "compiled"
        folder.mkdir(parents=True, exist_ok=True)
        cache = folder / (cache_key(path) + ".plan")
        checksum = cache.with_suffix(".sha256")
        self.engine = None
        if cache.is_file() and checksum.is_file() and sha(cache) == checksum.read_text():
            notify("Loading the local TensorRT encoder")
            self.engine = self.runtime.deserialize_cuda_engine(cache.read_bytes())
        if self.engine is None:
            plan = compile_plan(path, self.log, notify)
            self.engine = self.runtime.deserialize_cuda_engine(plan)
            if self.engine is None:
                raise RuntimeError("TensorRT could not load its compiled encoder.")
            tmp = cache.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(plan)
            tmp.replace(cache)
            checksum.write_text(hashlib.sha256(plan).hexdigest())
        self.context = self.engine.create_execution_context()
        self.cuda = ct.WinDLL("cudart64_12.dll")
        self.stream = ct.c_void_p()
        checked(self.cuda.cudaStreamCreate(ct.byref(self.stream)))
        buffers = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.context.get_tensor_shape(name))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            array = np.empty(shape, dtype=dtype)
            ptr = ct.c_void_p()
            checked(self.cuda.cudaMalloc(ct.byref(ptr), ct.c_size_t(array.nbytes)))
            if not self.context.set_tensor_address(name, ptr.value):
                raise RuntimeError("TensorRT could not bind the input or output tensor.")
            buffers[self.engine.get_tensor_mode(name)] = (array, ptr)
        self.x, self.dx = buffers[trt.TensorIOMode.INPUT]
        self.y, self.dy = buffers[trt.TensorIOMode.OUTPUT]
        if self.x.shape != (1, 128, 3000) or self.y.shape != (1, 1500, 1280):
            raise RuntimeError(f"Unexpected Turbo encoder shape {self.x.shape} or {self.y.shape}")

    def __call__(self, features):
        self.x[:] = features
        checked(self.cuda.cudaMemcpyAsync(self.dx, ct.c_void_p(self.x.ctypes.data),
                                          ct.c_size_t(self.x.nbytes), 1, self.stream))
        if not self.context.execute_async_v3(self.stream.value):
            raise RuntimeError("TensorRT failed to encode this segment.")
        checked(self.cuda.cudaMemcpyAsync(ct.c_void_p(self.y.ctypes.data), self.dy,
                                          ct.c_size_t(self.y.nbytes), 2, self.stream))
        checked(self.cuda.cudaStreamSynchronize(self.stream))
        return ctranslate2.StorageView.from_array(self.y.astype(np.float16))

    def close(self):
        self.context = None
        self.engine = None
        self.runtime = None
        self.cuda.cudaStreamDestroy(self.stream)
        for ptr in (self.dx, self.dy):
            self.cuda.cudaFree(ptr)


def install(raw, root, notify):
    encoder = Encoder(root / "onnx/encoder_model_fp16.onnx", notify)
    raw._model.encode = encoder
    raw.close = encoder.close
    raw.compute_detail.update(encoder="TensorRT", version=trt.__version__)
