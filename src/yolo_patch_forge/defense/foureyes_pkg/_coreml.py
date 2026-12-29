"""Fixed-shape Core ML functions. All tensor storage belongs to the loaded models."""

import ctypes as ffi
import math
import os
import platform
from functools import cache

import numpy as np

Pointer, Integer, CString = ffi.c_void_p, ffi.c_long, ffi.c_char_p
objc = ffi.CDLL("/usr/lib/libobjc.A.dylib")
coreml = ffi.CDLL("/System/Library/Frameworks/CoreML.framework/CoreML")
get_class = ffi.CFUNCTYPE(Pointer, CString)(("objc_getClass", objc))
selector = ffi.CFUNCTYPE(Pointer, CString)(("sel_registerName", objc))
push_pool = ffi.CFUNCTYPE(Pointer)(("objc_autoreleasePoolPush", objc))
pop_pool = ffi.CFUNCTYPE(None, Pointer)(("objc_autoreleasePoolPop", objc))


@cache
def method(name, result=Pointer, *arguments):
    token = selector(name.encode())
    signature = ffi.CFUNCTYPE(result, Pointer, Pointer, *arguments)
    call = signature(("objc_msgSend", objc))
    return lambda receiver, *values: call(receiver, token, *values)


def send(receiver, name, *values):
    return method(name, Pointer, *([Pointer] * len(values)))(receiver, *values)


def string(value):
    return method("stringWithUTF8String:", Pointer, CString)(get_class(b"NSString"), value.encode())


def text(value):
    return method("UTF8String", CString)(value).decode()


def checked(value, error):
    if not value:
        reason = send(error.value, "localizedDescription")
        raise RuntimeError(text(reason) if reason else "Core ML returned nil")
    return value


def items(array):
    at = method("objectAtIndex:", Pointer, Integer)
    return [at(array, index) for index in range(method("count", Integer)(array))]


def dimensions(array):
    return tuple(method("integerValue", Integer)(item) for item in items(array))


def _unit_choices(compute_units, gpu):
    if compute_units is None:
        return (1,) if gpu else (2, 1)
    names = {"cpu": 0, "gpu": 1, "cpu_and_gpu": 1, "all": 2, "ne": 3, "cpu_and_ne": 3}
    if isinstance(compute_units, str):
        compute_units = names.get(compute_units.lower())
    if type(compute_units) is not int or compute_units not in range(4):
        raise ValueError("Expected compute units cpu, gpu, all, ne, or an integer from 0 to 3")
    return (compute_units,)


@cache
def _corevideo():
    try:
        lib = ffi.CDLL("/System/Library/Frameworks/CoreVideo.framework/CoreVideo")
        key = Pointer.in_dll(lib, "kCVPixelBufferIOSurfacePropertiesKey")
        lib.CVPixelBufferCreate.argtypes = (
            Pointer,
            ffi.c_size_t,
            ffi.c_size_t,
            ffi.c_uint32,
            Pointer,
            ffi.POINTER(Pointer),
        )
        lib.CVPixelBufferCreate.restype = ffi.c_int32
        for func in (lib.CVPixelBufferLockBaseAddress, lib.CVPixelBufferUnlockBaseAddress):
            func.argtypes = (Pointer, ffi.c_uint64)
            func.restype = ffi.c_int32
        lib.CVPixelBufferRelease.argtypes = (Pointer,)
        lib.CVPixelBufferRelease.restype = None
    except (OSError, AttributeError, ValueError):
        return None
    return lib, key


def _pixel_array(shape, dims, buffers):
    video = _corevideo()
    if video is None:
        return None
    lib, key = video
    dictionary = get_class(b"NSDictionary")
    attrs = send(dictionary, "dictionaryWithObject:forKey:", send(dictionary, "dictionary"), key)
    pb = Pointer()
    _, channels, height, width = dims
    # L00h stores NCHW planes stacked vertically. Core Video may align every row.
    status = lib.CVPixelBufferCreate(
        None, width, channels * height, 0x4C303068, attrs, ffi.byref(pb)
    )
    if status or not pb:
        return None
    locked = False
    array = None
    try:
        locked = lib.CVPixelBufferLockBaseAddress(pb, 0) == 0
        if not locked:
            return None
        array = send(
            send(get_class(b"MLMultiArray"), "alloc"), "initWithPixelBuffer:shape:", pb, shape
        )
        if array:
            buffers.append((lib, pb))
        return array
    finally:
        if not array:
            if locked:
                lib.CVPixelBufferUnlockBaseAddress(pb, 0)
            lib.CVPixelBufferRelease(pb)


def _resolve_shared(shared, name):
    if shared is None:
        return None
    if isinstance(shared, (list, tuple)):
        for source in shared:
            if name in source.arrays:
                return source.arrays[name]
        return None
    return shared.arrays.get(name)


class Model:
    """One function per instance. Reuse a primary's RGB and output arrays as secondary inputs."""

    def __init__(
        self,
        path,
        function="full",
        fast=True,
        shared=None,
        *,
        gpu=False,
        compute_units=None,
        iosurface=False,
    ):
        if int(platform.mac_ver()[0].split(".")[0]) < 15:
            raise OSError("Foureyes requires macOS 15 or newer")
        self.owned = []
        self.pixel_buffers = []
        self.iosurface = iosurface or os.environ.get("FOUREYES_IOSURFACE") == "1"
        self.arrays = {}
        self.verify = True
        pool = push_pool()
        try:
            self._load(path.resolve(), function, fast, shared, _unit_choices(compute_units, gpu))
        except BaseException:
            self.close()
            raise
        finally:
            pop_pool(pool)

    def _own(self, value):
        if not value:
            raise RuntimeError("Core ML allocation failed")
        self.owned.append(value)
        return value

    def _load(self, path, function, fast, shared, units):
        config = self._own(send(get_class(b"MLModelConfiguration"), "new"))
        if function is not None:
            method("setFunctionName:", None, Pointer)(config, string(function))
        if fast:
            hints = self._own(send(get_class(b"MLOptimizationHints"), "new"))
            method("setSpecializationStrategy:", None, Integer)(hints, 1)
            method("setReshapeFrequency:", None, Integer)(hints, 1)
            method("setOptimizationHints:", None, Pointer)(config, hints)
        url = send(get_class(b"NSURL"), "fileURLWithPath:", string(str(path)))
        # macOS 15.0 can reject Swin multi-function programs with ANE enabled.
        for self.units in units:
            method("setComputeUnits:", None, Integer)(config, self.units)
            error = Pointer()
            loaded = send(
                get_class(b"MLModel"),
                "modelWithContentsOfURL:configuration:error:",
                url,
                config,
                ffi.byref(error),
            )
            if loaded:
                break
        self.model = self._own(send(checked(loaded, error), "retain"))
        desc = send(self.model, "modelDescription")
        inputs, self.inputs = self._buffers(send(desc, "inputDescriptionsByName"), True, shared)
        outputs, self.outputs = self._buffers(send(desc, "outputDescriptionsByName"), False, None)
        provider = send(get_class(b"MLDictionaryFeatureProvider"), "alloc")
        self.features = self._own(
            checked(send(provider, "initWithDictionary:error:", inputs, ffi.byref(error)), error)
        )
        self.options = self._own(send(get_class(b"MLPredictionOptions"), "new"))
        method("setOutputBackings:", None, Pointer)(self.options, outputs)

    def _allocate(self, shape, dims, kind):
        if self.iosurface and kind == 65552 and len(dims) == 4 and dims[0] == 1:
            array = _pixel_array(shape, dims, self.pixel_buffers)
            if array:
                return self._own(array)
        error = Pointer()
        allocate = method("initWithShape:dataType:error:", Pointer, Pointer, Integer, Pointer)
        array = allocate(send(get_class(b"MLMultiArray"), "alloc"), shape, kind, ffi.byref(error))
        return self._own(checked(array, error))

    def _buffers(self, descriptions, inputs, shared):
        buffers = send(get_class(b"NSMutableDictionary"), "dictionary")
        views = {}
        for key in items(send(descriptions, "allKeys")):
            name = text(key)
            constraint = send(send(descriptions, "objectForKey:", key), "multiArrayConstraint")
            shape = send(constraint, "shape")
            dims = dimensions(shape)
            kind = method("dataType", Integer)(constraint)
            if not dims or min(dims) < 1 or kind not in (65552, 65568):
                raise ValueError(f"Expected static float16/32 array for {name}")
            dtype = np.dtype(np.float16 if kind == 65552 else np.float32)
            if (shared_arr := _resolve_shared(shared, name)) is not None:
                array = shared_arr
                if (
                    dimensions(send(array, "shape")) != dims
                    or method("dataType", Integer)(array) != kind
                ):
                    raise ValueError(f"Incompatible shared input {name}")
            else:
                array = self._allocate(shape, dims, kind)
            strides = dimensions(send(array, "strides"))
            length = 1 + sum((dim - 1) * step for dim, step in zip(dims, strides, strict=True))
            address = send(array, "dataPointer")
            if not address or min(strides) < 1 or length < math.prod(dims):
                raise RuntimeError(f"Invalid Core ML buffer for {name}")
            storage = (ffi.c_char * (length * dtype.itemsize)).from_address(address)
            views[name] = np.ndarray(
                dims, dtype, storage, strides=tuple(step * dtype.itemsize for step in strides)
            )
            self.arrays[name] = array
            value = (
                send(get_class(b"MLFeatureValue"), "featureValueWithMultiArray:", array)
                if inputs
                else array
            )
            method("setObject:forKey:", None, Pointer, Pointer)(buffers, value, key)
        return buffers, views

    def forward(self):
        if not self.owned:
            raise RuntimeError("Model is closed")
        pool = push_pool()
        try:
            error = Pointer()
            result = send(
                self.model,
                "predictionFromFeatures:options:error:",
                self.features,
                self.options,
                ffi.byref(error),
            )
            checked(result, error)
            if self.verify:
                for name, view in self.outputs.items():
                    feature = send(result, "featureValueForName:", string(name))
                    if send(send(feature, "multiArrayValue"), "dataPointer") != view.ctypes.data:
                        raise RuntimeError(f"Core ML ignored output backing for {name}")
                self.verify = False
            return self.outputs
        finally:
            pop_pool(pool)

    def close(self):
        while self.owned:
            method("release", None)(self.owned.pop())
        while self.pixel_buffers:
            lib, pb = self.pixel_buffers.pop()
            lib.CVPixelBufferUnlockBaseAddress(pb, 0)
            lib.CVPixelBufferRelease(pb)
