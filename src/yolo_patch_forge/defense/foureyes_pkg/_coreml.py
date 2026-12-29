"""Fixed-shape Core ML functions. All tensor storage belongs to the loaded models."""

import ctypes as ffi
import math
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


class Model:
    """One function per instance. Reuse a primary's RGB and output arrays as secondary inputs."""

    def __init__(self, path, function="full", fast=True, shared=None, *, gpu=False):
        if int(platform.mac_ver()[0].split(".")[0]) < 15:
            raise OSError("Foureyes requires macOS 15 or newer")
        self.owned = []
        self.arrays = {}
        self.verify = True
        pool = push_pool()
        try:
            self._load(path.resolve(), function, fast, shared, gpu)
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

    def _load(self, path, function, fast, shared, gpu):
        config = self._own(send(get_class(b"MLModelConfiguration"), "new"))
        method("setFunctionName:", None, Pointer)(config, string(function))
        if fast:
            hints = self._own(send(get_class(b"MLOptimizationHints"), "new"))
            method("setSpecializationStrategy:", None, Integer)(hints, 1)
            method("setReshapeFrequency:", None, Integer)(hints, 1)
            method("setOptimizationHints:", None, Pointer)(config, hints)
        url = send(get_class(b"NSURL"), "fileURLWithPath:", string(str(path)))
        # macOS 15.0 can reject Swin multi-function programs with ANE enabled.
        for self.units in (1,) if gpu else (2, 1):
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
            if shared is not None:
                array = shared.arrays[name]
                if (
                    dimensions(send(array, "shape")) != dims
                    or method("dataType", Integer)(array) != kind
                ):
                    raise ValueError(f"Incompatible shared input {name}")
            else:
                error = Pointer()
                allocate = method(
                    "initWithShape:dataType:error:", Pointer, Pointer, Integer, Pointer
                )
                array = allocate(
                    send(get_class(b"MLMultiArray"), "alloc"), shape, kind, ffi.byref(error)
                )
                self._own(checked(array, error))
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
