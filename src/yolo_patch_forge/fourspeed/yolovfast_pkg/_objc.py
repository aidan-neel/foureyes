"""Small typed Objective-C bridge for fixed-shape YOLO inference."""

import ctypes as c
from functools import cache

import numpy as np

from . import _meta

P, Long, S = c.c_void_p, c.c_long, c.c_char_p


def framework(name):
    return c.CDLL(f"/System/Library/Frameworks/{name}.framework/{name}")


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = result
    return fn


objc = c.CDLL("/usr/lib/libobjc.A.dylib")
foundation = framework("Foundation")
coreml = framework("CoreML")
cv = framework("CoreVideo")
push = bind(objc, "objc_autoreleasePoolPush", P)
pop = bind(objc, "objc_autoreleasePoolPop", None, P)
cls = bind(objc, "objc_getClass", P, S)
selector = bind(objc, "sel_registerName", P, S)
create = bind(cv, "CVPixelBufferCreate", c.c_int, P, Long, Long, c.c_uint, P, P)
release_pixel = bind(cv, "CVPixelBufferRelease", None, P)
lock = bind(cv, "CVPixelBufferLockBaseAddress", c.c_int, P, Long)
unlock = bind(cv, "CVPixelBufferUnlockBaseAddress", c.c_int, P, Long)
base = bind(cv, "CVPixelBufferGetBaseAddress", P, P)
pitch = bind(cv, "CVPixelBufferGetBytesPerRow", Long, P)


@cache
def method(name, result=P, *args):
    sel = selector(name.encode())
    call = c.CFUNCTYPE(result, P, P, *args)(("objc_msgSend", objc))
    return lambda obj, *values: call(obj, sel, *values)


def send(obj, name, *args):
    return method(name, P, *([P] * len(args)))(obj, *args)


def string(value):
    return method("stringWithUTF8String:", P, S)(cls(b"NSString"), value.encode())


def dictionary(key, value):
    return send(cls(b"NSDictionary"), "dictionaryWithObject:forKey:", value, key)


def checked(obj, error):
    if not obj:
        desc = send(error.value, "localizedDescription")
        raise RuntimeError(method("UTF8String", S)(desc) or "Core ML failed")
    return obj


def check(status):
    if status:
        raise RuntimeError(f"Apple image operation failed ({status})")


def shape_of(desc):
    constraint = send(desc, "multiArrayConstraint")
    dims = send(constraint, "shape")
    if method("dataType", Long)(constraint) != 65552 or method("count", Long)(dims) != 4:
        raise ValueError("Expected rank-four FP16 tensor")
    shape = tuple(
        method("integerValue", Long)(method("objectAtIndex:", P, Long)(dims, i)) for i in range(4)
    )
    if min(shape) <= 0:
        raise ValueError("Expected static positive dimensions")
    return dims, shape


def output_specs(outputs):
    count = method("count", Long)(outputs)
    if not count or count % 3:
        raise ValueError("Expected box, class and maximum tensors per detection level")
    nl = count // 3
    specs = []
    for i in range(count):
        key = string(f"head{i}")
        desc = send(outputs, "objectForKey:", key)
        if not desc and i >= 2 * nl:
            # R9 named its gate outputs p3_max, p4_max, ...
            key = string(f"p{i - nl}_max")
            desc = send(outputs, "objectForKey:", key)
        specs.append((key, *shape_of(desc)))
    return specs


class Model:
    def __init__(self, path, default_names, fast=True, backings=True):
        self.owned = []
        self.pixel = P()
        pool = push()
        try:
            self.load(path, default_names, fast, backings)
        except BaseException:
            self.close()
            raise
        finally:
            pop(pool)

    def own(self, obj):
        if not obj:
            raise RuntimeError("Core ML object unavailable")
        self.owned.append(obj)
        return obj

    def load(self, path, default_names, fast, backings):
        config = self.own(send(cls(b"MLModelConfiguration"), "new"))
        method("setComputeUnits:", None, Long)(config, 2)
        if fast:
            hints = self.own(send(cls(b"MLOptimizationHints"), "new"))
            method("setSpecializationStrategy:", None, Long)(hints, 1)
            method("setReshapeFrequency:", None, Long)(hints, 1)
            method("setOptimizationHints:", None, P)(config, hints)
        url = send(cls(b"NSURL"), "fileURLWithPath:", string(str(path)))
        err = P()
        model = checked(
            send(
                cls(b"MLModel"),
                "modelWithContentsOfURL:configuration:error:",
                url,
                config,
                c.byref(err),
            ),
            err,
        )
        self.model = self.own(send(model, "retain"))
        desc = send(model, "modelDescription")
        key = string("rgb")
        inp = send(send(desc, "inputDescriptionsByName"), "objectForKey:", key)
        image = send(inp, "imageConstraint")
        self.image = bool(image)
        if image:
            size = method("pixelsWide", Long)(image)
            if size < 1 or method("pixelsHigh", Long)(image) != size:
                raise ValueError("Expected a square image")
        else:
            shape, dims = shape_of(inp)
            size = dims[-1]
            if dims != (1, 3, size, size):
                raise ValueError("Expected batch-one square RGB input")
        specs = output_specs(send(desc, "outputDescriptionsByName"))
        self.meta = _meta.load(path, size, [item[2] for item in specs], default_names)
        self.imgsz = size
        attrs = dictionary(
            P.in_dll(cv, "kCVPixelBufferIOSurfacePropertiesKey"),
            send(cls(b"NSDictionary"), "dictionary"),
        )
        fmt, height = (b"BGRA", size) if self.image else (b"L00h", 3 * size)
        check(create(None, size, height, int.from_bytes(fmt, "big"), attrs, c.byref(self.pixel)))
        self.row = pitch(self.pixel)
        if self.image:
            value = send(cls(b"MLFeatureValue"), "featureValueWithPixelBuffer:", self.pixel)
        else:
            array = self.own(
                send(
                    send(cls(b"MLMultiArray"), "alloc"),
                    "initWithPixelBuffer:shape:",
                    self.pixel,
                    shape,
                )
            )
            value = send(cls(b"MLFeatureValue"), "featureValueWithMultiArray:", array)
        self.features = self.own(
            checked(
                send(
                    send(cls(b"MLDictionaryFeatureProvider"), "alloc"),
                    "initWithDictionary:error:",
                    dictionary(key, value),
                    c.byref(err),
                ),
                err,
            )
        )
        self.options = self.own(send(cls(b"MLPredictionOptions"), "new"))
        buffers = send(cls(b"NSMutableDictionary"), "dictionary")
        self.views = []
        self.keys = []
        self.backings = backings
        self.verify = True
        for key, shape, (_, channels, side, _) in specs:
            self.own(send(key, "retain"))
            array = checked(
                method("initWithShape:dataType:error:", P, P, Long, P)(
                    send(cls(b"MLMultiArray"), "alloc"), shape, 65552, c.byref(err)
                ),
                err,
            )
            self.own(array)
            method("setObject:forKey:", None, P, P)(buffers, array, key)
            self.keys.append(key)
            self.views.append(self.view(array, channels, side))
        if backings:
            method("setOutputBackings:", None, P)(self.options, buffers)
        self.predict = method("predictionFromFeatures:options:error:", P, P, P, P)

    @staticmethod
    def view(array, channels, side):
        n = side * side
        if not array or method("count", Long)(array) != channels * n:
            raise ValueError("Unexpected Core ML output size")
        data = send(array, "dataPointer")
        if not data:
            raise RuntimeError("Missing Core ML data pointer")
        strides = send(array, "strides")
        plane, row, col = (
            method("integerValue", Long)(method("objectAtIndex:", P, Long)(strides, i))
            for i in (1, 2, 3)
        )
        if col != 1 or row < side or plane < side * row:
            raise RuntimeError("Unexpected Core ML output strides")
        length = (channels - 1) * plane + (side - 1) * row + side
        return np.ndarray(
            (channels, side, side),
            np.float16,
            buffer=(c.c_uint16 * length).from_address(data),
            strides=(2 * plane, 2 * row, 2),
        )

    def forward(self):
        error = P()
        result = checked(
            self.predict(self.model, self.features, self.options, c.byref(error)), error
        )
        if self.verify or not self.backings:
            for i, key in enumerate(self.keys):
                array = send(send(result, "featureValueForName:", key), "multiArrayValue")
                if not self.backings:
                    self.views[i] = self.view(array, *self.views[i].shape[:2])
                elif send(array, "dataPointer") != self.views[i].ctypes.data:
                    raise RuntimeError("Core ML ignored output backing")
            self.verify = False
        return self.views

    def close(self):
        while self.owned:
            method("release", None)(self.owned.pop())
        if self.pixel:
            release_pixel(self.pixel)
            self.pixel = P()
