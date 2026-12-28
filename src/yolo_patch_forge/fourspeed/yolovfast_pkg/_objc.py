"""Small typed Objective-C bridge for fixed-shape YOLO11s inference."""

import ctypes as c
from functools import cache

import numpy as np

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


def shape_of(desc, shape):
    constraint = send(desc, "multiArrayConstraint")
    dims = send(constraint, "shape")
    if method("dataType", Long)(constraint) != 65552 or method("count", Long)(dims) != len(shape):
        raise ValueError("Expected rank-four FP16 tensor")
    for i, n in enumerate(shape):
        if method("integerValue", Long)(method("objectAtIndex:", P, Long)(dims, i)) != n:
            raise ValueError(f"Expected shape {shape}")
    return dims


class Model:
    def __init__(self, path, fast=False, backings=True):
        self.owned = []
        self.pixel = P()
        pool = push()
        try:
            self.load(path, fast, backings)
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

    def load(self, path, fast, backings):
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
        if image and (method("pixelsWide", Long)(image), method("pixelsHigh", Long)(image)) != (
            640,
            640,
        ):
            raise ValueError("Expected 640 x 640 image")
        attrs = dictionary(
            P.in_dll(cv, "kCVPixelBufferIOSurfacePropertiesKey"),
            send(cls(b"NSDictionary"), "dictionary"),
        )
        fmt, height = (b"BGRA", 640) if self.image else (b"L00h", 1920)
        check(create(None, 640, height, int.from_bytes(fmt, "big"), attrs, c.byref(self.pixel)))
        self.row = pitch(self.pixel)
        if self.image:
            value = send(cls(b"MLFeatureValue"), "featureValueWithPixelBuffer:", self.pixel)
        else:
            shape = shape_of(inp, (1, 3, 640, 640))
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
        outputs = send(desc, "outputDescriptionsByName")
        buffers = send(cls(b"NSMutableDictionary"), "dictionary")
        self.views = []
        self.keys = []
        self.backings = backings
        self.verify = True
        for i in range(9):
            key = self.own(send(string(f"head{i}" if i < 6 else f"p{i - 3}_max"), "retain"))
            side = 80 >> (i % 3)
            channels = (64, 80, 1)[i // 3]
            shape = shape_of(send(outputs, "objectForKey:", key), (1, channels, side, side))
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
