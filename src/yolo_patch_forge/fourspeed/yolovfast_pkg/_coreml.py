"""Typed Objective-C, Core Video and Accelerate bindings for batch-one inference."""

import ctypes as c
import sys
from contextlib import ExitStack
from functools import cache, lru_cache

import numpy as np

P, Long, U, S = c.c_void_p, c.c_long, c.c_uint, c.c_char_p
FP16 = 65552
table = (np.arange(256, dtype=np.float32) * np.float32(1 / 255)).astype(np.float16)

if sys.platform == "darwin":

    class Buffer(c.Structure):
        _fields_ = [("data", P), ("height", Long), ("width", Long), ("row", Long)]

    def bind(lib, name, result, *args):
        return c.CFUNCTYPE(result, *args)((name, lib))

    def framework(name):
        return c.CDLL(f"/System/Library/Frameworks/{name}.framework/{name}")

    objc = c.CDLL("/usr/lib/libobjc.A.dylib")
    coreml, cv, lib = map(framework, ("CoreML", "CoreVideo", "Accelerate"))
    push = bind(objc, "objc_autoreleasePoolPush", P)
    pop = bind(objc, "objc_autoreleasePoolPop", None, P)
    cls = bind(objc, "objc_getClass", P, S)
    selector = bind(objc, "sel_registerName", P, S)
    create = bind(cv, "CVPixelBufferCreate", c.c_int, P, Long, Long, U, P, P)
    release_pixel = bind(cv, "CVPixelBufferRelease", None, P)
    lock = bind(cv, "CVPixelBufferLockBaseAddress", c.c_int, P, Long)
    unlock = bind(cv, "CVPixelBufferUnlockBaseAddress", c.c_int, P, Long)
    base = bind(cv, "CVPixelBufferGetBaseAddress", P, P)
    pitch = bind(cv, "CVPixelBufferGetBytesPerRow", Long, P)
    B = c.POINTER(Buffer)
    rgb = bind(lib, "vImageConvert_RGB888toBGRA8888", Long, B, B, c.c_ubyte, B, c.c_bool, U)
    bgr = bind(lib, "vImageConvert_RGB888toRGBA8888", Long, B, B, c.c_ubyte, B, c.c_bool, U)
    scale = bind(lib, "vImageScale_ARGB8888", Long, B, B, P, U)
    planar = bind(lib, "vImageConvert_RGB888toPlanar8", Long, B, B, B, B, U)
    split = bind(lib, "vImageConvert_ARGB8888toPlanar8", Long, B, B, B, B, B, U)
    lookup = bind(lib, "vImageLookupTable_Planar8toPlanar16", Long, B, B, P, U)
    matrix = bind(lib, "vImageMatrixMultiply_Planar8", Long, P, P, U, U, P, c.c_int, P, P, U)
    unpack = bind(lib, "vImageConvert_ChunkyToPlanar8", Long, P, P, U, Long, Long, Long, Long, U)

    @cache
    def method(name, result=P, *args):
        sel = selector(name.encode())
        call = bind(objc, "objc_msgSend", result, P, P, *(args or (P,) * name.count(":")))
        return lambda obj, *values: call(obj, sel, *values)

    def send(obj, name, *args):
        return method(name)(cls(obj) if isinstance(obj, bytes) else obj, *args)

    def check(status):
        if status:
            raise RuntimeError(f"Apple image operation failed ({status})")

    def _sample_planes(ptr, buffers, pitch, step):
        planes = (B * 3)(*map(c.pointer, buffers[:3]))
        channels = (P * 3)(ptr, ptr + 1, ptr + 2)
        w, h = buffers[0].width, buffers[0].height
        check(unpack(channels, planes, 3, step, w, h, pitch, 0))

    def _half_planes(arr, buffers):
        h, w, _ = arr.shape
        pitch = w * 3
        scratch = np.empty((h + h // 2, pitch), np.uint8)
        horizontal = scratch.ctypes.data
        vertical = horizontal + h * pitch

        def pointers(*planes):
            return (B * len(planes))(*map(c.pointer, planes))

        # Average every adjacent RGB pair, rounding up once on each axis.
        def average(src, offset, step, dest, height):
            a = Buffer(src, height, pitch - 3, step)
            b = Buffer(src + offset, height, pitch - 3, step)
            out = Buffer(dest, height, pitch - 3, pitch)
            weights, bias = (c.c_short * 2)(1, 1), c.c_int(1)
            check(matrix(pointers(a, b), pointers(out), 2, 1, weights, 2, None, c.byref(bias), 0))

        average(arr.ctypes.data, 3, pitch, horizontal, h)
        average(horizontal, pitch, 2 * pitch, vertical, h // 2)
        # A six-byte stride keeps only the even columns, directly in the lookup planes.
        _sample_planes(vertical, buffers, pitch, 6)

    def numbers(items):
        at = method("objectAtIndex:", P, Long)
        return tuple(method("integerValue", Long)(at(items, i)) for i in range(4))

    def shape_of(desc):
        tensor = send(desc, "multiArrayConstraint")
        dims = send(tensor, "shape")
        if method("dataType", Long)(tensor) != FP16 or method("count", Long)(dims) != 4:
            raise ValueError("Expected rank-four FP16 tensor")
        shape = numbers(dims)
        if min(shape) <= 0:
            raise ValueError("Expected static positive dimensions")
        return dims, shape

    def view(array, channels, side):
        if not array or method("count", Long)(array) != channels * side**2:
            raise ValueError("Unexpected Core ML output size")
        data = send(array, "dataPointer")
        _, plane, row, col = numbers(send(array, "strides"))
        if not data or col != 1 or row < side or plane < side * row:
            raise RuntimeError("Unexpected Core ML output strides")
        length = (channels - 1) * plane + (side - 1) * row + side
        buf = (c.c_uint16 * length).from_address(data)
        return np.ndarray((channels, side, side), np.float16, buf, strides=(2 * plane, 2 * row, 2))


class Model:
    def __init__(self, path, fast, backings, load_meta):
        if sys.platform != "darwin":
            raise OSError("yolovfast requires macOS on Apple Silicon")
        self.pixel, self.error = P(), P()
        with ExitStack() as pool, ExitStack() as self.resources:
            pool.callback(pop, push())
            self.load(path, fast, backings, load_meta)
            self.resources = self.resources.pop_all()

    def checked(self, obj, *, own=True):
        if not obj:
            desc = send(self.error.value, "localizedDescription")
            raise RuntimeError(method("UTF8String", S)(desc) or "Core ML object unavailable")
        if own:
            self.resources.callback(method("release", None), obj)
        return obj

    def load(self, path, fast, backings, load_meta):
        error = c.byref(self.error)
        string = method("stringWithUTF8String:", P, S)
        ns = cls(b"NSString")
        config = self.checked(send(b"MLModelConfiguration", "new"))
        method("setComputeUnits:", None, Long)(config, 2)
        if fast:
            hints = self.checked(send(b"MLOptimizationHints", "new"))
            method("setSpecializationStrategy:", None, Long)(hints, 1)
            method("setReshapeFrequency:", None, Long)(hints, 1)
            method("setOptimizationHints:", None)(config, hints)
        url = send(b"NSURL", "fileURLWithPath:", string(ns, bytes(path)))
        load = method("modelWithContentsOfURL:configuration:error:")
        model = load(cls(b"MLModel"), url, config, error)
        self.model = self.checked(send(model, "retain"))
        desc = send(model, "modelDescription")
        self._input(desc)
        self.spare = None
        size = self.imgsz
        outputs = send(desc, "outputDescriptionsByName")
        count = method("count", Long)(outputs)
        if not count or count % 3:
            raise ValueError("Expected boxes, classes and maxima per detection level")
        self.keys, self.views, specs = [], [], []
        self.options = self.checked(send(b"MLPredictionOptions", "new"))
        buffers = send(b"NSMutableDictionary", "dictionary")
        init = method("initWithShape:dataType:error:", P, P, Long, P)
        self.backings, self.verify = backings, True
        for i in range(count):
            key = string(ns, f"head{i}".encode())
            desc = send(outputs, "objectForKey:", key)
            if not desc and i >= 2 * count // 3:
                key = string(ns, f"p{i - count // 3}_max".encode())
                desc = send(outputs, "objectForKey:", key)
            self.keys.append(self.checked(send(key, "retain")))
            specs.append(shape_of(desc))
        self.meta = load_meta(path, size, [shape for _, shape in specs])
        for key, (dims, shape) in zip(self.keys, specs, strict=True):
            array = self.checked(init(send(b"MLMultiArray", "alloc"), dims, FP16, error))
            method("setObject:forKey:", None)(buffers, array, key)
            self.views.append(view(array, *shape[1:3]))
        if backings:
            method("setOutputBackings:", None)(self.options, buffers)
        self.predict = method("predictionFromFeatures:options:error:")

    def _input(self, desc):
        error = c.byref(self.error)
        string = method("stringWithUTF8String:", P, S)
        ns = cls(b"NSString")
        dictionary = method("dictionaryWithObject:forKey:")
        key = string(ns, b"rgb")
        inp = send(send(desc, "inputDescriptionsByName"), "objectForKey:", key)
        self.image = image = send(inp, "imageConstraint")
        if image:
            size = method("pixelsWide", Long)(image)
            dims = (1, 3, method("pixelsHigh", Long)(image), size)
        else:
            shape, dims = shape_of(inp)
            size = dims[-1]
        if size < 1 or dims != (1, 3, size, size):
            raise ValueError("Expected batch-one square RGB input")
        self.imgsz = size
        props = P.in_dll(cv, "kCVPixelBufferIOSurfacePropertiesKey")
        attrs = dictionary(cls(b"NSDictionary"), send(b"NSDictionary", "dictionary"), props)
        fmt, height = (b"BGRA", size) if image else (b"L00h", 3 * size)
        check(create(None, size, height, int.from_bytes(fmt, "big"), attrs, c.byref(self.pixel)))
        self.resources.callback(release_pixel, self.pixel)
        self.row = pitch(self.pixel)
        feature = cls(b"MLFeatureValue")
        if image:
            value = send(feature, "featureValueWithPixelBuffer:", self.pixel)
        else:
            alloc = send(b"MLMultiArray", "alloc")
            array = self.checked(send(alloc, "initWithPixelBuffer:shape:", self.pixel, shape))
            value = send(feature, "featureValueWithMultiArray:", array)
        provider = send(b"MLDictionaryFeatureProvider", "alloc")
        inputs = dictionary(cls(b"NSDictionary"), value, key)
        self.features = self.checked(send(provider, "initWithDictionary:error:", inputs, error))

    def pipeline(self, frames, letterbox, swap, decode):
        from concurrent.futures import ThreadPoolExecutor
        from copy import copy

        def predict(ctx, w, h):
            pool = push()
            try:
                return decode(ctx.forward(), w, h).copy()
            finally:
                pop(pool)

        results = []
        pending = None
        with ThreadPoolExecutor(max_workers=1) as worker:
            for i, frame in enumerate(frames):
                pool = push()
                try:
                    if i == 1 and self.spare is None:
                        # Share the model and outputs. Only preparation of the next
                        # input can overlap the one outstanding prediction.
                        spare = copy(self)
                        spare.pixel, spare.error = P(), P()
                        spare._input(send(self.model, "modelDescription"))
                        self.spare = spare, Letterbox(self.imgsz, letterbox.exact)
                    ctx, resize = self.spare if i % 2 else (self, letterbox)
                    resize(ctx, frame, swap)
                finally:
                    pop(pool)
                if pending:
                    results.append(pending.result())
                pending = worker.submit(predict, ctx, frame.shape[1], frame.shape[0])
            if pending:
                results.append(pending.result())
        return results

    def forward(self):
        result = self.predict(self.model, self.features, self.options, c.byref(self.error))
        self.checked(result, own=False)
        if self.verify or not self.backings:
            for i, key in enumerate(self.keys):
                array = send(send(result, "featureValueForName:", key), "multiArrayValue")
                if not self.backings:
                    self.views[i] = view(array, *self.views[i].shape[:2])
                elif send(array, "dataPointer") != self.views[i].ctypes.data:
                    raise RuntimeError("Core ML ignored output backing")
            self.verify = False
        return self.views


class Letterbox:
    def __init__(self, size, exact):
        self.exact, self.last, self.table = exact, None, table.ctypes.data
        self.planes = np.empty((4, size, size), np.uint8)
        self.scaled = None if exact else np.empty_like(self.planes)
        self.metal = None

    def __call__(self, m, arr, swap):
        size, h, w = m.imgsz, *arr.shape[:2]
        ratio = size / max(w, h)
        nw, nh = round(w * ratio), round(h * ratio)
        if not nw or not nh:
            raise ValueError("Empty resize")
        top, left = (size - nh) // 2, (size - nw) // 2
        planar_resize = self.exact and not m.image
        third = planar_resize and (w, h) == (3 * nw, 3 * nh)
        if (
            planar_resize
            and self.metal is not False
            and (w, h) != (nw, nh)
            and not third
            and min(h, 2 * nh) * w <= 8 * size**2
        ):
            # Metal writes padding too. The next CPU frame must reset its borders.
            self.last = None
            try:
                if self.metal is None:
                    from ._metal import Resizer

                    self.metal = Resizer(m)
                self.metal(m, arr, swap, nw, nh)
                return
            except (ImportError, AttributeError, OSError, RuntimeError):
                self.metal = False
        halve = planar_resize and (w, h) == (2 * nw, 2 * nh)
        if self.exact and not (halve or third) and (nw, nh) != (w, h):
            arr = _resize(arr, nw, nh)
            w, h = nw, nh
        source = Buffer(arr.ctypes.data, h, w, w * 3)
        check(lock(m.pixel, 0))
        try:
            ptr = base(m.pixel)
            if self.last != (nw, nh):
                length = m.row * size * (1 if m.image else 3)
                data = (c.c_ubyte * length).from_address(ptr)
                dtype, pad = (np.uint8, 114) if m.image else (np.float16, table[114])
                np.frombuffer(data, dtype).fill(pad)
                self.buffers = [Buffer(p.ctypes.data, nh, nw, size) for p in self.planes]
                self.last = nw, nh
            if halve:
                _half_planes(arr, self.buffers)
            elif third:
                _sample_planes(arr.ctypes.data + 3 * (w + 1), self.buffers, 9 * w, 9)
            elif not m.image and (w, h) == (nw, nh):
                check(planar(source, *self.buffers[:3], 0))
            else:
                dest = Buffer(ptr + top * m.row + left * 4, nh, nw, m.row)
                if not m.image:
                    dest = Buffer(self.scaled.ctypes.data, nh, nw, 4 * size)
                convert = bgr if swap else rgb
                if (w, h) == (nw, nh):
                    check(convert(source, None, 255, dest, False, 0))
                else:
                    pixels = np.empty((h, w, 4), np.uint8)
                    temp = Buffer(pixels.ctypes.data, h, w, w * 4)
                    check(convert(source, None, 255, temp, False, 0))
                    check(scale(temp, dest, None, 0))
                if m.image:
                    return
                check(split(dest, *self.buffers, 0))
                swap = True
            for i in range(3):
                dest = Buffer(ptr + (i * size + top) * m.row + left * 2, nh, nw, m.row)
                check(lookup(self.buffers[2 - i if swap else i], dest, self.table, 0))
        finally:
            check(unlock(m.pixel, 0))


@lru_cache(32)
def _axis(src, dst, horizontal):
    i = np.arange(dst)
    lane = 0
    if horizontal:
        i = np.repeat(i, 3)
        # KleidiCV rounds vector origins and lane offsets independently.
        end = len(i) if len(i) % 32 == 0 else min(len(i) // 32 * 32, len(i) - 8)
        lane = np.where(np.arange(len(i)) < end, i % 16, 0)

    def fixed(k):
        return (k * 32768 * src + dst // 2) // dst

    q = fixed(2 * (i - lane) + 1) + fixed(2 * lane) - 32767
    a, b = (q >> 16).clip(0, src - 1), ((q >> 16) + 1).clip(0, src - 1)
    frac = (q & 65534).astype(np.int32)
    if horizontal:
        channel = np.arange(dst * 3) % 3
        return a * 3 + channel, b * 3 + channel, frac
    return a, b, frac[:, None]


@lru_cache(16)
def _row_pairs(h, nh):
    # Keep only the two rows used by each output row, in source order.
    y, z, weight = _axis(h, nh, False)
    even = np.arange(nh) * 2
    return np.column_stack((y, z)).ravel(), (even, even + 1, weight)


def _sample_centers(arr, result, factor):
    mid = factor // 2
    for channel in range(3):
        result[:, :, channel] = arr[mid::factor, mid::factor, channel]


def _resize(arr, nw, nh):
    def mix(a, b, frac):
        delta = np.subtract(b, a, dtype=np.int32)
        delta *= frac
        delta += 32768
        delta >>= 16
        delta += a
        return delta.astype(np.uint8)

    h, w, _ = arr.shape
    factor = w // nw
    if factor >= 3 and (w, h) == (factor * nw, factor * nh):
        result = np.empty((nh, nw, 3), np.uint8)
        if factor % 2:
            _sample_centers(arr, result, factor)
            return result

        # Even factors use just the four central pixels in each block.
        left = factor // 2 - 1
        right = left + 1

        def horizontal(plane, row):
            rows = plane[row::factor]
            pair = np.add(rows[:, left::factor], rows[:, right::factor], dtype=np.uint16)
            pair += 1
            pair >>= 1
            return pair

        for channel in range(3):
            plane = arr[:, :, channel]
            top = horizontal(plane, left)
            top += horizontal(plane, right)
            top += 1
            top >>= 1
            result[:, :, channel] = top
        return result
    if w == 2 * nw and h == 2 * nh:
        # Contiguous pair sums vectorize better than strided RGB gathers.
        result = np.empty((nh, nw, 3), np.uint8)
        for start in range(0, nh, 32):
            rows = arr[2 * start : 2 * start + 64]
            pairs = np.add(rows[:, :-1], rows[:, 1:], dtype=np.uint16)
            pairs += 1
            pairs >>= 1
            top = pairs[::2]
            top += pairs[1::2]
            top += 1
            top >>= 1
            for channel in range(3):
                result[start : start + 32, :, channel] = top[:, ::2, channel]
        return result
    a, b, frac = _axis(w, nw, True)
    y, z, t = _axis(h, nh, False)
    rows = arr.reshape(h, -1)
    if h > 2 * nh:
        rows = np.take(rows, np.concatenate((y, z)), axis=0)
        y, z = slice(None, nh), slice(nh, None)
    if sys.platform == "darwin":
        x = np.ascontiguousarray(mix(rows[:, a], rows[:, b], frac))
    else:
        x = mix(np.take(rows, a, axis=1), np.take(rows, b, axis=1), frac)
    return mix(x[y], x[z], t).reshape(nh, nw, 3)
