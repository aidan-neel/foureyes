"""Letterbox into reusable Core Video surfaces."""

import ctypes as c

import numpy as np

from ._objc import Long, P, base, bind, check, framework, lock, unlock
from ._resize import resize


class Buffer(c.Structure):
    _fields_ = [("data", P), ("height", Long), ("width", Long), ("row", Long)]


B = c.POINTER(Buffer)
U = c.c_uint
lib = framework("Accelerate")


def op(name, *args):
    return bind(lib, "vImage" + name, Long, *args, U)


rgb = op("Convert_RGB888toBGRA8888", B, B, c.c_ubyte, B, c.c_bool)
bgr = op("Convert_RGB888toRGBA8888", B, B, c.c_ubyte, B, c.c_bool)
scale = op("Scale_ARGB8888", B, B, P)
planar = op("Convert_RGB888toPlanar8", B, B, B, B)
split = op("Convert_ARGB8888toPlanar8", B, B, B, B, B)
lookup = op("LookupTable_Planar8toPlanar16", B, B, P)
table = (np.arange(256, dtype=np.float32) * np.float32(1 / 255)).astype(np.float16)


class Letterbox:
    def __init__(self, model, exact=True):
        size = model.imgsz
        self.exact = exact
        self.model = model
        self.last = None
        self.temp = np.empty(0, np.uint8)
        self.planes = np.empty((4, size, size), np.uint8)
        self.planes_ptr = self.planes.ctypes.data
        self.table_ptr = table.ctypes.data
        self.scaled = None if exact else np.empty((size, size, 4), np.uint8)

    def __call__(self, arr, swap):
        m = self.model
        check(lock(m.pixel, 0))
        try:
            self.write(arr, swap, base(m.pixel))
        finally:
            check(unlock(m.pixel, 0))

    def write(self, arr, swap, ptr):
        h, w, _ = arr.shape
        size = self.model.imgsz
        ratio = size / max(w, h)
        nw, nh = round(w * ratio), round(h * ratio)
        if not nw or not nh:
            raise ValueError("Empty resize")
        top, left = (size - nh) // 2, (size - nw) // 2
        m = self.model
        if self.last != (nw, nh):
            if m.image:
                c.memset(ptr, 114, m.row * size)
            else:
                np.frombuffer(
                    (c.c_uint16 * (m.row * 3 * size // 2)).from_address(ptr), np.float16
                ).fill(table[114])
            self.last = nw, nh
        if (nw, nh) != (w, h) and self.exact:
            arr = resize(arr, nw, nh)
            w, h = nw, nh
        source = Buffer(arr.ctypes.data, h, w, w * 3)
        planes = [Buffer(self.planes_ptr + i * size * size, nh, nw, size) for i in range(4)]
        if m.image or (nw, nh) != (w, h):
            dest = (
                Buffer(ptr + top * m.row + left * 4, nh, nw, m.row)
                if m.image
                else Buffer(self.scaled.ctypes.data, nh, nw, 4 * size)
            )
            convert = bgr if swap else rgb
            if (nw, nh) == (w, h):
                check(convert(source, None, 255, dest, False, 0))
            else:
                if self.temp.size < w * h * 4:
                    self.temp = np.empty(w * h * 4, np.uint8)
                temp = Buffer(self.temp.ctypes.data, h, w, w * 4)
                check(convert(source, None, 255, temp, False, 0))
                check(scale(temp, dest, None, 0))
            if m.image:
                return
            check(split(dest, *planes, 0))
            swap = True
        else:
            check(planar(source, *planes[:3], 0))
        for i in range(3):
            dest = Buffer(ptr + (i * size + top) * m.row + left * 2, nh, nw, m.row)
            check(lookup(planes[2 - i if swap else i], dest, self.table_ptr, 0))
