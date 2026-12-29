"""Optional Metal resizer that writes the Core ML input IOSurface directly."""

import ctypes as c

import numpy as np

from ._coreml import Long, P, S, U, _axis, _row_pairs, bind, cls, cv, framework, method, send

_MSL = b"""
#include <metal_stdlib>
using namespace metal;
int blend(int a, int b, int weight) {
    return a + (((b - a) * weight + 32768) >> 16);
}
kernel void resize(device const uchar* src, constant uint4& cfg, device const packed_int3* axes,
                   texture2d<half, access::write> target, uint2 pos [[thread_position_in_grid]]) {
    uint size = cfg.x;
    uint2 p = pos - (uint2(size) - cfg.yz) / 2;
    half3 pixel = half3(114.0f / 255.0f);
    if (all(p < cfg.yz)) {
        int3 y = axes[3 * cfg.y + p.y];
        for (int c = 0; c < 3; ++c) {
            int3 x = axes[3 * p.x + c];
            int top = blend(src[y.x+x.x], src[y.x+x.y], x.z);
            int bot = blend(src[y.y+x.x], src[y.y+x.y], x.z);
            pixel[c] = half(blend(top, bot, y.z) * (1.0f / 255.0f));
        }
        if (cfg.w) pixel = pixel.bgr;
    }
    target.write(half4(pixel.r),pos);
    target.write(half4(pixel.g),pos+uint2(0,size));
    target.write(half4(pixel.b),pos+uint2(0,size*2));
}
"""


class Dim(c.Structure):
    _fields_ = [("x", Long), ("y", Long), ("z", Long)]


class Resizer:
    def __init__(self, m):
        size = m.imgsz
        dev = m.checked(bind(framework("Metal"), "MTLCreateSystemDefaultDevice", P)())
        self.queue = m.checked(send(dev, "newCommandQueue"))

        def string(name):
            return method("stringWithUTF8String:", P, S)(cls(b"NSString"), name)

        lib = m.checked(
            send(dev, "newLibraryWithSource:options:error:", string(_MSL), None, c.byref(m.error))
        )
        fn = m.checked(send(lib, "newFunctionWithName:", string(b"resize")))
        self.pipeline = m.checked(
            send(dev, "newComputePipelineStateWithFunction:error:", fn, c.byref(m.error))
        )
        # The backing surface is a single R16Float plane holding R, G and B vertically.
        texdesc = method(
            "texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
            P,
            Long,
            Long,
            Long,
            c.c_bool,
        )(cls(b"MTLTextureDescriptor"), 25, size, 3 * size, False)
        method("setUsage:", None, Long)(texdesc, 2)
        surf = m.checked(bind(cv, "CVPixelBufferGetIOSurface", P, P)(m.pixel), own=False)
        self.dest = m.checked(
            method("newTextureWithDescriptor:iosurface:plane:", P, P, P, Long)(
                dev, texdesc, surf, 0
            )
        )
        self.dev = dev
        self.allocate = method("newBufferWithLength:options:", P, Long, Long)
        self.axes = m.checked(self.allocate(dev, 48 * size, 0))
        self.src = None
        self.capacity = 0
        m.resources.callback(self._release_upload)
        self.last = None

    def _release_upload(self):
        if self.src:
            method("release", None)(self.src)
            self.src = None

    def __call__(self, m, arr, bgr, w, h):
        ih, iw = arr.shape[:2]
        if self.last != (ih, iw):
            # Each channel has its own horizontal rounding at vector boundaries.
            a, b, t = _axis(iw, w, True)
            self.rows = None
            length = arr.nbytes
            if length > 24 * m.imgsz**2:
                self.rows, (y, z, f) = _row_pairs(ih, h)
                length = len(self.rows) * 3 * iw
            else:
                y, z, f = _axis(ih, h, False)
            if length > self.capacity:
                self._release_upload()
                self.capacity = max(length, 12 * m.imgsz**2)
                self.src = m.checked(self.allocate(self.dev, self.capacity, 0), own=False)
                self.ptr = send(self.src, "contents")
            if self.rows is not None:
                buf = (c.c_ubyte * length).from_address(self.ptr)
                self.upload = np.frombuffer(buf, np.uint8).reshape(-1, iw, 3)
            axes = np.empty((3 * w + h, 3), np.int32)
            axes[: 3 * w] = np.column_stack([a, b, t])
            axes[3 * w :] = np.column_stack([y * 3 * iw, z * 3 * iw, f])
            c.memmove(send(self.axes, "contents"), axes.ctypes.data, axes.nbytes)
            self.last = ih, iw
        if self.rows is None:
            c.memmove(self.ptr, arr.ctypes.data, arr.nbytes)
        else:
            np.take(arr, self.rows, axis=0, out=self.upload, mode="clip")

        cfg = (U * 4)(m.imgsz, w, h, bgr)
        cb = send(self.queue, "commandBuffer")
        enc = send(cb, "computeCommandEncoder")
        method("setComputePipelineState:", None)(enc, self.pipeline)
        method("setBuffer:offset:atIndex:", None, P, Long, Long)(enc, self.src, 0, 0)
        method("setBytes:length:atIndex:", None, P, Long, Long)(enc, cfg, 16, 1)
        method("setBuffer:offset:atIndex:", None, P, Long, Long)(enc, self.axes, 0, 2)
        method("setTexture:atIndex:", None, P, Long)(enc, self.dest, 0)
        method("dispatchThreads:threadsPerThreadgroup:", None, Dim, Dim)(
            enc, Dim(m.imgsz, m.imgsz, 1), Dim(32, 8, 1)
        )
        method("endEncoding", None)(enc)
        method("commit", None)(cb)
        method("waitUntilCompleted", None)(cb)
        if method("status", Long)(cb) != 4:
            raise RuntimeError("Metal command failed")
