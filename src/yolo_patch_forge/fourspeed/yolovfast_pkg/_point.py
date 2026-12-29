"""Tensor Core 1×1 convolutions with exact FP16 normalization on CUDA."""

import torch

from ._cuda import _launcher


class Pointwise:
    def __init__(self, key, stats, act, pack=False):
        self.pack = pack
        self.key, self.stats, self.act = key, stats, act
        self.launch = None

    def __call__(self, x, w):
        if self.launch is None and not self._prepare(x, w):
            self.launch = None
            return None
        return self._run(x, w, self.act)

    def _run(self, x, w, act):
        y = torch.empty(self.shape, dtype=x.dtype, device=x.device, memory_format=self.format)
        self.launch((x, w, self.stats, y), *self.params, act)
        return y

    def _prepare(self, x, w):
        if (
            x.ndim != 4
            or x.size(0) != 1
            or not x.is_cuda
            or torch.cuda.get_device_capability(x.device)[0] < 8
            or any(
                t.dtype != torch.half
                or not t.is_contiguous()
                or t.data_ptr() % 16
                or not 0 < t.numel() < 2**31
                for t in (x, w)
            )
        ):
            return False
        c, k = w.shape[:2]
        area = x.size(2) * x.size(3)
        if (
            w.shape != (c, x.size(1), 1, 1)
            or c % 32
            or k % 32
            or area % 64
            or area < 1600
            or not 0 < c * area < 2**31
        ):
            return False
        if self.pack:
            if c % 64 or k > 384:
                return False
            tile = 64
        elif area >= 6400 and c % 128 == 0 and k >= 160:
            tile = 128
        elif k > 384 or (c % 64 and k > 192):
            return False
        elif c % 64 or (area <= 1600 and c <= 128) or (area <= 6400 and c <= 64):
            tile = 32
        else:
            tile = 64
        grids = area // 64
        blocks = (c // tile) * grids
        if self.pack:
            grids = c // 64
        self.params = (256 * blocks, k // 8, area, c, grids, (2**31 - 1) // grids)
        self.format = torch.channels_last if self.pack else torch.contiguous_format
        self.shape = (1, c, x.size(2), x.size(3))
        name = b"point_pack" if self.pack else f"point_n{tile}".encode()
        self.launch = _launcher(x.get_device(), name)
        # cuDNN may use a different reduction order. Inspect the convolution
        # before any normalization, activation or downstream clipping.
        gen = torch.Generator(device=x.device).manual_seed(51)
        for scale in (None, 1.0, 16.0):
            image = x if scale is None else torch.empty_like(x).normal_(std=scale, generator=gen)
            ref = torch.ops.aten.conv2d.default(image, w)
            actual = self._run(image, w, -1)
            layout = ref.is_contiguous() if self.pack else ref.stride() == actual.stride()
            if not layout or not torch.equal(ref.view(torch.short), actual.view(torch.short)):
                return False
        return True


SOURCE = rb"""
__device__ unsigned shptr(const void *p) {
    return (unsigned)__cvta_generic_to_shared(p);
}

template<bool Trans> __device__ uint4 read4(const uint4 *p) {
    uint4 a;
    if (Trans)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "r"(shptr(p)));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(a.x),"=r"(a.y),"=r"(a.z),"=r"(a.w) : "r"(shptr(p)));
    return a;
}

__device__ void product(uint4 a, unsigned b0, unsigned b1, float4 &s) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(s.x),"+f"(s.y),"+f"(s.z),"+f"(s.w)
            : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}

// Permute 16-byte vectors so the eight rows of a matrix load hit distinct banks.
template<int Pitch> __device__ int index(int r, int c) {
    return r*Pitch + (c ^ ((Pitch==4 ? r/2 : r) & (Pitch-1)));
}

__device__ void fetch16(uint4 *dst, const uint4 *src) {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;" :: "r"(shptr(dst)), "l"(src));
}

template<int M, bool Pack> __device__ void stage(uint4 *sm, const uint4 *weights,
        const uint4 *image, int k, int pitch, int offset) {
    uint4 *a = Pack ? sm+M*4 : sm;
    uint4 *b = Pack ? sm : sm+M*4;
    #pragma unroll
    for (int i=threadIdx.x; i<M*4; i+=256)
        fetch16(a+index<4>(i/4,i%4), weights+i/4*k+offset+i%4);
    int i = threadIdx.x;
    fetch16(b+index<8>(i/8,i%8), image+(offset*8+i/8)*pitch+i%8);
    asm volatile("cp.async.commit_group;");
}

// Alternate two buffers so the next 32 input channels load while the current
// tile runs. Swapping the operands produces pixels directly for a packed consumer.
template<int M, int W, bool Pack> __device__ void point(const uint4 *x, const uint4 *weight,
        const float4 *stats, unsigned *out, int k, int pixels, int channels,
        int grids, int inv, int act) {
    constexpr int D = (M+64)*4, H = M/W, L = 64/(8/W);
    static_assert(!Pack || M==64, "packed output requires a square tile");
    __shared__ uint4 sm[2*D];
    int warp = threadIdx.x/32, lane = threadIdx.x%32;
    int row = quotient(blockIdx.x,grids,inv), col = blockIdx.x-row*grids;
    int mr = (warp%W)*H, nc = (warp/W)*L;
    weight += (Pack ? col : row)*M*k;
    x += (Pack ? row : col)*8;
    int width = Pack ? channels : pixels;
    float4 acc[H/16][L/8] = {};
    stage<M,Pack>(sm, weight, x, k, pixels/8, 0);
    for (int t=0; t<k; t+=4) {
        int off = ((t/4)&1)*D;
        uint4 *a = sm+off, *b = a+M*4;
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (t+4<k) stage<M,Pack>(sm+D-off, weight, x, k, pixels/8, t+4);
        #pragma unroll
        for (int j=0; j<4; j+=2) {
            uint4 left[H/16], right[L/16];
            #pragma unroll
            for (int r=0; r<H/16; ++r) {
                if (Pack)
                    left[r] = read4<true>(a+index<8>(j*8+lane%8+lane/16*8,mr/8+2*r+lane/8%2));
                else
                    left[r] = read4<false>(a+index<4>(mr+r*16+lane%16,j+lane/16));
            }
            #pragma unroll
            for (int c=0; c<L/16; ++c) {
                if (Pack)
                    right[c] = read4<false>(b+index<4>(nc+c*16+lane%8+lane/16*8,j+lane/8%2));
                else
                    right[c] = read4<true>(b+index<8>(j*8+lane%16,nc/8+c*2+lane/16));
            }
            #pragma unroll
            for (int r=0; r<H/16; ++r) {
                #pragma unroll
                for (int c=0; c<L/16; ++c) {
                    product(left[r],right[c].x,right[c].y,acc[r][c*2]);
                    product(left[r],right[c].z,right[c].w,acc[r][c*2+1]);
                }
            }
        }
    }
    #pragma unroll
    for (int r=0; r<H/16; ++r) {
        #pragma unroll
        for (int c=0; c<L/8; ++c) {
            int m = row*M+mr+r*16+lane/4, n = col*64+nc+c*8+(lane%4)*2;
            float4 v = acc[r][c];
            #pragma unroll
            for (int i=0; i<2; ++i) {
                unsigned lo = as_half(i?v.z:v.x), hi = as_half(i?v.w:v.y);
                if (act>=0) {
                    lo = normalize(lo, stats[Pack ? n : m+i*8], act);
                    hi = normalize(hi, stats[Pack ? n+1 : m+i*8], act);
                }
                out[((m+i*8)*width+n)/2] = lo | (hi<<16);
            }
        }
    }
}

#define POINT(NAME, M, W, PACK) \
extern "C" __global__ void NAME(const uint4 *x, const uint4 *w, const float4 *s, \
        unsigned *out, int count, int k, int pixels, int c, int g, int inv, int act) { \
    point<M,W,PACK>(x,w,s,out,k,pixels,c,g,inv,act); \
}
POINT(point_n32, 32, 2, false)
POINT(point_n64, 64, 2, false)
POINT(point_n128, 128, 4, false)
POINT(point_pack, 64, 2, true)
"""
