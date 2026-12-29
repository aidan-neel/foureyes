"""CUDA source compiled in memory for the optional Torch backend."""

from ._tf32 import SOURCE as _TF32
from ._tiles import SOURCE as _TILES
from ._transpose import SOURCE as _TRANSPOSE

_COMMON = b"""
__device__ float as_float(unsigned short bits) {
    float x;
    asm("cvt.f32.f16 %0,%1;" : "=f"(x) : "h"(bits));
    return x;
}

__device__ unsigned as_half(float y) {
    unsigned short result;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(result) : "f"(y));
    return result;
}

__device__ unsigned silu(unsigned short bits) {
    float x = as_float(bits);
    // The fast intrinsics round two half inputs differently on Ampere.
    // _kernel checks the corrected result exhaustively on the current device.
    unsigned y = as_half(__fdividef(x, 1.f + __expf(-x)));
    return bits == 0xc173 ? 0xb15d : bits == 0xc4ec ? 0xa88f : y;
}

// inv = floor((2^31-1)/width). For i < 2^31 the estimate can
// undershoot by at most one, including when width is one.
__device__ int quotient(unsigned i, int width, int inv) {
    unsigned q = __umulhi(2u*i, inv);
    return q + (i - q*width >= width);
}

#if __CUDA_ARCH__ >= 800
__device__ void product(uint4 a, unsigned b0, unsigned b1, float4 &s) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(s.x),"+f"(s.y),"+f"(s.z),"+f"(s.w)
            : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b0),"r"(b1));
}

#endif

__device__ unsigned normalize(unsigned short bits, float4 p, int activation) {
    float value = __fmul_rn(__fsub_rn(as_float(bits), p.x), p.y);
    // PyTorch materializes the normalized half before the activation.
    unsigned h = as_half(__fmaf_rn(value, p.z, p.w));
    if (activation == 1) return silu(h);
    if (activation == 2 && (h & 32768) && (h & 32767) <= 31744) return 0;
    return h;
}
"""

_SOURCE = (
    _COMMON
    + b"""
__device__ unsigned add_bias(unsigned x, unsigned bias) {
    unsigned val;
    asm("add.rn.f16x2 %0,%1,%2;" : "=r"(val) : "r"(x), "r"(bias));
    return val;
}

__device__ unsigned pair(unsigned x, unsigned bias) {
    unsigned val = add_bias(x, bias);
    return (silu(val >> 16) << 16) | silu(val & 65535);
}

// Four adjacent pixels share the filter and most of the input window.
// Keep two FP32 sums per pixel and round before adding the FP16 bias.
template<int K> __device__ void depthwise(const unsigned *x, const unsigned *w,
        const unsigned *bias, unsigned *out, int n, int c, int h, int fuse) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int ch = i%c, x0 = ((i/c)%(h/4))*4-K/2, y0 = i/(c*(h/4))-K/2;
    float low[4] = {0}, high[4] = {0};
    #pragma unroll
    for (int dy = 0; dy < K; ++dy) {
        unsigned vals[K+3];
        #pragma unroll
        for (int dx = 0; dx < K+3; ++dx) {
            bool valid = unsigned(x0+dx) < h && unsigned(y0+dy) < h;
            vals[dx] = valid ? x[((y0+dy)*h+x0+dx)*c+ch] : 0;
        }
        #pragma unroll
        for (int dx = 0; dx < K; ++dx) {
            unsigned f = w[(dy*K+dx)*c+ch];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                unsigned v = vals[dx+t];
                low[t] += as_float(v)*as_float(f);
                high[t] += as_float(v>>16)*as_float(f>>16);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        unsigned y = as_half(low[t]) | (as_half(high[t])<<16);
        out[4*(i-ch)+ch+t*c] = fuse ? pair(y,bias[ch]) : add_bias(y,bias[ch]);
    }
}

extern "C" __global__ void depth3(const unsigned *x, const unsigned *w,
        const unsigned *bias, unsigned *out, int n, int c, int h, int fuse) {
    depthwise<3>(x,w,bias,out,n,c,h,fuse);
}

extern "C" __global__ void depth7(const unsigned *x, const unsigned *w,
        const unsigned *bias, unsigned *out, int n, int c, int h, int fuse) {
    depthwise<7>(x,w,bias,out,n,c,h,fuse);
}

__device__ unsigned leaky(unsigned short bits) {
    float x = as_float(bits);
    return as_half(x > 0.f ? x : x * .1f);
}

extern "C" __global__ void bias_leaky(uint2 *src, const unsigned *bias, uint2 *out,
        int n, int width, int inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int ch = (i - quotient(i, width, inv)*width)*2;
    uint2 v = src[i];
    v.x = add_bias(v.x, bias[ch]);
    v.y = add_bias(v.y, bias[ch+1]);
    // Out-of-place LeakyReLU can leave the preactivation visible to a skip connection.
    if (src != out) src[i] = v;
    out[i] = make_uint2(leaky(v.x) | (leaky(v.x >> 16) << 16),
                        leaky(v.y) | (leaky(v.y >> 16) << 16));
}

extern "C" __global__ void bias_leaky8(uint4 *src, const uint4 *bias, uint4 *out,
        int n, int width, int inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint4 a = src[i], b = bias[i - quotient(i,width,inv)*width], result;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        unsigned v = add_bias(((unsigned*)&a)[j], ((unsigned*)&b)[j]);
        ((unsigned*)&a)[j] = v;
        ((unsigned*)&result)[j] = leaky(v) | (leaky(v >> 16) << 16);
    }
    if (src != out) src[i] = a;
    out[i] = result;
}

template<class T> __device__ void norm_plane(const T *src, const float4 *stats, T *dst,
        int n, int width, int inv, int activation) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = stats[quotient(i, width, inv)];
    T v = src[i], result;
    const unsigned short *a = (const unsigned short *)&v;
    unsigned short *b = (unsigned short *)&result;
    #pragma unroll
    for (int j = 0; j < sizeof(T)/2; ++j) b[j] = normalize(a[j], p, activation);
    dst[i] = result;
}

extern "C" __global__ void norm1(const unsigned short *x, const float4 *p, unsigned short *out,
        int n, int width, int inv, int act) {
    norm_plane(x, p, out, n, width, inv, act);
}

extern "C" __global__ void norm2(const unsigned *x, const float4 *p, unsigned *out,
        int n, int width, int inv, int act) {
    norm_plane(x, p, out, n, width, inv, act);
}

extern "C" __global__ void norm4(const uint2 *x, const float4 *p, uint2 *out,
        int n, int width, int inv, int act) {
    norm_plane(x, p, out, n, width, inv, act);
}

extern "C" __global__ void norm8(const uint4 *x, const float4 *p, uint4 *out,
        int n, int width, int inv, int act) {
    norm_plane(x, p, out, n, width, inv, act);
}

__device__ float normalize_float(float x, float4 p, int activation) {
    float d = __fmul_rn(__fsub_rn(x, p.x), p.y);
    float y = __fmaf_rn(d, p.z, p.w);
    if (activation == 1) y = y / (1.f + expf(-y));
    if (activation == 2 && y <= 0) y = 0;
    return y;
}

extern "C" __global__ void norm_float(const float4 *src, const float4 *stats,
        float4 *dst, int n, int width, int inv, int activation) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = stats[quotient(i, width, inv)];
    float4 v = src[i];
    float *a = (float *)&v;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        a[j] = normalize_float(a[j], p, activation);
    }
    dst[i] = v;
}

extern "C" __global__ void norm_add(const float4 *src, const float4 *stats, float4 *dst,
        const float4 *skip, int n, int width, int inv, int activation) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float4 p = stats[quotient(i, width, inv)];
    float4 v = src[i], r = skip[i];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = normalize_float(((float *)&v)[j], p, activation);
        ((float *)&v)[j] = __fadd_rn(a, ((float *)&r)[j]);
    }
    dst[i] = v;
}

extern "C" __global__ void norm_pixel(const unsigned *src, const float4 *stats,
        unsigned *dst, int n, int width, int inv, int activation) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int ch = (i - quotient(i, width, inv)*width)*2;
    unsigned v = src[i];
    dst[i] = normalize(v, stats[ch], activation)
           | (normalize(v >> 16, stats[ch+1], activation) << 16);
}

extern "C" __global__ void direct(unsigned *x, const unsigned *bias, int n, int c, int inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = pair(x[i], bias[i - quotient(i, c, inv)*c]);
}

extern "C" __global__ void direct4(uint2 *x, const uint2 *bias, int n, int c, int inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint2 v = x[i], b = bias[i - quotient(i, c, inv)*c];
    x[i] = make_uint2(pair(v.x,b.x), pair(v.y,b.y));
}

extern "C" __global__ void direct8(uint4 *x, const uint4 *bias, int n, int c, int inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint4 v = x[i], b = bias[i - quotient(i, c, inv)*c];
    x[i] = make_uint4(pair(v.x,b.x), pair(v.y,b.y), pair(v.z,b.z), pair(v.w,b.w));
}

extern "C" __global__ void activate(unsigned *x, const unsigned *bias,
                                    const unsigned short *table, int n, int c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned val;
    asm("add.rn.f16x2 %0, %1, %2;" : "=r"(val) : "r"(x[i]), "r"(bias[i%c]));
    x[i] = (unsigned(table[val >> 16]) << 16) | table[val & 65535];
}

__device__ void expand_plane(const uint2 *src, uint4 *out, int i, int pitch, int inv, int fp32) {
    uint2 v = src[i];
    uint4 p = fp32 ? make_uint4(v.x, v.x, v.y, v.y)
                   : make_uint4(__byte_perm(v.x,0,0x1010), __byte_perm(v.x,0,0x3232),
                                __byte_perm(v.y,0,0x1010), __byte_perm(v.y,0,0x3232));
    int j = i + quotient(i, pitch, inv)*pitch;
    out[j] = out[j+pitch] = p;
}

extern "C" __global__ void plane2(const uint2 *src, uint4 *out,
        int n, int pitch, int inv, int fp32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    expand_plane(src, out, i, pitch, inv, fp32);
}

extern "C" __global__ void expand_join(const uint2 *low, const uint4 *high, uint4 *out,
        int n, int limit, int pitch, int inv, int fp32) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i < limit) expand_plane(low, out, i, pitch, inv, fp32);
    else out[i+limit] = high[i-limit];
}

extern "C" __global__ void pixel_join(const uint4 *low, const uint4 *high, uint4 *out,
        int n, int limit, int a, int b, int w, int ia, int ib, int iw) {
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    if (i >= limit) {
        int j = i-limit;
        out[j+(quotient(j,b,ib)+1)*a] = high[j];
        return;
    }
    int pixel = quotient(i,a,ia), stride = a+b;
    int j = 2*(pixel+quotient(pixel,w,iw)*w)*stride+i-pixel*a;
    uint4 v = low[i];
    out[j] = out[j+stride] = out[j+2*w*stride] = out[j+(2*w+1)*stride] = v;
}

extern "C" __global__ void expand2(const uint4 *src, uint4 *dst, int n, int row, int channels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint4 value = src[i];
    int pos = 2*i - i%channels + 2*(i/row)*row;
    dst[pos] = dst[pos + channels] = value;
    dst[pos + 2*row] = dst[pos + 2*row + channels] = value;
}

__device__ unsigned avg(unsigned short a, unsigned short b, unsigned short c, unsigned short d) {
    // PyTorch starts the sum at +0 even when all four inputs are -0.
    float sum = __fadd_rn(0.f, as_float(a));
    return as_half((sum + as_float(b) + as_float(c) + as_float(d)) * 0.25f);
}

extern "C" __global__ void mean2(const unsigned short *src, unsigned short *out,
        int n, int w, int h, int inv, int step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = step == 1 ? i + quotient(i,w-1,inv) + i/((w-1)*(h-1))*w
                      : 2*i + quotient(i,w/2,inv)*w;
    out[i] = avg(src[j], src[j+1], src[j+w], src[j+w+1]);
}

extern "C" __global__ void average(const unsigned *x, unsigned *y, int n, int c, int w) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = i + (i / ((w-1)*c))*c;
    unsigned a = x[j], b = x[j+c], d = x[j+w*c], e = x[j+(w+1)*c];
    y[i] = (avg(a>>16, b>>16, d>>16, e>>16) << 16) | avg(a, b, d, e);
}

#if __CUDA_ARCH__ >= 800
__device__ unsigned greater(unsigned a, unsigned b) {
    unsigned v;
    asm("max.NaN.f16x2 %0,%1,%2;" : "=r"(v) : "r"(a), "r"(b));
    return v;
}

extern "C" __global__ void maximum(const uint4 *x, unsigned short *out, int n, int c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int row = i / 8, lane = i % 8;
    unsigned v = 0xfc00fc00;  // Two negative infinities.
    for (int ch = lane; ch < c; ch += 8) {
        uint4 a = x[row*c + ch];
        v = greater(v, greater(greater(a.x, a.y), greater(a.z, a.w)));
    }
    #pragma unroll
    for (int k = 4; k > 0; k >>= 1) v = greater(v, __shfl_xor_sync(0xffffffff, v, k));
    if (!lane) out[row] = greater(v, v >> 16);
}

// PyTorch keeps the first maximum on ties and the last NaN in scan order.
__device__ unsigned select_max(unsigned a, unsigned b) {
    unsigned gt, nan;
    asm("set.gt.u32.f16x2 %0,%1,%2;" : "=r"(gt) : "r"(b), "r"(a));
    asm("set.nan.u32.f16x2 %0,%1,%1;" : "=r"(nan) : "r"(b));
    unsigned mask = gt | nan;
    return (b & mask) | (a & ~mask);
}

extern "C" __global__ void stride3(const unsigned short *src, unsigned short *out,
        int n, int w, int h, int inv, int inv2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int row = quotient(i,w,inv), x = i-row*w, ch = quotient(row,h,inv2), y = row-ch*h;
    int pitch = 2*w-1;
    int j = (ch*(2*h-1)+2*y)*pitch+2*x;
    unsigned a = 0xfc00;
    #pragma unroll
    for (int r = -1; r <= 1; r++) {
        int k = j + ((!y && r<0) || (y==h-1 && r>0) ? 0 : r*pitch);
        unsigned b = src[k-int(x>0)], d = src[k], e = src[k+int(x<w-1)];
        a = select_max(a, select_max(b, select_max(d,e)));
    }
    out[i] = a;
}

extern "C" __global__ void stride2(const unsigned *src, unsigned short *out,
        int n, int w, int inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = i + quotient(i,w,inv)*w;
    unsigned a = src[j], b = src[j+w];
    out[i] = select_max(select_max(a,a>>16), select_max(b,b>>16));
}

extern "C" __global__ void horizontal5(const unsigned short *src, unsigned short *out,
        int n, int w, int inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = i - quotient(i, w, inv)*w;
    unsigned a = src[i-min(2,j)], b = src[i-min(1,j)], c = src[i];
    unsigned d = src[i+min(1,w-1-j)], e = src[i+min(2,w-1-j)];
    out[i] = select_max(select_max(a,b), select_max(c, select_max(d,e)));
}

extern "C" __global__ void pool2(const unsigned *src, unsigned *dst,
        int n, int channels, int pitch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int pos = 2*i - i%channels + (i / (pitch/2))*pitch;
    int next = pos + pitch;
    dst[i] = select_max(select_max(src[pos], src[pos+channels]),
                        select_max(src[next], src[next+channels]));
}

extern "C" __global__ void scan(const unsigned *src, unsigned *dst,
        int n, int size, int step, int radius) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int pos = (i / step) % size;
    int lo = -min(pos, radius), hi = min(size-1-pos, radius);
    unsigned v = src[i + lo*step];
    for (int d = lo+1; d <= hi; ++d) v = select_max(v, src[i + d*step]);
    dst[i] = v;
}

extern "C" __global__ void pool5(const unsigned *src, unsigned *dst, int n, int size, int step) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int pos = (i / step) % size;
    unsigned left = src[pos >= 1 ? i-step : i];
    unsigned right = src[pos+1 < size ? i+step : i];
    unsigned first = src[pos >= 2 ? i-2*step : (pos ? i-step : i)];
    unsigned last = src[pos+2 < size ? i+2*step : (pos+1 < size ? i+step : i)];
    unsigned value = select_max(select_max(first, left),
                                select_max(src[i], select_max(right, last)));
    dst[i] = value;
}
#endif

extern "C" __global__ void join(const uint4 *a, const uint4 *b, const uint4 *c, const uint4 *d,
        uint4 *dst, int n, int width, int ca, int cb, int cc,
        int sa, int sb, int sc, int sd, int inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int pixel = quotient(i, width, inv), ch = i - pixel*width;
    const uint4 *src;
    if (ch < ca) src = a + pixel*sa + ch;
    else if (ch < ca+cb) src = b + pixel*sb + (ch-ca);
    else if (ch < ca+cb+cc) src = c + pixel*sc + (ch-ca-cb);
    else src = d + pixel*sd + (ch-ca-cb-cc);
    dst[i] = *src;
}

typedef unsigned short pixel;
extern "C" __global__ void gather(const long long *ids, pixel *dst,
        const pixel *a, const pixel *b, const pixel *c, const pixel *d,
        const pixel *e, const pixel *f, const pixel *g, const pixel *h,
        int n, int box, int width, int end0, int end1, int end2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int row = ids[i / width], ch = i % width;
    if (row < 0) { dst[i] = 0; return; }
    bool cls = ch >= box;
    const pixel *src;
    if (row < end0) src = cls ? e : a;
    else if (row < end1) { src = cls ? f : b; row -= end0; }
    else if (row < end2) { src = cls ? g : c; row -= end1; }
    else { src = cls ? h : d; row -= end2; }
    dst[i] = src[cls ? row * (width - box) + ch - box : row * box + ch];
}

__device__ int mix(int a, int b, int fraction) {
    return a + (((b - a) * fraction + 32768) >> 16);
}

extern "C" __global__ void compact(const unsigned char *src, unsigned short *dst,
        int n, int width, int rows, int stride, int swap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int row = i / width, col = i % width;
    int start = (row*rows*width + col)*rows*4;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        int a = start + (swap ? 2-k : k), v = src[a];
        if (rows == 2) {
            int b = a + width*8;
            int top = (v + src[a+3] + 1) >> 1, bot = (src[b] + src[b+3] + 1) >> 1;
            v = (top + bot + 1) >> 1;
        }
        dst[row*stride + col*3 + k] = as_half(v * (1.f / 255.f));
    }
}

extern "C" __global__ void resize(const unsigned char *src, unsigned short *dst,
        const long long *a, const long long *b, const int *frac,
        const long long *y, const long long *z, const int *t,
        int n, int width, int pitch, int stride, int swap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int row = i / width, col = i % width;
    int x = swap ? col + 2 - 2 * (col % 3) : col;
    int u = y[row] * pitch, v = z[row] * pitch;
    int top = mix(src[u+a[x]], src[u+b[x]], frac[x]);
    int bot = mix(src[v+a[x]], src[v+b[x]], frac[x]);
    float pixel = mix(top, bot, t[row]) * (1.f / 255.f);
    dst[row * stride + col] = as_half(pixel);
}
"""
    + _TRANSPOSE
    + _TILES
    + _TF32
)
