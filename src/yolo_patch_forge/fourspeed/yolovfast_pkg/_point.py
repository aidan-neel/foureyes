"""Tensor Core 1×1 convolutions with checked normalization on CUDA."""

import torch

from ._cuda import _launcher, _packed
from ._projection import partial
from ._tf32 import prepare_float
from ._uses import pitches


def _small_tile(c, k, joined):
    # Streaming many different layers changes the crossover relative to
    # repeating the same input and weights in cache.
    if (k <= 192 and c < 256) or (joined and k == 256 and c == 128):
        return 32, 64, 256
    if c % 64:
        return None
    if c >= 768 and k >= 1536:
        return 64, 64, 128
    if 256 <= c <= 512 and k <= (2 * c if joined else c):
        return 64, 32, 256
    return None


class Pointwise:
    def __init__(self, key, stats, act, pack=False):
        self.pack = pack
        self.key, self.stats, self.act = key, stats, act
        self.launch = None
        self.partial = None

    def __call__(self, x, w, parts=None):
        if self.launch is None and not self._prepare(x, w, parts):
            self.launch = None
            return None
        if self.partial is not None:
            return self.partial(parts or x, self.act)
        return self._run(parts or x, w, self.act)

    def _run(self, x, w, act):
        y = torch.empty(self.shape, dtype=w.dtype, device=w.device, memory_format=self.format)
        images = x if self.sizes else (x,)
        if self.sizes and not self.expand:
            images += (x[0],) * (4 - len(x))
        self.launch((*images, w, self.stats, y), *self.params, act)
        return y

    def _prepare(self, x, w, parts):
        if w.dtype == torch.float:
            return prepare_float(self, x, w, parts)
        if (
            x.ndim != 4
            or x.size(0) != 1
            or not x.is_cuda
            or torch.cuda.get_device_capability(x.device)[0] < 8
            or not w.is_contiguous()
            or any(
                t.dtype != torch.half or t.data_ptr() % 16 or not 0 < t.numel() < 2**31
                for t in (x, w)
            )
        ):
            return False
        c, k = w.shape[:2]
        area = x.size(2) * x.size(3)
        if not self.pack and (k % 32 or c % 32):
            self.partial = partial(x, w, self.stats, parts)
            if self.partial is None:
                return False
            self.sizes = self.partial.sizes
            self.strides = ()
            self.launch = self.partial.launch
            return True
        grid = area in (49, 196, 784) and not self.pack and x.is_contiguous()
        if (
            w.shape != (c, x.size(1), 1, 1)
            or c % 32
            or k % 32
            or (area % 8 and not grid)
            or not 0 < c * area < 2**31
        ):
            return False
        pixels = not x.is_contiguous()
        small = area < 1600
        wide = (
            area == 1600
            and k > 384
            and c % 64 == 0
            and not self.pack
            and not pixels
            and (parts is not None or (c >= 512 and k < 2 * c) or (c == 128 and k >= 768))
        )
        span, threads = 64, 256
        if grid:
            if k > 384 or (parts and parts[0].shape[2:] != x.shape[2:]):
                return False
            if area == 49 and not parts and k >= 192 and (c != 128 and c < 512):
                return False
            tile, span, threads = 32, 32, 128
        elif small:
            choice = _small_tile(c, k, parts is not None)
            if (
                choice is None
                or pixels
                or self.pack
                or not 256 <= area <= 576
                or (parts and parts[0].shape[2:] != x.shape[2:])
            ):
                return False
            tile, span, threads = choice
        elif area % 64:
            return False
        elif pixels:
            if not _packed(x) or self.pack or not k <= x.stride(3) <= 4 * k or k > 768:
                return False
            tile = 32 if c % 64 else 64
        elif self.pack:
            if c % 64 or k > 384:
                return False
            tile = 64
        elif area >= 6400 and c % 128 == 0 and k >= (128 if area >= 25600 else 160):
            tile = 128
        elif wide:
            tile, threads = 64, 128
        elif k > 384 or (c % 64 and k > 192):
            return False
        elif c % 64 or (area <= 1600 and c <= 128) or (area <= 6400 and c <= 64):
            tile = 32
        else:
            tile = 64
        if pixels or self.pack:
            grids, rows = c // tile, area // 64
            self.format = torch.channels_last
            name = f"point_c{tile}".encode() if pixels else b"point_pack"
        else:
            grids, rows = (area + span - 1) // span, c // tile
            self.format = torch.contiguous_format
            name = f"point_n{tile}".encode()
        pitch = x.stride(3) if pixels else area
        self.params = (
            threads * rows * grids,
            k // 8,
            area,
            c,
            pitch if grid else pitch // 8,
            grids,
            (2**31 - 1) // grids,
        )
        self.shape = (1, c, x.size(2), x.size(3))
        self.sizes = None
        self.expand = bool(parts and parts[0].shape[2:] != x.shape[2:])
        if parts:
            self.sizes = tuple(x.size(1) for x in parts)
            self.strides = pitches(parts, pixels)
            if pixels:
                name = f"point_pixel{tile}".encode()
                self.params += tuple(sum(self.sizes[:j]) // 8 for j in (1, 2, 3))
                self.params += self.strides + (0,) * (4 - len(parts))
            elif self.expand:
                width = x.size(3) // 8
                name = f"point_up{tile}".encode()
                self.params += (self.sizes[0], width, (2**31 - 1) // width)
            else:
                name = b"point_jpack" if self.pack else f"point_j{tile}".encode()
                self.params += tuple(sum(self.sizes[:j]) for j in (1, 2, 3))
        if grid:
            name = b"point_gridj" if parts else b"point_grid"
        elif small:
            prefix = "sj" if parts else "s"
            name = f"point_{prefix}{tile}x{span}".encode()
        elif wide:
            name = b"point_wup64" if self.expand else b"point_wj64" if parts else b"point_w64"
        self.launch = _launcher(x.get_device(), name, threads)
        # cuDNN may use a different reduction order. Inspect the convolution
        # before any normalization, activation or downstream clipping.
        gen = torch.Generator(device=x.device).manual_seed(51)
        for scale in (None, 1.0, 16.0):
            image = x
            if scale is not None:
                image = torch.empty_strided(x.shape, x.stride(), device=x.device, dtype=x.dtype)
                image.normal_(std=scale, generator=gen)
            sources = image
            if parts:
                sources = parts if scale is None else image.split(self.sizes, dim=1)
                if pixels and scale is not None:
                    sources = tuple(
                        torch.empty_strided(
                            t.shape, t.stride(), device=t.device, dtype=t.dtype
                        ).copy_(v)
                        for t, v in zip(parts, sources, strict=True)
                    )
                if self.expand and scale is not None:
                    expanded, high = sources
                    low = expanded[:, :, ::2, ::2].contiguous()
                    expanded.copy_(low.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3))
                    sources = low, high
            ref = torch.ops.aten.conv2d.default(image, w)
            actual = self._run(sources, w, -1)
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

// Permute 16-byte vectors so the eight rows of a matrix load hit distinct banks.
template<int Pitch> __device__ int index(int r, int c) {
    return r*Pitch + (c ^ ((Pitch==4 ? r/2 : r) & (Pitch-1)));
}

__device__ void fetch16(uint4 *dst, const uint4 *src) {
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;" :: "r"(shptr(dst)), "l"(src));
}

enum Layout { Planes, PackedOutput, ChannelsLast };

enum Input { Dense, Joined, Expanded, Grid, GridJoin, Head, Rolled, Tail, TailJoin };
// Head and the following variants use padded filter rows and must mask both tails.
struct Sources {
    const uint4 *b,*c,*d;
    int i,j,k,base,sa,sb,sc,sd;
};

template<int M, int N, Layout Mode, Input Join, int Threads, bool Edge>
__device__ void stage(uint4 *sm, const uint4 *weights,
        const uint4 *image, int k, int pitch, int offset, Sources parts) {
    // Some cuDNN kernels accumulate the incomplete K tile first.
    if (Join==Rolled || ((Join==Tail || Join==TailJoin) && parts.sb))
        offset = offset ? offset-4 : k-4;
    constexpr bool pack = Mode!=Planes;
    uint4 *a = pack ? sm+M*4 : sm;
    uint4 *b = pack ? sm : sm+M*4;
    #pragma unroll
    for (int i=threadIdx.x; i<(pack ? N : M)*4; i+=Threads)
        fetch16(a+index<4>(i/4,i%4), weights+i/4*k+offset+i%4);
    int i = threadIdx.x;
    if (Mode==ChannelsLast && Join==Joined) {
        int ch=offset+i%4, pix=parts.base+i/4;
        const uint4 *p=ch<parts.i ? image+pix*parts.sa+ch :
            ch<parts.j ? parts.b+pix*parts.sb+ch-parts.i :
            ch<parts.k ? parts.c+pix*parts.sc+ch-parts.j :
                         parts.d+pix*parts.sd+ch-parts.k;
        fetch16(b+index<4>(i/4,i%4),p);
    } else if (Mode==ChannelsLast)
        fetch16(b+index<4>(i/4,i%4), image+i/4*pitch+offset+i%4);
    else if (Join==Expanded) {
        #pragma unroll
        for (int slot=0;slot<256/Threads;++slot) {
            int t=i+slot*Threads;
            int ch=offset*8+t/8, p=parts.base+t%8;
            uint4 *dst=b+index<8>(t/8,t%8);
            if (ch<parts.i) {
                // The low-resolution row advances on alternate output rows.
                int row=quotient(p,parts.j,parts.k);
                uint2 v=((const uint2*)image)[ch*(pitch/2)+p-((row+1)/2)*parts.j];
                *dst=make_uint4((v.x&65535)*65537u,(v.x>>16)*65537u,
                                (v.y&65535)*65537u,(v.y>>16)*65537u);
            } else fetch16(dst, parts.b+(ch-parts.i)*pitch+p);
        }
    } else if (Join==Grid || Join==GridJoin) {
        int ch=offset*8+i/4, pos=parts.base*8+i%4*8;
        const unsigned short *src;
        if (Join==Grid || ch<parts.i) src=(const unsigned short*)image+ch*pitch;
        else if (ch<parts.j) src=(const unsigned short*)parts.b+(ch-parts.i)*pitch;
        else if (ch<parts.k) src=(const unsigned short*)parts.c+(ch-parts.j)*pitch;
        else src=(const unsigned short*)parts.d+(ch-parts.k)*pitch;
        int r=pos<pitch?pos:0;
        uint4 v;
        if (pitch%4==0) {
            auto p=(const uint2 *)(src+r);
            uint2 a=p[0], h=r+4<pitch?p[1]:make_uint2(0,0);
            v=make_uint4(a.x,a.y,h.x,h.y);
        } else {
            #pragma unroll
            for(int q=0;q<8;++q)
                ((unsigned short*)&v)[q]=(r+q<pitch?src[r+q]:0);
        }
        b[index<4>(i/4,i%4)]=v;
    } else if (Edge || Threads<256) {
        constexpr int V=N/8;
        #pragma unroll
        for(int t=i; t<32*V; t+=Threads) {
            int ch=offset*8+t/V;
            const uint4 *p=(Join!=Joined && Join!=TailJoin) || ch<parts.i ? image+ch*pitch :
                ch<parts.j ? parts.b+parts.base+(ch-parts.i)*pitch :
                ch<parts.k ? parts.c+parts.base+(ch-parts.j)*pitch :
                             parts.d+parts.base+(ch-parts.k)*pitch;
            // Inactive columns still participate in the warp MMA. Read a
            // valid vector from this tile and suppress the final store.
            int vi=t%V;
            if(Edge && parts.base+vi>=pitch) vi=0;
            auto dst=b+index<V>(t/V,t%V);
            if ((Join>=Head) && ch>=parts.sa)
                *dst=make_uint4(0,0,0,0);
            else fetch16(dst,p+vi);
        }
    // Keep the unguarded loads separate. Sharing the tail loop changes
    // code generation even for full tiles on SM86.
    } else if (Join==Joined) {
        int ch=offset*8+i/8;
        const uint4 *p=ch<parts.i ? image+ch*pitch :
            ch<parts.j ? parts.b+parts.base+(ch-parts.i)*pitch :
            ch<parts.k ? parts.c+parts.base+(ch-parts.j)*pitch :
                         parts.d+parts.base+(ch-parts.k)*pitch;
        fetch16(b+index<8>(i/8,i%8), p+i%8);
    } else
        fetch16(b+index<8>(i/8,i%8), image+(offset*8+i/8)*pitch+i%8);
    asm volatile("cp.async.commit_group;");
}

// Alternate two buffers so the next 32 input channels load while the current
// tile runs. Swapping the operands produces pixels directly for a packed consumer.
template<int M, int N, int W, Layout Mode, Input Join=Dense, int Threads=256, bool Edge=false>
__device__ void point(const uint4 *x, const uint4 *weight,
        const float4 *stats, unsigned *out, int k, int pixels, int channels,
        int pitch, int grids, int inv, int act, Sources parts={}) {
    constexpr bool Pack = Mode!=Planes;
    constexpr int D = (M+N)*4, H = M/W, L = N/(Threads/32/W);
    static_assert((!Pack || M==64) && H%16==0 && L%16==0, "invalid point tile");
    __shared__ uint4 sm[2*D];
    int warp = threadIdx.x/32, lane = threadIdx.x%32;
    int row = quotient(blockIdx.x,grids,inv), col = blockIdx.x-row*grids;
    int mr = (warp%W)*H, nc = (warp/W)*L;
    weight += (Pack ? col*N : row*M)*k;
    parts.base=Pack ? row*8 : col*(N/8);
    if (Mode==ChannelsLast && Join==Joined) parts.base=row*M;
    else if (Join!=Expanded && Join!=Grid && Join!=GridJoin)
        x += Mode==ChannelsLast ? row*M*pitch : parts.base;
    int width = Pack ? channels : pixels;
    float4 acc[H/16][L/8] = {};
    stage<M,N,Mode,Join,Threads,Edge>(sm, weight, x, k, pitch, 0, parts);
    for (int t=0; t<k; t+=4) {
        int off = ((t/4)&1)*D;
        uint4 *a = sm+off, *b = a+M*4;
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        if (t+4<k) stage<M,N,Mode,Join,Threads,Edge>(sm+D-off, weight, x, k, pitch, t+4, parts);
        #pragma unroll
        for (int j=0; j<4; j+=2) {
            uint4 left[H/16], right[L/16];
            #pragma unroll
            for (int r=0; r<H/16; ++r) {
                if (Mode==PackedOutput)
                    left[r] = read4<true>(a+index<8>(j*8+lane%8+lane/16*8,mr/8+2*r+lane/8%2));
                else
                    left[r] = read4<false>(a+index<4>(mr+r*16+lane%16,j+lane/16));
            }
            #pragma unroll
            for (int c=0; c<L/16; ++c) {
                if (Pack)
                    right[c] = read4<false>(b+index<4>(nc+c*16+lane%8+lane/16*8,j+lane/8%2));
                else
                    right[c] = read4<true>(b+index<N/8>(j*8+lane%16,nc/8+c*2+lane/16));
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
            int m = row*M+mr+r*16+lane/4, n = col*N+nc+c*8+(lane%4)*2;
            if(Edge && n>=pixels) continue;
            float4 v = acc[r][c];
            #pragma unroll
            for (int i=0; i<2; ++i) {
                if ((Join>=Head) && m+i*8>=channels) continue;
                unsigned lo = as_half(i?v.z:v.x), hi = as_half(i?v.w:v.y);
                if ((Join==Head || Join==Rolled) && act>=0) {
                    // The native path rounds to half before adding the bias.
                    float b=as_float(((const unsigned short*)stats)[m+i*8]);
                    lo=as_half(as_float(lo)+b);
                    hi=as_half(as_float(hi)+b);
                } else if (act>=0) {
                    lo = normalize(lo, stats[Pack ? n : m+i*8], act);
                    hi = normalize(hi, stats[Pack ? n+1 : m+i*8], act);
                }
                if((Join==Grid || Join==GridJoin) && (width&1)) {
                    auto dst=((unsigned short*)out)+(m+i*8)*width+n;
                    dst[0]=lo;
                    if(n+1<width) dst[1]=hi;
                } else out[((m+i*8)*width+n)/2] = lo | (hi<<16);
            }
        }
    }
}

#define POINT(NAME, M, N, W, MODE, T, E) \
extern "C" __global__ void NAME(const uint4 *x, const uint4 *w, const float4 *s, \
        unsigned *out, int count, int k, int pixels, int c, int pitch, int g, int inv, int act) { \
    point<M,N,W,MODE,Dense,T,E>(x,w,s,out,k,pixels,c,pitch,g,inv,act); \
}
POINT(point_n32, 32, 64, 2, Planes,256,false)
POINT(point_n64, 64, 64, 2, Planes,256,false)
POINT(point_n128, 128, 64, 4, Planes,256,false)
POINT(point_pack, 64, 64, 2, PackedOutput,256,false)
POINT(point_c32, 64, 32, 4, ChannelsLast,256,false)
POINT(point_c64, 64, 64, 2, ChannelsLast,256,false)

#define JOINED(NAME, M, N, W, MODE, T, E) \
extern "C" __global__ void NAME(const uint4 *a,const uint4 *b,const uint4 *c,const uint4 *d, \
        const uint4 *w,const float4 *s,unsigned *out,int count,int k,int pixels, \
        int channels,int pitch,int g,int inv,int i,int j,int l,int act) { \
    point<M,N,W,MODE,Joined,T,E>(a,w,s,out,k,pixels,channels,pitch,g,inv,act,{b,c,d,i,j,l,0}); \
}
JOINED(point_j32,32,64,2,Planes,256,false)
JOINED(point_j64,64,64,2,Planes,256,false)
JOINED(point_j128,128,64,4,Planes,256,false)
JOINED(point_jpack,64,64,2,PackedOutput,256,false)

POINT(point_s32x64,32,64,2,Planes,256,true)
POINT(point_s64x32,64,32,4,Planes,256,true)
POINT(point_s64x64,64,64,2,Planes,128,true)
JOINED(point_sj32x64,32,64,2,Planes,256,true)
JOINED(point_sj64x32,64,32,4,Planes,256,true)
JOINED(point_sj64x64,64,64,2,Planes,128,true)

POINT(point_w64,64,64,2,Planes,128,false)
JOINED(point_wj64,64,64,2,Planes,128,false)

#define PIXELS(NAME, N, W) \
extern "C" __global__ void NAME(const uint4 *a,const uint4 *b,const uint4 *c,const uint4 *d, \
        const uint4 *w,const float4 *s,unsigned *out,int count,int k,int pixels, \
        int channels,int pitch,int g,int inv,int i,int j,int l, \
        int sa,int sb,int sc,int sd,int act) { \
    Sources parts={b,c,d,i,j,l,0,sa,sb,sc,sd}; \
    point<64,N,W,ChannelsLast,Joined>(a,w,s,out,k,pixels,channels,pitch,g,inv,act,parts); \
}
PIXELS(point_pixel32,32,4)
PIXELS(point_pixel64,64,2)

#define EXPANDED(NAME, M, W, T) \
extern "C" __global__ void NAME(const uint4 *a,const uint4 *b, \
        const uint4 *w,const float4 *s,unsigned *out,int count,int k,int pixels, \
        int c,int pitch,int g,int inv,int low,int width,int iw,int act) { \
    Sources parts={b,nullptr,nullptr,low,width,iw,0}; \
    point<M,64,W,Planes,Expanded,T>(a,w,s,out,k,pixels,c,pitch,g,inv,act,parts); \
}
EXPANDED(point_up32,32,2,256)
EXPANDED(point_up64,64,2,256)
EXPANDED(point_up128,128,4,256)
EXPANDED(point_wup64,64,2,128)

#define PARTIAL(NAME,M,N,W,T,TYPE) \
extern "C" __global__ void NAME(const uint4*x,const uint4*w,const float4*s,unsigned*y, \
        int count,int k,int pixels,int c,int pitch,int g,int inv,int actual,int rotate,int act) { \
    point<M,N,W,Planes,TYPE,T,true>(x,w,s,y,k,pixels,c,pitch,g,inv,act, \
            {nullptr,nullptr,nullptr,0,0,0,0,actual,rotate}); \
}
PARTIAL(point_head32,32,64,2,256,Head)
PARTIAL(point_head64,64,64,2,256,Head)
PARTIAL(point_head128,32,128,2,256,Head)
PARTIAL(point_rolled,32,128,2,256,Rolled)
PARTIAL(point_tail16,16,64,1,128,Tail)
PARTIAL(point_tail32,32,64,2,256,Tail)
PARTIAL(point_tail64,64,64,2,256,Tail)

#define PARTS(NAME,M) \
extern "C" __global__ void NAME(const uint4 *a,const uint4 *b,const uint4 *c,const uint4 *d, \
        const uint4 *w,const float4 *s,unsigned *out,int count,int k,int pixels, \
        int channels,int pitch,int g,int inv,int actual,int i,int j,int l,int rotate,int act) { \
    point<M,64,2,Planes,TailJoin,256,true>(a,w,s,out,k,pixels,channels,pitch,g,inv,act, \
        {b,c,d,i,j,l,0,actual,rotate}); \
}
PARTS(point_parts32,32)
PARTS(point_parts64,64)
extern "C" __global__ void point_grid(const uint4 *x, const uint4 *w, const float4 *s,
        unsigned *out, int count, int k, int pixels, int c, int pitch, int g, int inv, int act) {
    point<32,32,2,Planes,Grid,128,true>(x,w,s,out,k,pixels,c,pitch,g,inv,act);
}
extern "C" __global__ void point_gridj(const uint4 *a,const uint4 *b,const uint4 *c,const uint4 *d,
        const uint4 *w,const float4 *s,unsigned *out,int count,int k,int pixels,
        int channels,int pitch,int g,int inv,int i,int j,int l,int act) {
    point<32,32,2,Planes,GridJoin,128,true>(a,w,s,out,k,pixels,channels,pitch,g,inv,act,{b,c,d,i,j,l,0});
}
"""
