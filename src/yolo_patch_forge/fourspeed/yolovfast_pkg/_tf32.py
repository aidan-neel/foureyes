"""TF32 matrix tiles for projections already using TF32 in cuDNN."""

import torch


def prepare_float(op, x, w, parts):
    from ._cuda import _launcher

    if (
        op.pack
        or x.ndim != 4
        or x.size(0) != 1
        or not x.is_cuda
        or torch.cuda.get_device_capability(x.device)[0] < 8
        or not torch.backends.cudnn.allow_tf32
        or op.stats.dtype != torch.float
        or any(
            t.dtype != torch.float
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
        or k % 16
        or c % 16
        or area % 64
        or area < 6400
        or k > 192
        or c * area >= 2**31
    ):
        return False
    tile = 64 if not c % 64 else 32 if not c % 32 else 16
    threads = 256 if tile == 64 else 128
    grids = area // 64
    prefix = "tf_join" if parts else "tf_project"
    op.launch = _launcher(x.get_device(), f"{prefix}{tile}".encode(), threads)
    op.params = (threads * grids * (c // tile), k // 4, area // 4, grids, (2**31 - 1) // grids)
    op.shape = (1, c, *x.shape[2:])
    op.format = torch.contiguous_format
    op.sizes = tuple(t.size(1) for t in parts) if parts else None
    op.strides = ()
    op.expand = False
    if parts:
        op.params += tuple(sum(op.sizes[:i]) for i in (1, 2, 3))
    # The device flag permits TF32 but cuDNN may still choose full FP32 or
    # a different summation order. Check before the activation rounds values.
    generator = torch.Generator(device=x.device).manual_seed(75)
    for scale in (1.0, 16.0, None):
        image = x if scale is None else torch.empty_like(x).normal_(std=scale, generator=generator)
        ref = torch.ops.aten.conv2d.default(image, w)
        sources = image
        if parts:
            sources = parts if scale is None else image.split(op.sizes, dim=1)
        y = op._run(sources, w, -1)
        if y.stride() != ref.stride() or not torch.equal(y.view(torch.int), ref.view(torch.int)):
            return False
    return True


SOURCE = rb"""
#if __CUDA_ARCH__>=800
__device__ unsigned to_tf32(float x) {
    unsigned a;
    asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(a) : "f"(x));
    return a;
}
__device__ uint4 load_tf32(float4 x) {
    return make_uint4(to_tf32(x.x),to_tf32(x.y),to_tf32(x.z),to_tf32(x.w));
}

template<int M,int N,int T,int W,bool Joined=false> __device__ void project(const float4 *image,
        const float4 *weight,const float4 *stats,float2 *y,int k,int area,int grids,
        int inv,int act,const float4 *x1=nullptr,const float4 *x2=nullptr,
        const float4 *x3=nullptr,int s1=0,int s2=0,int s3=0) {
    int row=quotient(blockIdx.x,grids,inv), col=blockIdx.x-row*grids;
    constexpr int H=M/W/16,L=N/(T/32/W)/8;
    // Pad the rows so the 16x8 warp fragments use distinct shared banks.
    constexpr int K=16;
    __shared__ unsigned a[M][K+4], b[K][N+8];
    int i=threadIdx.x, warp=i/32, lane=i%32, q=lane%4;
    int z=lane/4, m=warp%W*H*16+z, n=warp/W*L*8;
    float4 acc[H][L]={};
    weight+=row*M*k;
    for(int s=0;s<k;s+=K/4) {
        #pragma unroll
        for(int u=i;u<M*(K/4);u+=T) {
            int r=u/(K/4), t=u%(K/4);
            *(uint4*)&a[r][t*4]=load_tf32(weight[r*k+s+t]);
        }
        #pragma unroll
        for(int u=i;u<K*(N/4);u+=T) {
            int r=u/(N/4), t=u%(N/4);
            int ch=4*s+r;
            const float4 *src=image;
            if(Joined) {
                if(ch>=s3) {src=x3;ch-=s3;}
                else if(ch>=s2) {src=x2;ch-=s2;}
                else if(ch>=s1) {src=x1;ch-=s1;}
            }
            *(uint4*)&b[r][t*4]=load_tf32(src[ch*area+col*(N/4)+t]);
        }
        __syncthreads();
        #pragma unroll
        for(int j=0;j<K;j+=8) {
            #pragma unroll
            for(int r=0;r<H;++r) {
                unsigned *p=&a[m+16*r][q+j];
                unsigned *v=&a[m+16*r+8][q+j];
                #pragma unroll
                for(int t=0;t<L;++t) {
                    int x=n+t*8+z;
                    float4& f=acc[r][t];
                    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                          "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                          : "+f"(f.x),"+f"(f.y),"+f"(f.z),"+f"(f.w)
                          : "r"(p[0]),"r"(v[0]),"r"(p[4]),"r"(v[4]),
                            "r"(b[j+q][x]),"r"(b[j+q+4][x]));
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int r=0;r<H;++r) {
        #pragma unroll
        for(int u=0;u<2;++u) {
            int h=row*M+m+16*r+8*u;
            float4 p=stats[h];
            #pragma unroll
            for(int t=0;t<L;++t) {
                float4 v=acc[r][t];
                float lo=u?v.z:v.x,hi=u?v.w:v.y;
                if(act>=0) {lo=normalize_float(lo,p,act);hi=normalize_float(hi,p,act);}
                y[h*area*2+(col*N+n+t*8)/2+q]=make_float2(lo,hi);
            }
        }
    }
}

#define PROJECT(NAME,M,T,W) \
extern "C" __global__ void NAME(const float4*x,const float4*w,const float4*s,float2*y, \
        int count,int k,int area,int grids,int inv,int act) { \
    project<M,64,T,W>(x,w,s,y,k,area,grids,inv,act); \
}
PROJECT(tf_project16,16,128,1)
PROJECT(tf_project32,32,128,2)
PROJECT(tf_project64,64,256,4)

#define JOIN_TF(NAME,M,T,W) \
extern "C" __global__ void NAME(const float4*x,const float4*x1,const float4*x2,const float4*x3, \
        const float4*w,const float4*s,float2*y,int count,int k,int area,int grids,int inv, \
        int s1,int s2,int s3,int act) { \
    project<M,64,T,W,true>(x,w,s,y,k,area,grids,inv,act,x1,x2,x3,s1,s2,s3); \
}
JOIN_TF(tf_join16,16,128,1)
JOIN_TF(tf_join32,32,128,2)
JOIN_TF(tf_join64,64,256,4)
#endif
"""
