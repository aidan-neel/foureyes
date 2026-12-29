"""CUDA tiles used by the raw PyTorch capture path."""

SOURCE = b"""
__device__ float sample_value(unsigned short x) { return as_float(x); }
__device__ float sample_value(float x) { return x; }
__device__ void store_value(unsigned short *p, float x) { *p = as_half(x); }
__device__ void store_value(float *p, float x) { *p = x; }

// Each block loads a single plane with a halo. Neighboring
// outputs share coefficients but accumulate in PyTorch's row-major order.
template<int K, int T, int R, class F> __device__ void stencil(const F *src,
        const F *filter, const F *bias, F *dst,
        int h, int grid, int inv, int biased, const float4 *stats = nullptr, int act = 0) {
    constexpr int W = T+K-1;
    __shared__ float image[W*W], weights[K*K];
    int line = quotient(blockIdx.x, grid, inv), ch = quotient(line, grid, inv);
    int x0 = (blockIdx.x-line*grid)*T, y0 = (line-ch*grid)*T;
    int i = threadIdx.x;
    if (i<K*K) weights[i] = sample_value(filter[ch*K*K+i]);
    #pragma unroll
    for (int j=i; j<W*W; j+=256) {
        int y = y0+j/W-K/2, x = x0+j%W-K/2;
        image[j] = unsigned(y)<h && unsigned(x)<h ? sample_value(src[(ch*h+y)*h+x]) : 0.f;
    }
    __syncthreads();
    if (i >= T*T/(R*2)) return;
    int y = i/(T/2)*R, x = i%(T/2)*2;
    float sum[R][2];
    #pragma unroll
    for (int r=0; r<R; ++r) sum[r][0] = sum[r][1] = biased ? sample_value(bias[ch]) : 0.f;
    #pragma unroll
    for (int dy=0; dy<K; ++dy) {
        #pragma unroll
        for (int dx=0; dx<K; ++dx) {
            float weight = weights[dy*K+dx];
            #pragma unroll
            for (int r=0; r<R; ++r) {
                int j = (y+dy+r)*W+x+dx;
                sum[r][0] += image[j]*weight;
                sum[r][1] += image[j+1]*weight;
            }
        }
    }
    #pragma unroll
    for (int r=0; r<R; ++r) {
        int j = (ch*h+y0+y+r)*h+x0+x;
        if (stats) {
            sum[r][0] = normalize_float(sum[r][0], stats[ch], act);
            sum[r][1] = normalize_float(sum[r][1], stats[ch], act);
        }
        store_value(dst+j, sum[r][0]);
        store_value(dst+j+1, sum[r][1]);
    }
}

extern "C" __global__ void plane7_small(const unsigned short *src, const unsigned short *w,
        const unsigned short *b, unsigned short *out, int n, int h, int g, int inv, int biased) {
    stencil<7,20,2>(src, w, b, out, h, g, inv, biased);
}

extern "C" __global__ void plane7_large(const unsigned short *src, const unsigned short *w,
        const unsigned short *b, unsigned short *out, int n, int h, int g, int inv, int biased) {
    stencil<7,40,4>(src, w, b, out, h, g, inv, biased);
}

extern "C" __global__ void plane3_small(const float *src, const float *w,
        const float *b, float *out, const float4 *stats,
        int n, int h, int g, int inv, int biased, int act) {
    stencil<3,20,2>(src, w, b, out, h, g, inv, biased, act < 0 ? nullptr : stats, act);
}

extern "C" __global__ void plane3_large(const float *src, const float *w,
        const float *b, float *out, const float4 *stats,
        int n, int h, int g, int inv, int biased, int act) {
    stencil<3,40,4>(src, w, b, out, h, g, inv, biased, act < 0 ? nullptr : stats, act);
}

__device__ uint2 norm4_tile(uint2 v, float4 p, int act) {
    unsigned short *a = (unsigned short *)&v;
    #pragma unroll
    for (int k=0; k<4; ++k) a[k] = normalize(a[k], p, act);
    return v;
}

// Normalize on the planar side, where four adjacent values share statistics.
// Each thread transposes a 4x4 block in registers. Padding the shared rows
// keeps neighboring lanes on different banks when reading across the tile.
template<int Norm> __device__ void transpose_tile(const uint2 *src, uint2 *dst,
        int rows, int cols, int width, int inv, const float4 *stats, int act,
        const uint2 *skip = nullptr) {
    __shared__ uint2 tile[64][17];
    int by = quotient(blockIdx.x, width, inv), bx = blockIdx.x - by*width;
    int x = threadIdx.x % 16, y = threadIdx.x / 16;
    int col = bx*16 + x, row = by*16 + y;
    if (col < cols && row < rows) {
        uint2 input[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint2 v = src[(4*row+j)*cols + col];
            if (Norm == 2) v = norm4_tile(v, stats[4*row+j], act);
            input[j] = v;
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint2 word;
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                ((unsigned short*)&word)[k] = ((unsigned short*)&input[k])[j];
            tile[4*x+j][y] = word;
        }
    }
    __syncthreads();
    col = by*16 + x;
    row = bx*16 + y;
    if (col < rows && row < cols) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint2 v = tile[4*y+j][x];
            int index=(4*row+j)*rows+col;
            if (Norm == 1 || Norm == 3) v = norm4_tile(v, stats[4*row+j], act);
            if (Norm == 3) {
                uint2 residual=skip[index];
                v.x=add_bias(v.x,residual.x);
                v.y=add_bias(v.y,residual.y);
            }
            dst[index] = v;
        }
    }
}

extern "C" __global__ void transpose_add(const uint2 *src,uint2 *dst,const float4 *stats,
        const uint2 *skip,int n,int rows,int cols,int width,int inv,int act) {
    transpose_tile<3>(src,dst,rows,cols,width,inv,stats,act,skip);
}

extern "C" __global__ void transpose64(const uint2 *src, uint2 *dst,
        int n, int rows, int cols, int width, int inv) {
    transpose_tile<0>(src, dst, rows, cols, width, inv, nullptr, 0);
}

extern "C" __global__ void transpose_norm(const uint2 *src, uint2 *dst, const float4 *stats,
        int n, int rows, int cols, int width, int inv, int act) {
    transpose_tile<1>(src, dst, rows, cols, width, inv, stats, act);
}

extern "C" __global__ void norm_transpose(const uint2 *src, uint2 *dst, const float4 *stats,
        int n, int rows, int cols, int width, int inv, int act) {
    transpose_tile<2>(src, dst, rows, cols, width, inv, stats, act);
}

#if __CUDA_ARCH__ >= 800
__device__ unsigned activate_pair(unsigned x, unsigned b) {
    unsigned v = add_bias(x,b);
    return leaky(v) | (leaky(v >> 16) << 16);
}

template<bool Fuse> __device__ void pool_pixels(const uint4 *src, uint4 *dst,
        const uint4 *bias, int n, int channels, int pitch, int inv, int row_inv) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int offset = quotient(i, channels, inv)*channels;
    int pos = i + offset + quotient(i, pitch/2, row_inv)*pitch;
    uint4 a = src[pos], b = src[pos+channels], c = src[pos+pitch], d = src[pos+pitch+channels];
    uint4 result, shift;
    if (Fuse) shift = bias[i-offset];
    #pragma unroll
    for (int j=0; j<4; ++j) {
        unsigned s = ((unsigned*)&a)[j], t = ((unsigned*)&b)[j];
        unsigned u = ((unsigned*)&c)[j], v = ((unsigned*)&d)[j];
        if (Fuse) {
            unsigned k = ((unsigned*)&shift)[j];
            s = activate_pair(s,k);
            t = activate_pair(t,k);
            u = activate_pair(u,k);
            v = activate_pair(v,k);
        }
        ((unsigned*)&result)[j] = select_max(select_max(s,t),select_max(u,v));
    }
    dst[i] = result;
}

extern "C" __global__ void pool2_wide(const uint4 *src, uint4 *dst,
        int n, int channels, int pitch, int inv, int row_inv) {
    pool_pixels<false>(src,dst,nullptr,n,channels,pitch,inv,row_inv);
}

extern "C" __global__ void pool2_leaky(const uint4 *src, uint4 *dst, const uint4 *bias,
        int n, int channels, int pitch, int inv, int row_inv) {
    pool_pixels<true>(src,dst,bias,n,channels,pitch,inv,row_inv);
}
#endif

// The RGB stem uses channel-major FP32 FMAs. Share the 27 sample planes
// across output channels without changing their reduction order.
template<int M, int N, bool Pack, bool Pixel> __device__ void rgb(const unsigned short *x,
        const unsigned short *w, const float4 *stats, unsigned short *out,
        int width, int channels, int area, int step, int delta, int inv, int iw, int act) {
    constexpr int T = M*N/1024, X = N/T, Y = M/4;
    int tid = threadIdx.x;
    int tile = quotient(blockIdx.x,area/N,inv);
    int ch = tile*M, p = (blockIdx.x-tile*(area/N))*N;
    int tx = Pack ? tid/Y : tid%X, ty = Pack ? tid%Y : tid/X;
    __shared__ float filter[27][M+1], patch[27][N];
    #pragma unroll
    for (int i=tid; i<27*M; i+=256) {
        int pos=Pixel ? 32*(ch+i/27)+i%27 : 27*ch+i;
        filter[i%27][i/27]=as_float(w[pos]);
    }
    #pragma unroll
    for (int i=tid; i<9*N; i+=256) {
        int tap = i/N, pixel = p+i%N, row = quotient(pixel,width,iw);
        int y = 2*row-1+tap/3, u = 2*(pixel-row*width)-1+tap%3;
        int pos = (y*width*2+u)*step;
        #pragma unroll
        for (int j=0; j<3; ++j)
            patch[Pixel ? tap*3+j : tap+j*9][i%N]=(u<0 || y<0) ? 0.f : as_float(x[pos+j*delta]);
    }
    __syncthreads();
    float v[4][T] = {};
    #pragma unroll 3
    for (int k=0; k<27; ++k) {
        #pragma unroll
        for (int r=0; r<4; ++r) {
            float a = filter[k][Pack ? ty*4+r : ty+r*Y];
            #pragma unroll
            for (int t=0; t<T; ++t) v[r][t] = __fmaf_rn(a, patch[k][tx+t*X], v[r][t]);
        }
    }
    unsigned bits[4][T];
    #pragma unroll
    for (int r=0; r<4; ++r) {
        int m = ch+(Pack ? ty*4+r : ty+r*Y);
        #pragma unroll
        for (int t=0; t<T; ++t) {
            unsigned val = as_half(v[r][t]);
            if (act>=0) val = normalize(val, stats[m], act);
            if (Pack) bits[r][t] = val;
            else out[m*area+p+tx+t*X] = val;
        }
    }
    if (Pack) {
        #pragma unroll
        for (int t=0; t<T; ++t) {
            uint2 val = make_uint2(bits[0][t] | (bits[1][t]<<16), bits[2][t] | (bits[3][t]<<16));
            *(uint2*)(out+(p+tx+t*X)*channels+ch+ty*4) = val;
        }
    }
}

#define RGB(NAME,M,N,P,HWC) \
extern "C" __global__ void NAME(const unsigned short *x,const unsigned short *w, \
        const float4 *s,unsigned short *y,int units,int width,int c,int area,int step, \
        int delta,int inv,int iw,int act) { \
    rgb<M,N,P,HWC>(x,w,s,y,width,c,area,step,delta,inv,iw,act); \
}
RGB(rgb16,16,256,false,false)
RGB(rgb32,32,256,false,false)
RGB(rgb64,64,128,false,false)
RGB(rgb_pack16,16,256,true,false)
RGB(rgb_pack32,32,256,true,false)
RGB(rgb_pack64,64,128,true,false)
RGB(rgb_hwc16,16,256,true,true)
RGB(rgb_hwc32,32,256,true,true)

// Four adjacent columns share a six-value strip. Each row accumulates
// in scan order, rounding to FP16 before normalization.
template<int R> __device__ void depth_norm(const unsigned short *x, const unsigned short *w,
        const float4 *stats, unsigned *out, int n, int h, int inv, int invh, int act) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int a=quotient(i,h/4,inv), col=(i-a*(h/4))*4;
    int ch=quotient(a,h/R,invh), row=a*R-ch*h;
    int pos=a*R*h+col;
    float sums[R][4]={};
    #pragma unroll
    for (int j=0; j<R+2; ++j) {
        float v[6]={};
        if (unsigned(row+j-1)<h) {
            const unsigned short *p=x+pos+(j-1)*h;
            v[0]=col>0 ? as_float(p[-1]) : 0.f;
            #pragma unroll
            for (int t=0; t<4; ++t) v[t+1]=as_float(p[t]);
            v[5]=col+4<h ? as_float(p[4]) : 0.f;
        }
        #pragma unroll
        for (int r=0; r<R; ++r) {
            if (unsigned(j-r)<3) {
                #pragma unroll
                for (int k=0; k<3; ++k) {
                    float val=as_float(w[ch*9+(j-r)*3+k]);
                    #pragma unroll
                    for (int t=0; t<4; ++t) sums[r][t]+=val*v[t+k];
                }
            }
        }
    }
    #pragma unroll
    for (int r=0; r<R; ++r) {
        #pragma unroll
        for (int t=0; t<4; t+=2) {
            unsigned u=as_half(sums[r][t]), v=as_half(sums[r][t+1]);
            if (act>=0) {
                u=normalize(u,stats[ch],act);
                v=normalize(v,stats[ch],act);
            }
            out[(pos+r*h+t)/2]=u|(v<<16);
        }
    }
}

extern "C" __global__ void dw_norm1(const unsigned short *x,const unsigned short *w,
        const float4 *s,unsigned *out,int n,int h,int inv,int invh,int act) {
    depth_norm<1>(x,w,s,out,n,h,inv,invh,act);
}
extern "C" __global__ void dw_norm2(const unsigned short *x,const unsigned short *w,
        const float4 *s,unsigned *out,int n,int h,int inv,int invh,int act) {
    depth_norm<2>(x,w,s,out,n,h,inv,invh,act);
}

#if __CUDA_ARCH__ >= 800
// Each warp loads 16 adjacent windows. Pad the 27 HWC taps to two MMA steps.
__device__ unsigned taps(const unsigned short *x, int k) {
    unsigned a = k<27 ? x[(k/9)*112+k%9] : 0;
    int j = k+1;
    unsigned b = j<27 ? x[(j/9)*112+j%9] : 0;
    return a | (b<<16);
}

template<int C,bool Norm=false> __device__ void stem(const unsigned *x, const unsigned *w,
        const unsigned *bias, unsigned *dst, int pixels, int width, int height,
        int inv, int mode) {
    constexpr int P=!Norm && C==16 ? 4 : 1;
    __shared__ unsigned plane[8][4][56];
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    int base=(blockIdx.x*8+warp)*16;
    if (base>=pixels) return;
    int y=quotient(base,width,inv), col=base-y*width;
    if (lane<18) {
        int u=col+lane-1;
        #pragma unroll
        for (int j=0; j<(P==4?4:3); ++j) {
            int row=2*y+j-1;
            bool inside=unsigned(u)<width && unsigned(row)<2*height;
            #pragma unroll
            for (int i=0; i<3; ++i)
                plane[warp][j][lane*3+i]=inside?x[3*(row*width+u)+i]:0;
        }
    }
    __syncwarp();
    int g=lane/4, a=lane%4;
    const unsigned short *start=(const unsigned short*)plane[warp]+3+6*g;
    unsigned best[C/8][2]={};
    #pragma unroll
    for (int q=0; q<P; ++q) {
        const unsigned short *p=start+(q/2)*112+3*(q%2);
        float4 acc[C/8]={};
        #pragma unroll
        for (int j=0; j<2; ++j) {
            int k=j*16+2*a;
            uint4 v=make_uint4(taps(p,k),taps(p+48,k),taps(p,k+8),taps(p+48,k+8));
            #pragma unroll
            for (int b=0; b<C/8; ++b) {
                const unsigned *weight=w+(8*b+g)*16+k/2;
                product(v,weight[0],weight[4],acc[b]);
            }
        }
        #pragma unroll
        for (int b=0; b<C/8; ++b) {
            int ch=b*4+a;
            float4 r=acc[b];
            #pragma unroll
            for (int i=0; i<2; ++i) {
                unsigned bits=as_half(i?r.z:r.x) | (as_half(i?r.w:r.y)<<16);
                int pixel=base+g+8*i;
                if (Norm) {
                    if (mode>=0) {
                        const float4 *s=(const float4*)bias+2*ch;
                        bits=normalize(bits,s[0],mode) | (normalize(bits>>16,s[1],mode)<<16);
                    }
                    dst[pixel*(C/2)+ch]=bits;
                } else if (mode<0) {
                    int pos=P==4 ? pixel*2+(y+q/2)*2*width+q%2 : pixel;
                    dst[pos*(C/2)+ch]=add_bias(bits,bias[ch]);
                } else {
                    unsigned v=activate_pair(bits,bias[ch]);
                    best[b][i]=q==0 ? v : select_max(best[b][i],v);
                }
            }
        }
    }
    if(!Norm && mode>=0) {
        #pragma unroll
        for(int b=0;b<C/8;++b) {
            #pragma unroll
            for(int i=0;i<2;++i)
                dst[(base+g+8*i)*(C/2)+b*4+a]=best[b][i];
        }
    }
}

#define STEM(NAME,C,NORM) \
extern "C" __global__ void NAME(const unsigned *x,const unsigned *w,const unsigned *b, \
        unsigned *out,int count,int n,int width,int height,int inv,int act){ \
    stem<C,NORM>(x,w,b,out,n,width,height,inv,act); \
}
STEM(dark16,16,false)
STEM(dark32,32,false)
STEM(rgb_pixel16,16,true)
STEM(rgb_pixel32,32,true)
STEM(rgb_pixel64,64,true)
STEM(rgb_pixel80,80,true)
#endif

#if __CUDA_ARCH__ >= 800
// Each thread reuses a 4x4 input patch across four neighboring outputs
// and four filters. Round and activate each value before pooling.
template<int X> __device__ void pool_rgb(const unsigned short *x, const unsigned short *w,
        const float4 *stats, unsigned short *out, int width, int area, int step,
        int delta, int inv, int act) {
    constexpr int G=256/X, R=16/G;
    int i=threadIdx.x;
    int tx=i%X, ty=i/X;
    __shared__ float patch[48][X], filter[27][17];
    #pragma unroll
    for(int k=i; k<432; k+=256) filter[k%27][k/27]=as_float(w[k]);
    #pragma unroll
    for(int k=i; k<16*X; k+=256) {
        int tap=k/X, p=blockIdx.x*X+k%X;
        int row=quotient(p,width,inv);
        int y=2*row-1+tap/4, u=2*(p-row*width)-1+tap%4;
        int a=y*2*width+u;
        bool inside=unsigned(u)<2*width && unsigned(a)<area;
        #pragma unroll
        for(int j=0;j<3;++j)
            patch[j*16+tap][k%X]=inside ? as_float(x[a*step+j*delta]) : 0.f;
    }
    __syncthreads();
    float z[R][4]={};
    #pragma unroll
    for(int k=0;k<27;++k){
        int t=(k/9)*16+4*(k%9/3)+k%3;
        #pragma unroll
        for(int j=0;j<R;++j){
            float weight=filter[k][ty+j*G];
            #pragma unroll
            for(int q=0;q<4;++q)
                z[j][q]=__fmaf_rn(weight,patch[t+q/2*4+q%2][tx],z[j][q]);
        }
    }
    int p=blockIdx.x*X+tx;
    #pragma unroll
    for(int j=0;j<R;++j) {
        int ch=ty+j*G;
        unsigned v=0;
        #pragma unroll
        for(int q=0;q<4;++q) {
            unsigned h=as_half(z[j][q]);
            if (act<0) {
                int pos=2*p+2*width*(quotient(p,width,inv)+q/2)+q%2;
                out[ch*area+pos]=h;
            } else {
                h=normalize(h,stats[ch],act);
                v=q ? select_max(v,h) : h;
            }
        }
        if(act>=0) out[ch*(area/4)+p]=v;
    }
}
extern "C" __global__ void pool_rgb64(const unsigned short *x,const unsigned short *w,
        const float4 *s,unsigned short *y,int count,int width,int area,
        int step,int delta,int inv,int act) {
    pool_rgb<64>(x,w,s,y,width,area,step,delta,inv,act);
}
#endif

// One pair of affine transforms serves four rows of packed pixels.
extern "C" __global__ void norm_rows(const unsigned *x,const float4 *stats,unsigned *y,
        int n,int pitch,int span,int inv,int act) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n) return;
    int tile=quotient(i,span,inv), pos=i-tile*span;
    int start=tile*span*4+pos, ch=(pos%pitch)*2;
    float4 a=stats[ch], b=stats[ch+1];
    unsigned v[4];
    #pragma unroll
    for(int r=0;r<4;++r) v[r]=x[start+r*span];
    #pragma unroll
    for(int r=0;r<4;++r) {
        y[start+r*span]=normalize(v[r],a,act) | (normalize(v[r]>>16,b,act)<<16);
    }
}
"""
