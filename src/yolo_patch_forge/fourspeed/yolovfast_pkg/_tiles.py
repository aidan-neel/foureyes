"""CUDA tiles used by the raw PyTorch capture path."""

SOURCE = b"""
// Each block loads a single plane with a three-pixel halo. Neighboring
// outputs share coefficients but accumulate in PyTorch's row-major order.
template<int T, int R> __device__ void stencil7(const unsigned short *src,
        const unsigned short *filter, const unsigned short *bias, unsigned short *dst,
        int h, int grid, int inv, int biased) {
    constexpr int W = T+6;
    __shared__ float image[W*W], weights[49];
    int line = quotient(blockIdx.x, grid, inv), ch = quotient(line, grid, inv);
    int x0 = (blockIdx.x-line*grid)*T, y0 = (line-ch*grid)*T;
    int i = threadIdx.x;
    if (i<49) weights[i] = as_float(filter[ch*49+i]);
    #pragma unroll
    for (int j=i; j<W*W; j+=256) {
        int y = y0+j/W-3, x = x0+j%W-3;
        image[j] = unsigned(y)<h && unsigned(x)<h ? as_float(src[(ch*h+y)*h+x]) : 0.f;
    }
    __syncthreads();
    if (i >= T*T/(R*2)) return;
    int y = i/(T/2)*R, x = i%(T/2)*2;
    float sum[R][2];
    #pragma unroll
    for (int r=0; r<R; ++r) sum[r][0] = sum[r][1] = biased ? as_float(bias[ch]) : 0.f;
    #pragma unroll
    for (int dy=0; dy<7; ++dy) {
        #pragma unroll
        for (int dx=0; dx<7; ++dx) {
            float weight = weights[dy*7+dx];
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
        dst[j] = as_half(sum[r][0]);
        dst[j+1] = as_half(sum[r][1]);
    }
}

extern "C" __global__ void plane7_small(const unsigned short *src, const unsigned short *w,
        const unsigned short *b, unsigned short *out, int n, int h, int g, int inv, int biased) {
    stencil7<20,2>(src, w, b, out, h, g, inv, biased);
}

extern "C" __global__ void plane7_large(const unsigned short *src, const unsigned short *w,
        const unsigned short *b, unsigned short *out, int n, int h, int g, int inv, int biased) {
    stencil7<40,4>(src, w, b, out, h, g, inv, biased);
}
"""
