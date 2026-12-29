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
        int rows, int cols, int width, int inv, const float4 *stats, int act) {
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
            if (Norm == 1) v = norm4_tile(v, stats[4*row+j], act);
            dst[(4*row+j)*rows + col] = v;
        }
    }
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
"""
