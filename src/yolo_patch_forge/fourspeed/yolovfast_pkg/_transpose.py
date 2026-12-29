"""Shared-memory layout conversions for CUDA graphs."""

SOURCE = b"""
__device__ uint2 norm4_tile(uint2 v, float4 p, int act) {
    unsigned short *a = (unsigned short *)&v;
    #pragma unroll
    for (int k=0; k<4; ++k) a[k] = normalize(a[k], p, act);
    return v;
}

// Normalize on the planar side, where four adjacent values share statistics.
// Each thread transposes a 4x4 block in registers. Padding the shared rows
// keeps neighboring lanes on different banks when reading across the tile.
template<int Norm, int H=16, int W=16> __device__ void transpose_tile(const uint2 *src, uint2 *dst,
        int rows, int cols, int width, int inv, const float4 *stats, int act,
        const uint2 *skip = nullptr) {
    __shared__ uint2 tile[4*W][H+1];
    int by = quotient(blockIdx.x, width, inv), bx = blockIdx.x - by*width;
    int x = threadIdx.x % W, y = threadIdx.x / W;
    int col = bx*W + x, row = by*H + y;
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
    x = threadIdx.x % H;
    y = threadIdx.x / H;
    col = by*H + x;
    row = bx*W + y;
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

extern "C" __global__ void transpose_slim(const uint2 *src, uint2 *dst,
        int n, int rows, int cols, int width, int inv) {
    transpose_tile<0,8,16>(src, dst, rows, cols, width, inv, nullptr, 0);
}

extern "C" __global__ void transpose_slim_norm(const uint2 *src, uint2 *dst,
        const float4 *stats,int n,int rows,int cols,int width,int inv,int act) {
    transpose_tile<1,16,4>(src,dst,rows,cols,width,inv,stats,act);
}

extern "C" __global__ void transpose_slim_add(const uint2 *src,uint2 *dst,const float4 *stats,
        const uint2 *skip,int n,int rows,int cols,int width,int inv,int act) {
    transpose_tile<3,16,4>(src,dst,rows,cols,width,inv,stats,act,skip);
}
"""
