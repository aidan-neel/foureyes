R"CUDA(
__device__ __forceinline__ half2 pair8(uint4 v, int j) {
  return reinterpret_cast<half2*>(&v)[j];
}
template<bool pe, class T>
__device__ __forceinline__ void spatial(const uint4* x, uint4* y, const half* w,
    const float* b, int h, int width, int cv, const T* out) {
  __shared__ uint4 tile[6][10][8], filter[9][8];
  __shared__ float bias[64];
  int tid = threadIdx.x, lane = tid & 7;
  int x0 = blockIdx.x * 8, y0 = blockIdx.y * 4;
  int group = blockIdx.z, channel = (group * 8) & (cv - 1);
  int base = group * 8 - channel;
  int start = pe ? group * 400 * 8 : base * h * width + channel;
  int step = pe ? 8 : cv;
  if (tid < 64) {
    int c = channel * 8 + tid;
    bias[tid] = b[c];
    #pragma unroll
    for (int k = 0; k < 9; ++k)
      reinterpret_cast<half*>(filter[k])[tid] = w[c * 9 + k];
  }
  #pragma unroll
  for (int j = tid; j < 480; j += 256) {
    int row = (j >> 3) / 10, col = (j >> 3) - row * 10;
    int r = y0 + row - 1, s = x0 + col - 1;
    tile[row][col][lane] = unsigned(r) < h && unsigned(s) < width
        ? x[start + (r * width + s) * step + lane] : make_uint4(0,0,0,0);
  }
  __syncthreads();
  int row = tid >> 6, col = (tid >> 3) & 7;
  if (y0 + row >= h || x0 + col >= width) return;
  float v[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) v[j] = bias[lane * 8 + j];
  #pragma unroll
  for (int k = 0; k < 9; ++k) {
    uint4 a = tile[row + k / 3][col + k % 3][lane], f = filter[k][lane];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      float2 p = __half22float2(pair8(a,j)), q = __half22float2(pair8(f,j));
      v[2*j] = fmaf(p.x, q.x, v[2*j]);
      v[2*j+1] = fmaf(p.y, q.y, v[2*j+1]);
    }
  }
  int pixel = (y0 + row) * width + x0 + col;
  uint4 result;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    float z = v[j];
    if constexpr (pe) z += float(out[(start + pixel * 8 + lane) * 8 + j]);
    else z *= 1.f / (1.f + __expf(-z));
    reinterpret_cast<half*>(&result)[j] = __float2half(z);
  }
  y[base * h * width + pixel * cv + channel + lane] = result;
}
KERNEL depth(const uint4* x, uint4* y, const half* w, const float* b, int h, int width, int cv) {
  spatial<false,float>(x,y,w,b,h,width,cv,nullptr);
}
KERNEL position(const uint4* x, uint4* y, const half* w, const float* b, const float* out) {
  spatial<true>(x,y,w,b,20,20,32,out);
}
KERNEL position16(const uint4* x, uint4* y, const half* w, const float* b, const half* out) {
  spatial<true>(x,y,w,b,20,20,32,out);
}
__device__ __forceinline__ uint4 max8(uint4 a, uint4 b) {
  uint4 result;
  #pragma unroll
  for (int i = 0; i < 4; ++i)
    reinterpret_cast<half2*>(&result)[i] = __hmax2(pair8(a,i), pair8(b,i));
  return result;
}
__device__ __forceinline__ uint4 max5(const uint4* p, int pos, int stride) {
  uint4 lo = max8(p[pos >= 2 ? -2*stride : 0], p[pos >= 1 ? -stride : 0]);
  uint4 hi = max8(p[pos < 18 ? 2*stride : 0], p[pos < 19 ? stride : 0]);
  return max8(*p, max8(lo,hi));
}
KERNEL pool(const uint4* x, uint4* y) {
  __shared__ uint4 tile[2][800];
  int i = threadIdx.x, t = i >> 1, c = blockIdx.x * 2 + (i & 1);
  int pixel = blockIdx.y * 400 + t;
  y += pixel * 128 + c;
  uint4 a = x[pixel * 32 + c];
  tile[0][i] = a;
  *y = a;
  #pragma unroll
  for (int k = 1; k <= 3; ++k) {
    __syncthreads();
    tile[1][i] = max5(tile[0]+i, t%20, 2);
    __syncthreads();
    a = max5(tile[1]+i, t/20, 40);
    tile[0][i] = a;
    y[k*32] = a;
  }
}
)CUDA"
