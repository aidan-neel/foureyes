R"CUDA(
KERNEL unpack(const uint4* x, uint4* q, uint4* k, uint4* v) {
  int i = blockIdx.x * 256 + threadIdx.x;
  int token = i >> 6, head = (i >> 4) & 3, j = i & 15;
  int row = (token / 400 * 4 + head) * 400 + token % 400;
  uint4 value = x[i];
  if (j < 4) q[row*4+j] = value;
  else if (j < 8) k[row*4+j-4] = value;
  else v[row*8+j-8] = value;
}
__device__ float4 load4(const float4* p) { return *p; }
__device__ float4 load4(const uint2* p) {
  uint2 v = *p;
  auto h = reinterpret_cast<half2*>(&v);
  float2 a = __half22float2(h[0]), b = __half22float2(h[1]);
  return make_float4(a.x,a.y,b.x,b.y);
}
template<class T>
__device__ void normalize_scores(const T* score, half2* prob) {
  int i = blockIdx.x * 128 + threadIdx.x, lane = i & 31;
  int base = (i >> 5) * 100 + lane;
  float4 v[4];
  float m = -1.e30f;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    float4 a = (j < 3 || lane < 4) ? load4(score+base+32*j) : make_float4(m,m,m,m);
    v[j] = a;
    m = fmaxf(m, fmaxf(fmaxf(a.x,a.y),fmaxf(a.z,a.w)));
  }
  for (int d = 16; d; d >>= 1) m = fmaxf(m,__shfl_xor_sync(0xffffffff,m,d));
  float sum = 0;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j == 3 && lane >= 4) continue;
    float4& a = v[j];
    a.x = __expf(a.x-m); a.y = __expf(a.y-m);
    a.z = __expf(a.z-m); a.w = __expf(a.w-m);
    sum += (a.x+a.y)+(a.z+a.w);
  }
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff,sum,d);
  float inv = 1.f/sum;
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    if (j == 3 && lane >= 4) continue;
    float4 a = v[j];
    int p = (base+32*j)*2;
    prob[p] = __floats2half2_rn(a.x*inv,a.y*inv);
    prob[p+1] = __floats2half2_rn(a.z*inv,a.w*inv);
  }
}
KERNEL softmax(const float4* score, half2* prob) { normalize_scores(score, prob); }
KERNEL softmax16(const uint2* score, half2* prob) { normalize_scores(score, prob); }
// Four lanes per anchor load DFL bins. Transpose to one anchor per lane for output.
KERNEL decode(const uint4* box, const uint4* cls, float* y, int g, int offset) {
  __shared__ uint4 logits[32][11];
  __shared__ float dist[4][33];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int start = blockIdx.x * 32, count = min(32, g*g-start);
  int base = blockIdx.y * g*g + start;
  for (int j = tid; j < count*10; j += 128)
    logits[j/10][j%10] = cls[base*10+j];
  int anchor = tid >> 2, side = tid & 3;
  if (anchor < count) {
    int p = (base + anchor)*8 + side*2;
    uint4 bins[2] = {box[p],box[p+1]};
    float a[16], m = -1.e30f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      a[j] = __half2float(reinterpret_cast<half*>(bins)[j]);
      m = fmaxf(m,a[j]);
    }
    float sum = 0, value = 0;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      float e = __expf(a[j]-m);
      sum += e;
      value += e*j;
    }
    dist[side][anchor] = value/sum;
  }
  __syncthreads();
  if (lane >= count) return;
  int t = start + lane;
  y += blockIdx.y * 84 * 8400 + offset + t;
  int axis = warp & 1;
  float center = (axis ? t/g : t%g) + .5f;
  float l = center-dist[axis][lane], r = center+dist[axis+2][lane];
  y[warp*8400] = (warp < 2 ? (l+r)*.5f : r-l)*(640/g);
  #pragma unroll
  for (int j = warp; j < 10; j += 4) {
    uint4 a = logits[lane][j];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      float v = __half2float(reinterpret_cast<half*>(&a)[k]);
      y[(4+j*8+k)*8400] = 1.f/(1.f+__expf(-v));
    }
  }
}
)CUDA"
