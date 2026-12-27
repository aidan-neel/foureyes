R"CUDA(
__device__ float expectation(const uint4* box) {
  uint4 bins[2] = {box[0], box[1]};
  float values[16], m = -1.e30f;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    values[i] = __half2float(reinterpret_cast<half*>(bins)[i]);
    m = fmaxf(m, values[i]);
  }
  float sum = 0, value = 0;
  #pragma unroll
  for (int i = 0; i < 16; ++i) {
    float e = expf(values[i] - m);
    sum += e;
    value += e * i;
  }
  return value / sum;
}
KERNEL sparse_decode_filter(const uint4* box, const uint4* cls, int g, int offset,
                            float threshold, float ratio, float px, float py, float w, float h,
                            float* candidates, int* count) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= g*g) return;
  float best = -1.e30f;
  int label = -1;
  #pragma unroll
  for (int i = 0; i < 10; ++i) {
    uint4 logits = cls[t*10+i];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
      float v = __half2float(reinterpret_cast<half*>(&logits)[j]);
      if (v > best) {
        best = v;
        label = i*8+j;
      }
    }
  }
  if (label < 0 || best <= threshold) return;
  int slot = atomicAdd(count, 1);
  float* dst = candidates + slot*6;
  // Keep the original anchor for deterministic score ties across atomic appends.
  candidates[8400*6+slot] = float(offset+t);
  #pragma unroll
  for (int axis = 0; axis < 2; ++axis) {
    float center = (axis ? t/g : t%g) + .5f;
    float l = center - expectation(box + t*8 + axis*2);
    float r = center + expectation(box + t*8 + axis*2 + 4);
    float c = (l+r)*.5f*(640/g), half_size = (r-l)*(640/g)*.5f;
    float pad = axis ? py : px, limit = axis ? h : w;
    dst[axis] = fminf(limit, fmaxf(0.f, (c-half_size-pad)*ratio));
    dst[axis+2] = fminf(limit, fmaxf(0.f, (c+half_size-pad)*ratio));
  }
  dst[4] = sigmoid(best);
  dst[5] = float(label);
}
__device__ bool precedes(const float* buf, int a, int b) {
  if (a < 0 || b < 0) return a >= 0;
  float sa = buf[a*6+4], sb = buf[b*6+4];
  return sa > sb || (sa == sb && buf[8400*6+a] < buf[8400*6+b]);
}
KERNEL single_block_nms(const float* buf, const int* count, float* out, float iou, int limit) {
  // Signed indices cover all 8400 anchors plus bitonic padding within 32 KiB.
  __shared__ short order[16384];
  int n = *count, tid = threadIdx.x, size = 1;
  while (size < n) size *= 2;
  for (int i = tid; i < size; i += blockDim.x)
    order[i] = i < n ? i : -1;
  __syncthreads();
  for (int k = 2; k <= size; k *= 2) {
    for (int d = k/2; d; d /= 2) {
      for (int pair = tid; pair < size/2; pair += blockDim.x) {
        int i = pair + (pair & -d);
        int a = order[i], b = order[i+d];
        if ((i & k) ? precedes(buf,a,b) : precedes(buf,b,a)) {
          order[i] = b;
          order[i+d] = a;
        }
      }
      __syncthreads();
    }
  }
  int kept = 0;
  for (int pos = 0; pos < n && kept < limit; ++pos) {
    int id = order[pos];
    if (id < 0) continue;
    const float* a = buf + id*6;
    if (tid < 6) out[1+kept*6+tid] = a[tid];
    ++kept;
    float area = (a[2]-a[0])*(a[3]-a[1]);
    for (int j = pos + 1 + tid; j < n; j += blockDim.x) {
      int other = order[j];
      if (other < 0) continue;
      const float* b = buf + other*6;
      if (a[5] != b[5]) continue;
      float dx = fminf(a[2],b[2]) - fmaxf(a[0],b[0]);
      float dy = fminf(a[3],b[3]) - fmaxf(a[1],b[1]);
      float inter = fmaxf(dx,0.f)*fmaxf(dy,0.f);
      float area_b = (b[2]-b[0])*(b[3]-b[1]);
      if (inter > 0 && inter/(area+area_b-inter+1.e-7f) > iou)
        order[j] = -1;
    }
    __syncthreads();
  }
  if (!tid) out[0] = float(kept);
}
)CUDA"
