#include "nvrtc_kernels.hpp"
#include <nvrtc.h>
namespace fs {
static const char *source = R"CUDA(
#include <cuda_fp16.h>
#define KERNEL extern "C" __global__ void
#define INDEX int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return
__device__ float sigmoid(float x){return 1.f/(1.f+expf(-x));}
KERNEL post(half* y,const float* bias,const half* add,int c,int silu,int ys,int as,int n){
 INDEX;
 int p=i/c,j=i%c;
 float v=__half2float(y[p*ys+j])+(bias?bias[i%c]:0.f);
 if(silu)v*=sigmoid(v);
 y[p*ys+j]=__float2half(v+(add?__half2float(add[p*as+j]):0.f));
}
KERNEL rgb(const half* x,half* y,const half* w,const float* b,int n){
 INDEX;
 int c=i%32,p=i/32;
 float v=b[c];
 for(int r=0;r<3;r++)for(int s=0;s<3;s++){
 int a=p/320%320*2+r-1,d=p%320*2+s-1;
 if(unsigned(a)<640 && unsigned(d)<640)
 for(int j=0;j<3;j++)v+=__half2float(x[((p/102400*640+a)*640+d)*3+j])*__half2float(w[((c*3+r)*3+s)*3+j]);
 }
 y[i]=__float2half(v*sigmoid(v));
}
KERNEL depth_fallback(const half2* x,half2* y,const half* w,const float* b,int h,int width,int c,int n){
 INDEX;
 int j=i%c,p=i/c;
 float u=b[2*j],v=b[2*j+1];
 #pragma unroll
 for(int r=-1;r<=1;r++)for(int s=-1;s<=1;s++){
 if(unsigned(p/width%h+r)>=h || unsigned(p%width+s)>=width)continue;
 float2 z=__half22float2(x[i+(r*width+s)*c]);
 int k=18*j+(r+1)*3+s+1;
 u+=z.x*__half2float(w[k]);v+=z.y*__half2float(w[k+9]);
 }
 y[i]=__floats2half2_rn(u*sigmoid(u),v*sigmoid(v));
}
// 128-bit vectorized (uint4 = 8 halfs/thread) coalesced memory ops!
KERNEL split_v8(const uint4* __restrict__ x, uint4* __restrict__ a, uint4* __restrict__ b,
                int c0v, int c1v, int stride0, int stride1) {
  int p = blockIdx.x;
  int cv = c0v + c1v;
  const uint4* xp = x + size_t(p) * cv;
  uint4* ap = a + size_t(p) * stride0;
  uint4* bp = b + size_t(p) * stride1;
  for (int i = threadIdx.x; i < cv; i += blockDim.x) {
    uint4 val = xp[i];
    if (i < c0v) ap[i] = val;
    else bp[i - c0v] = val;
  }
}
KERNEL slice_hi_v8(const uint4* __restrict__ x, uint4* __restrict__ y,
                   int c0v, int c1v, int totv, int npix) {
  int total = npix * c1v;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int p = idx / c1v;
  int j = idx - p * c1v;
  y[idx] = x[size_t(p) * totv + c0v + j];
}
KERNEL cat2_v8(const uint4* __restrict__ a, const uint4* __restrict__ b,
               uint4* __restrict__ y, int av, int bv, int npix) {
  int cv = av + bv;
  int total = npix * cv;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int p = idx / cv;
  int j = idx - p * cv;
  y[idx] = (j < av) ? a[size_t(p) * av + j] : b[size_t(p) * bv + (j - av)];
}
KERNEL cat3_v8(const uint4* __restrict__ a, const uint4* __restrict__ b,
               const uint4* __restrict__ z, uint4* __restrict__ y,
               int av, int bv, int zv, int npix) {
  int cv = av + bv + zv;
  int total = npix * cv;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int p = idx / cv;
  int j = idx - p * cv;
  y[idx] = (j < av) ? a[size_t(p) * av + j]
                    : (j < av + bv ? b[size_t(p) * bv + (j - av)]
                                   : z[size_t(p) * zv + (j - av - bv)]);
}
KERNEL up2x_add_silu_v8(const uint4* __restrict__ hi, const uint4* __restrict__ lo,
                        uint4* __restrict__ y, int h_hi, int w_hi, int cv, int batch, int out_stride_v8) {
  int total = batch * h_hi * w_hi * cv;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int j = idx % cv;
  int p = idx / cv;
  int x = p % w_hi;
  int tmp = p / w_hi;
  int yy = tmp % h_hi;
  int b = tmp / h_hi;
  int w_lo = w_hi >> 1;
  int h_lo = h_hi >> 1;
  int lo_idx = (((b * h_lo + (yy >> 1)) * w_lo + (x >> 1)) * cv) + j;
  uint4 vh = hi[idx];
  uint4 vl = lo[lo_idx];
  half2* hh = reinterpret_cast<half2*>(&vh);
  half2* hl = reinterpret_cast<half2*>(&vl);
  #pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 fh = __half22float2(hh[k]);
    float2 fl = __half22float2(hl[k]);
    float s0 = fh.x + fl.x;
    float s1 = fh.y + fl.y;
    hh[k] = __floats2half2_rn(s0 * sigmoid(s0), s1 * sigmoid(s1));
  }
  y[p * out_stride_v8 + j] = vh;
}
KERNEL up_v8(const uint4* __restrict__ x, uint4* __restrict__ y, int h_lo, int w_lo, int cv, int batch) {
  int h_hi = h_lo * 2, w_hi = w_lo * 2;
  int total = batch * h_hi * w_hi * cv;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  int j = idx % cv;
  int p = idx / cv;
  int px = p % w_hi;
  int tmp = p / w_hi;
  int py = tmp % h_hi;
  int b = tmp / h_hi;
  y[idx] = x[(((b * h_lo + (py >> 1)) * w_lo + (px >> 1)) * cv) + j];
}
)CUDA"
#include "spatial.cuh"
#include "detection.cuh"
#include "sparse.cuh"
#include "letterbox.cuh"
;
static void rtc(nvrtcResult r) { require(r == NVRTC_SUCCESS, nvrtcGetErrorString(r)); }
std::vector<char> compile_kernels() {
  struct Program {
    nvrtcProgram p = nullptr;
    ~Program() {
      if (p)
        nvrtcDestroyProgram(&p);
    }
  } prog;
  rtc(nvrtcCreateProgram(&prog.p, source, "fourspeed.cu", 0, nullptr, nullptr));
  const char *opts[] = {"--gpu-architecture=sm_86", "--std=c++17", "-I" CUDA_HEADERS,
                        "-I" CRT_HEADERS};
  size_t n;
  if (nvrtcCompileProgram(prog.p, 4, opts) != NVRTC_SUCCESS) {
    rtc(nvrtcGetProgramLogSize(prog.p, &n));
    std::string log(n, 0);
    rtc(nvrtcGetProgramLog(prog.p, log.data()));
    throw std::runtime_error(log);
  }
  rtc(nvrtcGetCUBINSize(prog.p, &n));
  std::vector<char> cubin(n);
  rtc(nvrtcGetCUBIN(prog.p, cubin.data()));
  return cubin;
}
static void driver(CUresult r) {
  if (r == CUDA_SUCCESS)
    return;
  const char *err = nullptr;
  cuGetErrorString(r, &err);
  throw std::runtime_error(err ? err : "CUDA driver failure");
}
Kernels::Kernels() {
  auto bin = compile_kernels();
  driver(cuModuleLoadDataEx(&module, bin.data(), 0, nullptr, nullptr));
}
Kernels::~Kernels() {
  if (module)
    cuModuleUnload(module);
}
void Kernels::launch(const char *name, dim3 blocks, int threads, cudaStream_t stream, void **args) {
  auto &f = funcs[name];
  if (!f)
    driver(cuModuleGetFunction(&f, module, name));
  driver(cuLaunchKernel(f, blocks.x, blocks.y, blocks.z, threads, 1, 1, 0, stream, args, nullptr));
}
void Kernels::sparse(const Op &decode, const Arena &a, float threshold, float iou, int limit,
                     float ratio, float px, float py, float w, float h, void *buf, void *count,
                     void *out, cudaStream_t stream) {
  int offset = 0;
  for (int i = 0; i < 3; ++i) {
    int g = 80 >> i;
    auto box = a[decode.ins[i]], cls = a[decode.ins[i + 3]];
    void *args[] = {&box, &cls, &g, &offset, &threshold, &ratio, &px, &py, &w, &h, &buf, &count};
    launch("sparse_decode_filter", (g * g + 127) / 128, 128, stream, args);
    offset += g * g;
  }
  void *args[] = {&buf, &count, &out, &iou, &limit};
  launch("single_block_nms", 1, 256, stream, args);
}
void Kernels::run(const IR &ir, const Op &o, int batch, const Arena &a, char *weights,
                  cudaStream_t stream, int mode) {
  auto grid = [&](const char *name, dim3 blocks, int threads, auto... args) {
    void *params[] = {&args...};
    launch(name, blocks, threads, stream, params);
  };
  auto flat = [&](const char *name, int n, auto... args) {
    grid(name, (n + 255) / 256, 256, args..., n);
  };
  auto y = a[o.y], x = a[o.x];
  auto t = ir.tensors[o.y];
  int n = batch * t.h * t.w * t.c;
  auto w = weights + o.weight, b = weights + o.bias;
  auto &k = o.kind;
  if (k == "conv") {
    if (mode == 4)
      flat("rgb", n, x, y, w, b);
    else
      flat("post", n, y, mode == 3 ? b : nullptr, a[o.add], t.c, int(o.silu),
           a.stride(o.y), a.stride(o.add));
  } else if (k == "dwconv" && t.c >= 64 && (t.c & (t.c - 1)) == 0) {
    grid("depth", dim3((t.w + 7) / 8, (t.h + 3) / 4, batch * t.c / 64), 256,
         x, y, w, b, t.h, t.w, t.c / 8);
  } else if (k == "dwconv")
    flat("depth_fallback", n / 2, x, y, w, b, t.h, t.w, t.c / 2);
  else if (k == "split2") {
    int c0v = t.c / 8, c1v = ir.tensors[o.other].c / 8;
    int npix = batch * t.h * t.w;
    int threads = std::min(256, std::max(32, ((c0v + c1v + 31) / 32) * 32));
    grid("split_v8", npix, threads, x, y, a[o.other], c0v, c1v,
         a.stride(o.y) / 8, a.stride(o.other) / 8);
  } else if (k == "slice_hi") {
    int c0v = o.c0 / 8, c1v = t.c / 8, totv = ir.tensors[o.x].c / 8;
    int npix = batch * t.h * t.w;
    int total = npix * c1v;
    grid("slice_hi_v8", (total + 255) / 256, 256, x, y, c0v, c1v, totv, npix);
  } else if (k == "concat") {
    int npix = batch * t.h * t.w;
    int u = o.ins[0], v = o.ins[1];
    int av = ir.tensors[u].c / 8, bv = ir.tensors[v].c / 8;
    if (o.ins.size() == 2) {
      int total = npix * (av + bv);
      grid("cat2_v8", (total + 255) / 256, 256, a[u], a[v], y, av, bv, npix);
    } else {
      int z = o.ins[2], zv = ir.tensors[z].c / 8;
      int total = npix * (av + bv + zv);
      grid("cat3_v8", (total + 255) / 256, 256, a[u], a[v], a[z], y, av, bv, zv, npix);
    }
  } else if (k == "up2x_add_silu") {
    int cv = t.c / 8;
    int total = batch * t.h * t.w * cv;
    grid("up2x_add_silu_v8", (total + 255) / 256, 256, a[o.ins[0]], a[o.ins[1]], y, t.h, t.w, cv,
         batch, a.stride(o.y) / 8);
  } else if (k == "upsample2x") {
    int cv = t.c / 8;
    int total = batch * t.h * t.w * cv;
    grid("up_v8", (total + 255) / 256, 256, x, y, t.h / 2, t.w / 2, cv, batch);
  } else if (k == "sppf_pool")
    grid("pool", dim3(16, batch), 800, x, y);
  else if (k == "c2psa_attn") {
    const int heads = batch * 4, rows = heads * 400;
    auto q = a.workspace.ptr + Attention::blas_bytes;
    auto key = q + rows * 32 * 2;
    auto v = key + rows * 32 * 2;
    auto score = v + rows * 64 * 2;
    bool fp16 = a.attention.fp16;
    auto prob = score + rows * 400 * (fp16 ? 2 : 4);
    auto type = fp16 ? CUDA_R_16F : CUDA_R_32F;
    auto compute = fp16 ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
    auto handle = a.attention.handle;
    const float scale = 0.1767766952966369f, zero = 0, one = 1;
    // The runtime wheel may only declare __half. Pass IEEE binary16 host scalars.
    const _Float16 scale16 = static_cast<_Float16>(scale), zero16 = 0, one16 = 1;
    const void *alpha = fp16 ? static_cast<const void *>(&scale16) : &scale;
    const void *beta = fp16 ? static_cast<const void *>(&zero16) : &zero;
    const void *unit = fp16 ? static_cast<const void *>(&one16) : &one;
    grid("unpack", rows / 16, 256, x, q, key, v);
    // Row-major Q K^T and P V are column-major K^T Q and V P.
    blas(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, 400, 400, 32,
         alpha, key, CUDA_R_16F, 32, 400 * 32, q, CUDA_R_16F, 32, 400 * 32,
         beta, score, type, 400, 400 * 400, heads, compute,
         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    grid(fp16 ? "softmax16" : "softmax", rows / 4, 128, score, prob);
    // Scores are dead after softmax.
    blas(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, 64, 400, 400,
         unit, v, CUDA_R_16F, 64, 400 * 64, prob, CUDA_R_16F, 400, 400 * 400,
         beta, score, type, 64, 400 * 64, heads, compute,
         CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    grid(fp16 ? "position16" : "position", dim3(3, 5, heads), 256, v, y, w, b, score);
  } else if (k == "detect_decode") {
    int offset = 0;
    for (int i = 0; i < 3; i++) {
      int g = 80 >> i;
      grid("decode", dim3((g * g + 31) / 32, batch), 128, a[o.ins[i]], a[o.ins[i + 3]], y, g, offset);
      offset += g * g;
    }
  }
}
} // namespace fs
