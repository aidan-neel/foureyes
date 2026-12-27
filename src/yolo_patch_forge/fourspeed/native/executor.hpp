#pragma once
#include "cudnn_ops.hpp"
#include "nvrtc_kernels.hpp"
namespace fs {
struct Pinned {
  void *ptr = nullptr;
  Pinned() = default;
  Pinned(const Pinned &) = delete;
  ~Pinned() {
    if (ptr)
      cudaFreeHost(ptr);
  }
  void allocate(size_t bytes) { check(cudaHostAlloc(&ptr, bytes, cudaHostAllocDefault)); }
};
struct Letterbox {
  int height, width, top, left;
  float inv_ratio, px, py;
  Letterbox(int h, int w);
};
struct Batch {
  int n;
  Handle handle;
  struct Auxiliary {
    cudaStream_t stream = nullptr;
    cudaEvent_t join = nullptr;
    std::unique_ptr<Handle> handle;
    Buffer workspace;
    ~Auxiliary();
  } aux[2];
  cudaEvent_t fork_event = nullptr;
  std::vector<int> lanes;
  size_t fork_at = 0;
  Arena arena;
  Buffer candidates, count, detections, d_rgb;
  Pinned h_rgb_pinned, h_det_pinned;
  void reserve_rgb(size_t);
  void rgb(const IR &, Kernels &, const uint8_t *, int, int, float, float, int, float *, cudaStream_t);
  void detect(const IR &, Kernels &, float, float, int, float, float, float,
              float, float, void *, cudaStream_t);
  std::vector<Plan> plans;
  cudaGraph_t graph = nullptr;
  cudaGraphExec_t exec = nullptr, exec_heads = nullptr;
  cudaEvent_t finished = nullptr;
  explicit Batch(int batch) : n(batch) {}
  ~Batch();
  void prepare(const IR &, char *, Kernels &, cudaStream_t);
  void execute(const IR &, char *, Kernels &, cudaStream_t, cudaEvent_t *events = nullptr,
               bool heads_only = false);
  void sparse(const IR &, Kernels &, const void *, float, float, int, float, float, float,
              float, float, void *, cudaStream_t);
  void replay(const IR &, const void *, void *, cudaStream_t);
  void profile(const IR &, char *, Kernels &, cudaStream_t, const char *);
};
struct Engine {
  IR ir;
  Buffer weights;
  std::unique_ptr<Kernels> kernels;
  std::map<int, std::unique_ptr<Batch>> batches;
  int latest = 0, device = -1;
  explicit Engine(const char *path) : ir(path) {}
  void prepare(int, cudaStream_t);
  Batch &get(int);
};
} // namespace fs
