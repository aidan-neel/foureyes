#pragma once
#include "arena.hpp"
#include <cudnn.h>
#include <memory>
namespace fs {
inline void dn(cudnnStatus_t s) {
  if (s != CUDNN_STATUS_SUCCESS)
    throw std::runtime_error(cudnnGetErrorString(s));
}
struct Handle {
  cudnnHandle_t h = nullptr;
  Handle() { dn(cudnnCreate(&h)); }
  ~Handle() { cudnnDestroy(h); }
};
inline constexpr size_t workspace_limit = 64 << 20;
struct Choice {
  // 0 full (including linear), 1 sigmoid/mul, 2 bias, 3 plain, 4 RGB
  int plan_mode = 0, heuristic = 0, index = 0;
  bool half = false;
};
struct Plan : Choice {
  using D = cudnnBackendDescriptor_t;
  struct Destroy {
    void operator()(D d) const { cudnnBackendDestroyDescriptor(d); }
  };
  std::vector<std::unique_ptr<std::remove_pointer_t<D>, Destroy>> owned;
  std::vector<int64_t> ids;
  std::vector<void *> ptrs;
  D plan = nullptr, pack = nullptr;
  size_t workspace = 0;
  D make(cudnnBackendDescriptorType_t);
  D graph(cudnnHandle_t, const IR &, const Op &, int, const Arena &, char *);
  std::vector<D> configs(D, int);
  void finalize(cudnnHandle_t, D);
  void bind(void *);
};
} // namespace fs
