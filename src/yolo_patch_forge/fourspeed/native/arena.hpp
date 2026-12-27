#pragma once
#include "ir.hpp"
#include <cuda_runtime_api.h>
// The runtime wheel omits CCCL. Host cuBLAS declarations only need opaque half types.
#if !__has_include(<nv/target>)
#define __CUDA_FP16_H__
#define __CUDA_BF16_H__
struct __half;
struct __nv_bfloat16;
#endif
#include <cublas_v2.h>
namespace fs {
inline void check(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}
struct Buffer {
  char *ptr = nullptr;
  size_t size = 0;
  Buffer() = default;
  Buffer(const Buffer &) = delete;
  ~Buffer() {
    if (ptr)
      cudaFree(ptr);
  }
  void allocate(size_t n) {
    if (n)
      check(cudaMalloc((void **)&ptr, n));
    size = n;
  }
};
inline void blas(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(cublasGetStatusString(status));
}
struct Attention {
  bool fp16 = false;
  cublasHandle_t handle = nullptr;
  static constexpr size_t blas_bytes = 4 << 20;
  static constexpr size_t scratch(int batch) {
    return blas_bytes + size_t(batch) * 4 * 400 * (128 * 2 + 400 * (4 + 2));
  }
  void bind(cudaStream_t stream, void *workspace) {
    if (!handle)
      return;
    blas(cublasSetStream(handle, stream));
    blas(cublasSetWorkspace(handle, workspace, blas_bytes));
  }
  ~Attention() {
    if (handle)
      cublasDestroy(handle);
  }
};
struct Arena {
  Buffer data, workspace;
  Attention attention;
  std::vector<size_t> offsets;
  std::vector<int> strides;
  std::vector<bool> skip_op;
  int stride(int id) const { return id < 0 ? 0 : strides.at(id); }
  void *operator[](int id) const { return id < 0 ? nullptr : data.ptr + offsets.at(id); }
  size_t layout(const IR &, int, bool parallel = false);
};
} // namespace fs
