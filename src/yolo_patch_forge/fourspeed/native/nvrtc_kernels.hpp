#pragma once
#include "arena.hpp"
#include <cuda.h>
#include <map>
namespace fs {
std::vector<char> compile_kernels();
struct Kernels {
  CUmodule module = nullptr;
  std::map<std::string, CUfunction> funcs;
  Kernels();
  ~Kernels();
  void launch(const char *, dim3, int, cudaStream_t, void **);
  void sparse(const Op &, const Arena &, float, float, int, float, float, float, float, float,
              void *, void *, void *, cudaStream_t);
  void run(const IR &, const Op &, int, const Arena &, char *, cudaStream_t, int mode = 0);
};
} // namespace fs
