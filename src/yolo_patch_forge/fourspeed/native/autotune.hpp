#pragma once
#include "cudnn_ops.hpp"
#include "nvrtc_kernels.hpp"
#include <cstdlib>
#include <tuple>
namespace fs {
inline std::string env(const char *name, const char *fallback = "") {
  auto value = std::getenv(name);
  return value ? value : fallback;
}
struct Tuner {
  using Key = std::tuple<int, std::string, bool, int, int, int>;
  using Shape = std::tuple<int, int, int, int, int, int, int, int, bool, bool, int, int, int, bool>;
  std::map<Shape, Choice> shapes;
  std::map<Key, Choice> cache;
  std::string path = env("FS_PLAN_CACHE"), precision = env("FS_FP16_ACC", "0");
  bool tune = env("FS_AUTOTUNE") == "1", dirty = false;
  Buffer scratch;
  Tuner();
  void save();
  bool half(const std::string &) const;
  Plan select(cudnnHandle_t, const IR &, const Op &, int, const Arena &, char *, Kernels &);
};
} // namespace fs
