#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
namespace fs {
inline void require(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
struct Tensor {
  int h, w, c, last, element_bytes;
  size_t bytes(int batch) const { return size_t(batch) * h * w * c * element_bytes; }
};
struct Op {
  std::string kind, name;
  int x = -1, y = -1, other = -1, add = -1, k = 0, stride = 0, pad = 0, c0 = 0;
  bool silu = false;
  size_t weight = 0, bias = 0;
  std::vector<int> ins;
};
struct IR {
  int output_tensor = -1;
  std::vector<Tensor> tensors;
  std::vector<Op> ops;
  std::vector<char> blob;
  explicit IR(const char *path);
};
} // namespace fs
