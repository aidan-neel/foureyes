#pragma once
#include "../native/ir.hpp"

// V2 is a JSON manifest plus an aligned OHWI binary. Share the CPU-only
// parser and its shape, lifetime, offset and weight bounds checks with CUDA.
struct MetalIR : fs::IR {
  explicit MetalIR(const char *path) : IR(path) {
    fs::require(ops.size() == 116 && tensors.size() == 121,
                "expected YOLO11s IR v2");
  }
};
