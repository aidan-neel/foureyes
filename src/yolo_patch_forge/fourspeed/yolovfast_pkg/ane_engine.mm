#include "engine.hpp"

// The packaged API always uses NEON letterboxing. Core ML needs the shared
// input buffer, but none of the GPU pipelines loaded by the full engine.
Engine::Engine(const char *) {
  fs::require(device, "missing Metal device");
  scores = allocate(8400 * sizeof(float));
}

Buffer Engine::allocate(size_t bytes) {
  auto buffer = [device newBufferWithLength:bytes
                                   options:MTLResourceStorageModeShared];
  fs::require(buffer, "Metal allocation failed");
  return buffer;
}
