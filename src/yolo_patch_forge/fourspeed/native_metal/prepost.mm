#include "engine.hpp"
#include <algorithm>
#include <arm_neon.h>
#include <cmath>

struct Geometry {
  int w, h, nw, nh, nhwc;
  Geometry(int width, int height, int layout)
      : w(width), h(height), nhwc(layout) {
    fs::require(w > 0 && h > 0 && w <= 16384 && h <= 16384,
                "invalid RGB dimensions");
    double ratio = 640. / std::max(w, h);
    nw = std::nearbyint(w * ratio);
    nh = std::nearbyint(h * ratio);
    fs::require(nw && nh, "empty resize");
  }
};

void Engine::dispatch(Pipeline kernel, Buffer src, Buffer dst, const void *args,
                      size_t bytes, int width, int height,
                      MPSCommandBuffer *pending) {
  id<MTLCommandBuffer> command = pending ?: [queue commandBuffer];
  auto encoder = [command computeCommandEncoder];
  [encoder setComputePipelineState:kernel];
  [encoder setBuffer:src offset:0 atIndex:0];
  [encoder setBuffer:dst offset:0 atIndex:1];
  [encoder setBytes:args length:bytes atIndex:2];
  [encoder dispatchThreads:MTLSizeMake(width, height, 1)
      threadsPerThreadgroup:MTLSizeMake(32, height == 1 ? 1 : 8, 1)];
  [encoder endEncoding];
  if (!pending)
    finish(command);
}
void Engine::finish(id<MTLCommandBuffer> command) {
  [command commit];
  [command waitUntilCompleted];
  // MPSGraph can commitAndContinue internally, even with options=None.
  if (!first)
    split = false;
  auto start = first ?: command;
  first = nil;
  gpuMs = (command.GPUEndTime - start.GPUStartTime) * 1000;
  fs::require(start.status != MTLCommandBufferStatusError,
              "initial Metal submission failed");
  if (command.status != MTLCommandBufferStatusCompleted)
    throw std::runtime_error(command.error.localizedDescription.UTF8String
                                 ?: "Metal dispatch failed");
}

void Engine::letterbox(const uint8_t *src, int w, int h,
                       MPSCommandBuffer *command) {
  fs::require(batch == 1 && src && input, "expected B1 RGB");
  Geometry g(w, h, nhwc);
  size_t bytes = 3ull * w * h;
  if (rgb.length < bytes)
    rgb = allocate(bytes);
  memcpy(rgb.contents, src, bytes);
  dispatch(resize, rgb, input, &g, sizeof(g), 640, 640, command);
}

static bool overlaps(const Box &a, const Box &b, float threshold) {
  if (a.cls != b.cls)
    return false;
  float w = std::min(a.r, b.r) - std::max(a.l, b.l),
        h = std::min(a.b, b.b) - std::max(a.t, b.t);
  if (w <= 0 || h <= 0)
    return false;
  float inter = w * h;
  return inter /
             ((a.r - a.l) * (a.b - a.t) + (b.r - b.l) * (b.b - b.t) - inter) >
         threshold;
}

int Engine::post(const float *raw, int w, int h, float conf, float iou,
                 int limit, bool gpu, float *dst) {
  fs::require(raw && dst && output && limit > 0 && limit <= 8400 && conf >= 0 &&
                  conf <= 1 && iou >= 0 && iou <= 1,
              "bad post parameters");
  constexpr int n = 8400;
  auto best = static_cast<float *>(scores.contents);
  if (gpu) {
    if (raw != output.contents)
      memcpy(output.contents, raw, 84 * n * sizeof(float));
    dispatch(filter, output, scores, &conf, sizeof(conf), n, 1);
  } else {
    std::fill_n(best, n, conf);
    for (int c = 4; c < 84; c++)
      for (int i = 0; i < n; i += 4)
        vst1q_f32(best + i,
                  vmaxq_f32(vld1q_f32(best + i), vld1q_f32(raw + c * n + i)));
  }
  int count = 0;
  for (int i = 0; i < n; i++) {
    if (!(best[i] > conf))
      continue;
    int cls = 0;
    while (cls < 80 && raw[(4 + cls) * n + i] != best[i])
      ++cls;
    float x = raw[i], y = raw[n + i], dx = raw[2 * n + i] * .5f,
          dy = raw[3 * n + i] * .5f;
    boxes[count++] = {x - dx, y - dy, x + dx, y + dy, best[i], cls, i};
  }
  return suppress(boxes.data(), count, w, h, iou, limit, dst, false);
}
int Engine::suppress(Box *items, int count, int w, int h, float iou, int limit,
                     float *dst, bool scaled) {
  Geometry g(w, h, nhwc);
  std::sort(items, items + count, [](const Box &a, const Box &b) {
    return a.score == b.score ? a.index < b.index : a.score > b.score;
  });
  int kept = 0;
  double inv = std::max(w, h) / 640.;
  auto scale = [&](float x, int size, int resized) {
    if (scaled)
      return std::clamp(double(x), 0., double(size));
    return std::clamp((x - (640 - resized) * .5) * inv, 0., double(size));
  };
  for (int i = 0; i < count && kept < limit; i++) {
    auto b = items[i];
    if (std::any_of(items, items + kept,
                    [&](const Box &a) { return overlaps(a, b, iou); }))
      continue;
    items[kept++] = b;
    *dst++ = scale(b.l, w, g.nw);
    *dst++ = scale(b.t, h, g.nh);
    *dst++ = scale(b.r, w, g.nw);
    *dst++ = scale(b.b, h, g.nh);
    *dst++ = b.score;
    *dst++ = b.cls;
  }
  return kept;
}

void Engine::decode(MPSCommandBuffer *command, int w, int h, float conf) {
  bool gate = w != 0;
  Geometry g(gate ? w : 640, gate ? h : 640, nhwc);
  if (gate)
    *static_cast<unsigned *>(candidates.contents) = 0;
  auto enc = [command computeCommandEncoder];
  [enc setComputePipelineState:gate ? sparse : dense];
  [enc setBuffer:gate ? candidates : output offset:0 atIndex:3];
  if (gate)
    [enc setBuffer:output offset:0 atIndex:4];
  unsigned offset = 0;
  for (int i = 0; i < 3; ++i) {
    unsigned grid = 80 >> i, n = grid * grid;
    struct {
      unsigned grid, offset;
      float threshold, confidence, inv, padX, padY;
    } args = {grid,
              offset,
              gate ? std::log(conf / (1 - conf)) : 0,
              conf,
              std::max(w, h) / 640.f,
              (640 - g.nw) * .5f,
              (640 - g.nh) * .5f};
    [enc setBuffer:heads[i] offset:0 atIndex:0];
    [enc setBuffer:heads[i + 3] offset:0 atIndex:1];
    [enc setBytes:&args length:sizeof(args) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(gate ? n / 4 : n, batch, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    offset += n;
  }
  [enc endEncoding];
}
int Engine::collect(int w, int h, float iou, int limit, float *dst) {
  static_assert(sizeof(Box) == 28);
  auto data = static_cast<unsigned *>(candidates.contents);
  unsigned count = *data;
  fs::require(count <= 8400, "invalid candidate count");
  auto items = reinterpret_cast<Box *>(data + 1);
  if (count > 512) {
    // Dense output is idle during sparse inference. Reuse it for overflow.
    std::copy_n(items, 512, boxes.data());
    std::copy_n(static_cast<Box *>(output.contents), count - 512,
                boxes.data() + 512);
    items = boxes.data();
  }
  return suppress(items, count, w, h, iou, limit, dst, true);
}
