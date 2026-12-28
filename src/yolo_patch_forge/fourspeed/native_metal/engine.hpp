#pragma once
#include "../native/ir.hpp"
#include "api.h"
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <array>
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
struct Box {
  float l, t, r, b, score;
  int cls, index;
};
struct Engine {
  id<MTLDevice> device = MTLCreateSystemDefaultDevice();
  id<MTLCommandQueue> queue = [device newCommandQueue];
  Pipeline resize, filter;
  Buffer rgb, input, output, scores;
  MPSGraphExecutable *program = nil;
  NSArray<MPSGraphTensorData *> *feeds = nil, *results = nil;
  int batch = 1, nhwc = 0;
  size_t weights = 0;
  std::array<Box, 8400> boxes;
  Buffer allocate(size_t bytes);
  explicit Engine(const char *path);
  void compile(const char *path, int optimization);
  void forward();
  void letterbox(const uint8_t *src, int w, int h);
  int post(const float *raw, int w, int h, float conf, float iou, int limit,
           bool gpu, float *dst);
  void dispatch(Pipeline kernel, Buffer src, Buffer dst, const void *args,
                size_t bytes, int width, int height);
};
