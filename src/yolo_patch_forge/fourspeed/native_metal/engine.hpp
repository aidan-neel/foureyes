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
  Pipeline resize, filter, dense, sparse;
  bool rawHeads = false, neon = false;
  std::array<Buffer, 6> heads{};
  Buffer candidates;
  void decode(MPSCommandBuffer *command, int w = 0, int h = 0, float conf = 0);
  int suppress(Box *items, int count, int w, int h, float iou, int limit,
               float *dst, bool scaled);
  int collect(int w, int h, float iou, int limit, float *dst);
  Buffer rgb, input, output, scores;
  MPSGraphExecutable *program = nil;
  NSArray<MPSGraphTensorData *> *feeds = nil, *results = nil;
  int batch = 1, nhwc = 0;
  size_t weights = 0;
  std::array<Box, 8400> boxes;
  Buffer allocate(size_t bytes);
  explicit Engine(const char *path);
  void compile(const char *path, int optimization);
  void forward(MPSCommandBuffer *command = nil);
  void finish(id<MTLCommandBuffer> command);
  Buffer probe;
  int tap = 0;
  bool split = false;
  id<MTLCommandBuffer> first = nil;
  std::array<uint8_t, 121> promote{};
  double gpuMs = 0;
  void letterbox(const uint8_t *src, int w, int h,
                 MPSCommandBuffer *command = nil);
  int post(const float *raw, int w, int h, float conf, float iou, int limit,
           bool gpu, float *dst);
  void dispatch(Pipeline kernel, Buffer src, Buffer dst, const void *args,
                size_t bytes, int width, int height,
                MPSCommandBuffer *pending = nil);
};
