#include "coreml_api.h"
#include "coreml_post.hpp"
#import <CoreML/CoreML.h>
#include <chrono>

namespace {
using namespace coreml;
thread_local std::string failure;
template <class F> int checked(F fn) {
  @autoreleasepool {
    try {
      @try {
        return fn();
      } @catch (NSException *ex) {
        failure = ex.reason.UTF8String ?: "CoreML exception";
      }
    } catch (const std::exception &e) {
      failure = e.what();
    }
    return -1;
  }
}
void check(NSError *error) {
  if (error)
    throw std::runtime_error(error.localizedDescription.UTF8String);
}
struct Runtime {
  MLModel *model;
  MLMultiArray *input;
  MLDictionaryFeatureProvider *features;
  MLPredictionOptions *options;
  Engine metal;
  bool raw;
  int batch;
  void *buffers[7] = {};
  uint64_t bytes = 0;
  Runtime(const char *lib, const char *path, int b, bool r, int unit)
      : metal(lib), raw(r), batch(b) {
    fs::require(path && (b == 1 || b == 8) && unit >= 0 && unit < 3,
                "bad CoreML configuration");
    auto config = [MLModelConfiguration new];
    MLComputeUnits modes[] = {MLComputeUnitsAll,
                              MLComputeUnitsCPUAndNeuralEngine,
                              MLComputeUnitsCPUAndGPU};
    config.computeUnits = modes[unit];
    NSError *err = nil;
    model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:@(path)]
                              configuration:config
                                      error:&err];
    check(err);
    auto shape = @[ @(b), @3, @640, @640 ];
    auto desc = model.modelDescription;
    auto constraint = desc.inputDescriptionsByName[@"rgb"].multiArrayConstraint;
    fs::require([constraint.shape isEqual:shape] &&
                    constraint.dataType == MLMultiArrayDataTypeFloat16,
                "unexpected CoreML input");
    CVPixelBufferRef pixel = nullptr;
    NSDictionary *attrs =
        @{(__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey : @{}};
    fs::require(CVPixelBufferCreate(nullptr, 640, b * 3 * 640,
                                    kCVPixelFormatType_OneComponent16Half,
                                    (__bridge CFDictionaryRef)attrs,
                                    &pixel) == kCVReturnSuccess,
                "IOSurface creation failed");
    input = [[MLMultiArray alloc] initWithPixelBuffer:pixel shape:shape];
    CVPixelBufferRelease(pixel);
    fs::require(input && CVPixelBufferGetBytesPerRow(input.pixelBuffer) == 1280,
                "unexpected IOSurface stride");
    buffers[0] = input.dataPointer;
    metal.input =
        [metal.device newBufferWithBytesNoCopy:buffers[0]
                                        length:input.count * 2
                                       options:MTLResourceStorageModeShared
                                   deallocator:nil];
    fs::require(metal.input, "Metal IOSurface alias failed");
    features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
      @"rgb" : [MLFeatureValue featureValueWithMultiArray:input]
    }
                                                                 error:&err];
    check(err);
    NSMutableDictionary *outputs = [NSMutableDictionary dictionary];
    for (int i = 0; i < (raw ? 6 : 1); i++) {
      NSString *name =
          raw ? [NSString stringWithFormat:@"head%d", i] : @"decoded";
      auto spec = desc.outputDescriptionsByName[name].multiArrayConstraint;
      int side = 80 >> (i % 3);
      NSArray *expected = raw ? @[ @(b), @(i < 3 ? 64 : 80), @(side), @(side) ]
                              : @[ @(b), @84, @8400 ];
      auto type =
          raw ? MLMultiArrayDataTypeFloat16 : MLMultiArrayDataTypeFloat32;
      fs::require([spec.shape isEqual:expected] && spec.dataType == type,
                  "unexpected CoreML output");
      auto array = [[MLMultiArray alloc] initWithShape:expected
                                              dataType:type
                                                 error:&err];
      check(err);
      outputs[name] = array;
      buffers[i + 1] = array.dataPointer;
      bytes += array.count * (raw ? 2 : 4);
    }
    options = [MLPredictionOptions new];
    options.outputBackings = outputs;
  }
  int forward() {
    NSError *err = nil;
    auto result = [model predictionFromFeatures:features
                                        options:options
                                          error:&err];
    check(err);
    fs::require(result, "CoreML prediction failed");
    for (NSString *key in options.outputBackings) {
      MLMultiArray *target = options.outputBackings[key];
      fs::require(
          [result featureValueForName:key].multiArrayValue.dataPointer ==
              target.dataPointer,
          "output backing ignored");
    }
    return 0;
  }
  int letterbox(const uint8_t *rgb, int w, int h, int gpu, bool bgr = false) {
    fs::require(batch == 1 && rgb && w > 0 && w <= 16384 && h > 0 && h <= 16384,
                "invalid RGB input");
    if (gpu)
      metal.letterbox(rgb, w, h);
    else
      resize(rgb, w, h, (Half *)buffers[0], bgr);
    return 0;
  }
  int decode(float conf) {
    if (raw) {
      const Half *heads[6];
      for (int i = 0; i < 6; i++)
        heads[i] = (Half *)buffers[i + 1];
      return sparse(heads, conf, metal.boxes.data());
    }
    auto data = (const float *)buffers[1];
    auto best = (float *)metal.scores.contents;
    constexpr int n = 8400;
    std::fill_n(best, n, conf);
    for (int c = 4; c < 84; c++)
      for (int i = 0; i < n; i += 4)
        vst1q_f32(best + i,
                  vmaxq_f32(vld1q_f32(best + i), vld1q_f32(data + c * n + i)));
    int count = 0;
    for (int i = 0; i < n; i++) {
      if (!(best[i] > conf))
        continue;
      int cls = 0;
      while (cls < 80 && data[(cls + 4) * n + i] != best[i])
        cls++;
      float x = data[i], y = data[n + i], dx = data[2 * n + i] * .5f,
            dy = data[3 * n + i] * .5f;
      metal.boxes[count++] = {x - dx, y - dy, x + dx, y + dy, best[i], cls, i};
    }
    return count;
  }
};
Runtime &get(void *p) {
  fs::require(p, "missing CoreML handle");
  return *static_cast<Runtime *>(p);
}
} // namespace
void *fs_coreml_create(const char *lib, const char *path, int b, int raw,
                       int unit) {
  Runtime *p = nullptr;
  checked([&] {
    p = new Runtime(lib, path, b, raw, unit);
    return 0;
  });
  return p;
}
void fs_coreml_destroy(void *p) {
  @autoreleasepool {
    delete static_cast<Runtime *>(p);
  }
}
const char *fs_coreml_last_error() { return failure.c_str(); }
void *fs_coreml_buffer(void *p, int i) {
  return p && i >= 0 && i <= 6 ? get(p).buffers[i] : nullptr;
}
int fs_coreml_run_static(void *p) {
  return checked([&] { return get(p).forward(); });
}
int fs_coreml_run_fp16(void *p, const void *x) {
  return checked([&] {
    auto &e = get(p);
    fs::require(x, "missing input");
    if (x != e.buffers[0])
      memcpy(e.buffers[0], x, e.input.count * 2);
    return e.forward();
  });
}
int fs_coreml_letterbox(void *p, const uint8_t *rgb, int w, int h, int gpu) {
  return checked([&] { return get(p).letterbox(rgb, w, h, gpu); });
}
static int runE2E(void *p, const uint8_t *rgb, int w, int h, int gpu,
                  float conf, float iou, int limit, bool bgr, float *dst,
                  double *ms) {
  return checked([&] {
    auto &e = get(p);
    fs::require(limit > 0 && limit <= 8400 && ms && dst && conf >= 0 &&
                    conf <= 1 && iou >= 0 && iou <= 1,
                "bad post parameters");
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    auto mark = [&] {
      auto end = Clock::now();
      *ms++ = std::chrono::duration<double, std::milli>(end - start).count();
      start = end;
    };
    e.letterbox(rgb, w, h, gpu, bgr);
    mark();
    e.forward();
    mark();
    int count = e.decode(conf);
    mark();
    int kept = e.metal.suppress(e.metal.boxes.data(), count, w, h, iou, limit,
                                dst, false);
    mark();
    return kept;
  });
}
int fs_coreml_run_e2e_rgb(void *p, const uint8_t *rgb, int w, int h, int gpu,
                          float conf, float iou, float *dst, double *ms) {
  return runE2E(p, rgb, w, h, gpu, conf, iou, 300, false, dst, ms);
}
int fs_coreml_detect(void *p, const uint8_t *x, int w, int h, int bgr,
                     float conf, float iou, int limit, float *dst, double *ms) {
  return runE2E(p, x, w, h, 0, conf, iou, limit, bgr, dst, ms);
}
int fs_coreml_memory_stats(void *p, uint64_t *out) {
  return checked([&] {
    auto &e = get(p);
    fs::require(out, "missing stats");
    out[0] = e.metal.device.currentAllocatedSize;
    out[1] = e.input.count * 2;
    out[2] = e.bytes;
    return 0;
  });
}
