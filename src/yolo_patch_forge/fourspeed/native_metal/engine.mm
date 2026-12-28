#include "engine.hpp"
#include <chrono>

static thread_local std::string error;
template <typename F> static int checked(F fn) {
  @autoreleasepool {
    try {
      @try {
        return fn();
      } @catch (NSException *e) {
        error = e.reason.UTF8String ?: "Objective-C error";
      }
    } catch (const std::exception &e) {
      error = e.what();
    }
    return -1;
  }
}
Buffer Engine::allocate(size_t bytes) {
  auto b = [device newBufferWithLength:bytes
                               options:MTLResourceStorageModeShared];
  fs::require(b, "Metal allocation failed");
  return b;
}
Engine::Engine(const char *path) {
  fs::require(path && queue, "missing Metal device or library");
  NSError *err = nil;
  auto lib = [device newLibraryWithURL:[NSURL fileURLWithPath:@(path)]
                                 error:&err];
  if (!lib)
    throw std::runtime_error(err.localizedDescription.UTF8String);
  auto make = [&](NSString *name) {
    NSError *failure = nil;
    auto p = [device
        newComputePipelineStateWithFunction:[lib newFunctionWithName:name]
                                      error:&failure];
    if (!p)
      throw std::runtime_error(failure.localizedDescription.UTF8String);
    return p;
  };
  resize = make(@"letterbox_rgb_u8_to_fp16");
  filter = make(@"filter_scores");
  rgb = allocate(640 * 640 * 3);
  scores = allocate(8400 * 4);
}
void Engine::forward() {
  fs::require(program, "no compiled graph");
  [program runWithMTLCommandQueue:queue
                      inputsArray:feeds
                     resultsArray:results
              executionDescriptor:nil];
}
static Engine &get(void *p) {
  fs::require(p, "missing engine");
  return *static_cast<Engine *>(p);
}
void *fs_metal_create(const char *path) {
  Engine *p = nullptr;
  checked([&] {
    p = new Engine(path);
    return 0;
  });
  return p;
}
const char *fs_metal_last_error() { return error.c_str(); }
void fs_metal_destroy(void *p) {
  @autoreleasepool {
    delete static_cast<Engine *>(p);
  }
}
int fs_metal_prepare(void *p, const char *path, int batch, int nhwc,
                     int optimization) {
  return checked([&] {
    auto &e = get(p);
    fs::require(batch == 1 || batch == 8, "expected B1 or B8");
    fs::require(optimization >= -1 && optimization <= 1,
                "invalid optimization");
    e.program = nil;
    e.feeds = nil;
    e.results = nil;
    e.weights = 0;
    e.batch = batch;
    e.nhwc = nhwc;
    e.input = e.allocate(batch * 3 * 640 * 640 * 2);
    e.output = e.allocate(batch * 84 * 8400 * 4);
    if (path)
      e.compile(path, optimization);
    return 0;
  });
}
void *fs_metal_buffer(void *p, int output) {
  if (!p)
    return nullptr;
  auto &e = get(p);
  return output ? e.output.contents : e.input.contents;
}
int fs_metal_run_fp16(void *p, const void *x) {
  return checked([&] {
    auto &e = get(p);
    fs::require(x && e.input, "missing input");
    if (x != e.input.contents)
      memcpy(e.input.contents, x, e.input.length);
    e.forward();
    return 0;
  });
}
int fs_metal_run_static(void *p) {
  return checked([&] {
    get(p).forward();
    return 0;
  });
}
int fs_metal_letterbox(void *p, const uint8_t *x, int w, int h) {
  return checked([&] {
    get(p).letterbox(x, w, h);
    return 0;
  });
}
int fs_metal_post(void *p, const float *raw, int w, int h, float conf,
                  float iou, int limit, int gpu, float *dst) {
  return checked(
      [&] { return get(p).post(raw, w, h, conf, iou, limit, gpu, dst); });
}
int fs_metal_run_e2e_rgb(void *p, const uint8_t *x, int w, int h, float conf,
                         float iou, int limit, int gpu, float *dst,
                         double *ms) {
  return checked([&] {
    auto &e = get(p);
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    e.letterbox(x, w, h);
    auto pre = Clock::now();
    e.forward();
    auto model = Clock::now();
    int n = e.post(static_cast<float *>(e.output.contents), w, h, conf, iou,
                   limit, gpu, dst);
    if (ms) {
      using Millis = std::chrono::duration<double, std::milli>;
      ms[0] = Millis(pre - start).count();
      ms[1] = Millis(model - pre).count();
      ms[2] = Millis(Clock::now() - model).count();
    }
    return n;
  });
}
int fs_metal_memory_stats(void *p, uint64_t *b) {
  return checked([&] {
    auto &e = get(p);
    fs::require(b, "missing stats");
    b[0] = e.device.currentAllocatedSize;
    b[1] = e.weights;
    b[2] = e.input.length;
    b[3] = e.output.length;
    b[4] = e.rgb.length + e.scores.length;
    return 0;
  });
}
