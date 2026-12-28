#include "coreml_post.hpp"
#include <chrono>
#include <dlfcn.h>
#include <filesystem>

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
  std::filesystem::path kernels;
  if (!path) {
    Dl_info info{};
    fs::require(dladdr(reinterpret_cast<void *>(fs_metal_create), &info),
                "cannot locate FourSpeed library");
    kernels = std::filesystem::path(info.dli_fname).parent_path() / "kernels.metallib";
    path = kernels.c_str();
  }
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
  dense = make(@"detect_dfl_dense");
  sparse = make(@"detect_dfl_sparse_filter");
  filter = make(@"filter_scores");
  rgb = allocate(640 * 640 * 3);
  scores = allocate(8400 * 4);
}
void Engine::forward(MPSCommandBuffer *command) {
  fs::require(program, "no compiled graph");
  if (neon && !command) {
    // Give MPSGraph the queue directly. No wrapper command to commit after
    // the executable internally commits and continues.
    [program runWithMTLCommandQueue:queue
                        inputsArray:feeds
                       resultsArray:results
                executionDescriptor:nil];
    gpuMs = 0;
    return;
  }
  bool standalone = !command;
  if (standalone)
    command = [MPSCommandBuffer commandBufferFromCommandQueue:queue];
  first = command.commandBuffer;
  [program encodeToCommandBuffer:command
                     inputsArray:feeds
                    resultsArray:results
             executionDescriptor:nil];
  split = first != command.commandBuffer;
  if (standalone && rawHeads)
    decode(command);
  if (standalone)
    finish(command);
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
  return fs_metal_prepare_ex(p, path, batch, nhwc, optimization, 0, nullptr, 0);
}
int fs_metal_prepare_ex(void *p, const char *path, int batch, int nhwc,
                        int optimization, int raw, const uint8_t *mask,
                        int tap) {
  return checked([&] {
    auto &e = get(p);
    fs::require(batch == 1 || batch == 8, "expected B1 or B8");
    fs::require(optimization >= -1 && optimization <= 1,
                "invalid optimization");
    e.first = nil;
    e.program = nil;
    e.feeds = nil;
    e.results = nil;
    e.weights = 0;
    fs::require(tap >= 0 && tap < 120 && !(tap && raw) &&
                    (path || (!tap && !raw)),
                "bad graph mode");
    e.tap = tap;
    e.probe = nil;
    e.heads = {};
    e.candidates = nil;
    fs::require(raw >= 0 && raw <= 2 && !(raw == 2 && nhwc),
                "invalid head layout");
    e.neon = raw == 2;
    e.rawHeads = raw != 0;
    e.promote.fill(0);
    if (mask)
      memcpy(e.promote.data(), mask, e.promote.size());
    e.batch = batch;
    e.nhwc = nhwc;
    e.input = e.allocate(batch * 3 * 640 * 640 * 2);
    e.output = e.neon ? nil : e.allocate(batch * 84 * 8400 * 4);
    if (path)
      e.compile(path, optimization);
    return 0;
  });
}
void *fs_metal_buffer(void *p, int output) {
  if (!p)
    return nullptr;
  auto &e = get(p);
  if (output >= 3 && output < 9)
    return e.heads[output - 3].contents;
  if (output == 2)
    return e.probe.contents;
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
int fs_metal_stage(void *p, int sparse, int w, int h) {
  return checked([&] {
    auto &e = get(p);
    fs::require(!(sparse && e.neon) && e.rawHeads && e.batch == 1 &&
                    e.program && w > 0 && h > 0,
                "expected B1 raw graph");
    auto command = [MPSCommandBuffer commandBufferFromCommandQueue:e.queue];
    if (sparse)
      e.decode(command, w, h, .25f);
    else
      e.forward(command);
    e.finish(command);
    return 0;
  });
}
int fs_metal_profile(void *p, double *ms, int *split) {
  return checked([&] {
    auto &e = get(p);
    fs::require(ms && split, "missing profile");
    fs::require(!e.neon || e.gpuMs > 0,
                "no command-buffer profile for direct execution");
    *ms = e.gpuMs;
    *split = e.split;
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
static int runE2E(void *p, const uint8_t *x, int w, int h, int gpu,
                  float conf, float iou, int limit, bool bgr, float *dst,
                  double *ms) {
  return checked([&] {
    auto &e = get(p);
    using Clock = std::chrono::steady_clock;
    auto start = Clock::now();
    MPSCommandBuffer *command =
        e.neon ? nil : [MPSCommandBuffer commandBufferFromCommandQueue:e.queue];
    fs::require(!bgr || e.neon, "BGR requires NEON");
    fs::require(!e.tap, "prefix graph has no detections");
    if (e.neon) {
      fs::require(x && e.batch == 1 && w > 0 && h > 0 && w <= 16384 &&
                      h <= 16384,
                  "expected B1 RGB");
      coreml::resize(x, w, h, static_cast<coreml::Half *>(e.input.contents), bgr);
    } else
      e.letterbox(x, w, h, command);
    auto pre = Clock::now();
    fs::require(dst && conf >= 0 && conf <= 1 && iou >= 0 && iou <= 1 &&
                    limit > 0 && limit <= 8400,
                "bad post parameters");
    e.forward(command);
    if (e.rawHeads && !e.neon)
      e.decode(command, w, h, conf);
    if (command)
      e.finish(command);
    auto model = Clock::now();
    int n;
    if (e.neon) {
      const coreml::Half *heads[6];
      for (int i = 0; i < 6; ++i)
        heads[i] = static_cast<const coreml::Half *>(e.heads[i].contents);
      auto boxes = e.boxes.data();
      int count = coreml::sparse(heads, conf, boxes);
      n = e.suppress(boxes, count, w, h, iou, limit, dst, false);
    } else if (e.rawHeads)
      n = e.collect(w, h, iou, limit, dst);
    else
      n = e.post(static_cast<float *>(e.output.contents), w, h, conf, iou,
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
int fs_metal_run_e2e_rgb(void *p, const uint8_t *x, int w, int h, float conf,
                         float iou, int limit, int gpu, float *dst,
                         double *ms) {
  return runE2E(p, x, w, h, gpu, conf, iou, limit, false, dst, ms);
}
int fs_metal_detect(void *p, const uint8_t *x, int w, int h, int bgr,
                     float conf, float iou, int limit, float *dst, double *ms) {
  return runE2E(p, x, w, h, 0, conf, iou, limit, bgr, dst, ms);
}
int fs_metal_memory_stats(void *p, uint64_t *b) {
  return checked([&] {
    auto &e = get(p);
    fs::require(b, "missing stats");
    b[0] = e.device.currentAllocatedSize;
    b[1] = e.weights;
    b[2] = e.input.length;
    b[3] = e.output.length;
    b[4] = e.rgb.length + e.scores.length + e.candidates.length;
    for (auto buf : e.heads)
      b[e.neon ? 3 : 4] += buf.length;
    return 0;
  });
}
