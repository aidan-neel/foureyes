#include "executor.hpp"
#include "autotune.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <climits>
#include <fstream>
#include <iomanip>
namespace fs {
Batch::Auxiliary::~Auxiliary() {
  handle.reset();
  if (join)
    cudaEventDestroy(join);
  if (stream)
    cudaStreamDestroy(stream);
}
Batch::~Batch() {
  if (finished) {
    cudaEventSynchronize(finished);
    cudaEventDestroy(finished);
  }
  if (exec_heads)
    cudaGraphExecDestroy(exec_heads);
  if (fork_event)
    cudaEventDestroy(fork_event);
  if (exec)
    cudaGraphExecDestroy(exec);
  if (graph)
    cudaGraphDestroy(graph);
}
void Batch::execute(const IR &ir, char *weights, Kernels &kernels, cudaStream_t s,
                    cudaEvent_t *events, bool heads_only) {
  if (events)
    check(cudaEventRecord(events[0], s));
  for (size_t i = 0; i < plans.size(); i++) {
    auto &op = ir.ops[i];
    if (fork_event && !events) {
      if (i == fork_at) {
        check(cudaEventRecord(fork_event, s));
        for (auto &a : aux)
          check(cudaStreamWaitEvent(a.stream, fork_event, 0));
      }
      if (op.kind == "detect_decode") {
        for (auto &a : aux) {
          check(cudaEventRecord(a.join, a.stream));
          check(cudaStreamWaitEvent(s, a.join, 0));
        }
      }
    }
    if (heads_only && op.kind == "detect_decode")
      break;
    if (arena.skip_op[i]) {
      if (events)
        check(cudaEventRecord(events[i + 1], s));
      continue;
    }
    auto &p = plans[i];
    auto lane = lanes[i] ? &aux[lanes[i] - 1] : nullptr;
    if (p.plan)
      dn(cudnnBackendExecute(lane ? lane->handle->h : handle.h, p.plan, p.pack));
    if (!p.plan || p.plan_mode >= 2)
      kernels.run(ir, op, n, arena, weights, lane && !events ? lane->stream : s, p.plan_mode);
    if (events)
      check(cudaEventRecord(events[i + 1], s));
  }
}
static int scale(const std::string &name) {
  if ((name.starts_with("m23.cv2.") || name.starts_with("m23.cv3.")) &&
      name.size() > 10 && name[9] == '.' && name[8] >= '0' && name[8] <= '2')
    return name[8] - '0';
  return -1;
}
void Batch::prepare(const IR &ir, char *weights, Kernels &kernels, cudaStream_t s) {
  dn(cudnnSetStream(handle.h, s));
  check(cudaEventCreateWithFlags(&finished, cudaEventDisableTiming));
  plans.resize(ir.ops.size());
  lanes.resize(plans.size());
  fork_at = plans.size() - 1;
  while (fork_at && scale(ir.ops[fork_at - 1].name) >= 0)
    --fork_at;
  bool parallel = env("FS_MULTI_STREAM", n == 1 ? "1" : "0") == "1" &&
                  fork_at < plans.size() - 1;
  if (parallel) {
    std::vector<int> producers(ir.tensors.size(), -1);
    for (size_t i = fork_at; i + 1 < plans.size(); ++i) {
      auto &o = ir.ops[i];
      lanes[i] = scale(o.name);
      require(o.kind == "conv" || o.kind == "dwconv", "invalid Detect branch");
      for (int input : {o.x, o.add})
        require(input < 0 || producers[input] < 0 || producers[input] == lanes[i],
                "cross-scale Detect dependency");
      producers[o.y] = lanes[i];
    }
    check(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
    for (auto &a : aux) {
      check(cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking));
      check(cudaEventCreateWithFlags(&a.join, cudaEventDisableTiming));
      a.handle = std::make_unique<Handle>();
      dn(cudnnSetStream(a.handle->h, a.stream));
    }
  }
  arena.data.allocate(arena.layout(ir, n, parallel));
  check(cudaMemsetAsync(arena.data.ptr, 0, arena.data.size, s));
  check(cudaStreamSynchronize(s));
  size_t bytes[3]{};
  {
    Tuner tuner;
    for (size_t i = 0; i < plans.size(); i++) {
      auto &o = ir.ops[i];
      int lane = lanes[i];
      if (o.kind == "conv") {
        auto h = lane ? aux[lane - 1].handle->h : handle.h;
        plans[i] = tuner.select(h, ir, o, n, arena, weights, kernels);
        bytes[lane] = std::max(bytes[lane], plans[i].workspace);
      } else if (o.kind == "c2psa_attn" && !arena.attention.handle) {
        auto acc = env("FS_C2PSA_FP16_ACC", "0");
        require(acc == "0" || acc == "1", "invalid FS_C2PSA_FP16_ACC");
        arena.attention.fp16 = acc == "1";
        blas(cublasCreate(&arena.attention.handle));
        bytes[0] = std::max(bytes[0], Attention::scratch(n));
      }
    }
    tuner.save();
  }
  arena.workspace.allocate(bytes[0]);
  arena.attention.bind(s, arena.workspace.ptr);
  for (int i = 0; i < 2; ++i)
    aux[i].workspace.allocate(bytes[i + 1]);
  for (size_t i = 0; i < plans.size(); ++i)
    plans[i].bind(lanes[i] ? aux[lanes[i] - 1].workspace.ptr : arena.workspace.ptr);
  if (n == 1) {
    candidates.allocate(8400 * 7 * sizeof(float));
    count.allocate(sizeof(int));
    detections.allocate((1 + 8400 * 6) * sizeof(float));
    reserve_rgb(4 << 20);
    h_det_pinned.allocate(detections.size);
  }
  execute(ir, weights, kernels, s);
  check(cudaStreamSynchronize(s));
  auto capture = [&](cudaGraphExec_t &target, bool heads) {
    check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    try {
      execute(ir, weights, kernels, s, nullptr, heads);
    } catch (...) {
      cudaStreamEndCapture(s, &graph);
      throw;
    }
    check(cudaStreamEndCapture(s, &graph));
    check(cudaGraphInstantiate(&target, graph, 0));
    check(cudaGraphDestroy(graph));
    graph = nullptr;
  };
  capture(exec, false);
  if (n == 1)
    capture(exec_heads, true);
}
void Batch::replay(const IR &ir, const void *x, void *y, cudaStream_t s) {
  check(cudaStreamWaitEvent(s, finished, 0));
  if (x != arena[0])
    check(cudaMemcpyAsync(arena[0], x, ir.tensors[0].bytes(n), cudaMemcpyDeviceToDevice, s));
  check(cudaGraphLaunch(exec, s));
  if (y != arena[ir.output_tensor])
    check(cudaMemcpyAsync(y, arena[ir.output_tensor], ir.tensors[ir.output_tensor].bytes(n),
                          cudaMemcpyDeviceToDevice, s));
  check(cudaEventRecord(finished, s));
}
Letterbox::Letterbox(int h, int w) {
  require(h > 0 && w > 0 && int64_t(h) * w <= INT_MAX / 3, "invalid RGB dimensions");
  double ratio = std::min(640.0 / h, 640.0 / w);
  // Python round uses ties-to-even. Only the raster origin uses integer padding.
  width = int(std::nearbyint(w * ratio));
  height = int(std::nearbyint(h * ratio));
  require(width && height, "empty letterbox resize");
  px = (640 - width) * 0.5f;
  py = (640 - height) * 0.5f;
  left = int(std::round(px - 0.1));
  top = int(std::round(py - 0.1));
  inv_ratio = float(1.0 / ratio);
}
void Batch::reserve_rgb(size_t bytes) {
  if (bytes <= d_rgb.size)
    return;
  Buffer device;
  Pinned host;
  device.allocate(bytes);
  host.allocate(bytes);
  std::swap(device.ptr, d_rgb.ptr);
  std::swap(device.size, d_rgb.size);
  std::swap(host.ptr, h_rgb_pinned.ptr);
}
static void validate_sparse(float conf, float iou, int limit) {
  require(conf >= 0 && conf <= 1 && iou >= 0 && iou <= 1 && limit > 0 && limit <= 8400,
          "invalid sparse thresholds or max_det");
}
void Batch::rgb(const IR &ir, Kernels &kernels, const uint8_t *src, int h, int w,
                float conf, float iou, int limit, float *out, cudaStream_t s) {
  require(src && out && exec_heads, "missing RGB IO or graph");
  validate_sparse(conf, iou, limit);
  Letterbox box(h, w);
  size_t bytes = size_t(h) * w * 3;
  reserve_rgb(bytes);
  std::memcpy(h_rgb_pinned.ptr, src, bytes);
  check(cudaStreamWaitEvent(s, finished, 0));
  try {
    check(cudaMemcpyAsync(d_rgb.ptr, h_rgb_pinned.ptr, bytes, cudaMemcpyHostToDevice, s));
    auto dst = arena[0];
    int size = 640;
    void *args[] = {&d_rgb.ptr, &dst, &h, &w, &box.height, &box.width, &box.top, &box.left, &size};
    kernels.launch("letterbox_rgb_u8_to_nhwc_fp16", size * size / 256, 256, s, args);
    detect(ir, kernels, conf, iou, limit, box.inv_ratio, box.px, box.py, w, h, h_det_pinned.ptr, s);
  } catch (...) {
    cudaStreamSynchronize(s);
    throw;
  }
  check(cudaStreamSynchronize(s));
  float kept = *static_cast<float *>(h_det_pinned.ptr);
  require(kept >= 0 && kept <= limit && kept == std::floor(kept), "invalid detection count");
  std::memcpy(out, h_det_pinned.ptr, (1 + int(kept) * 6) * sizeof(float));
}
void Batch::sparse(const IR &ir, Kernels &kernels, const void *x, float conf, float iou, int limit,
                   float ratio, float px, float py, float w, float h, void *host, cudaStream_t s) {
  require(x && host && exec_heads, "missing sparse IO or graph");
  validate_sparse(conf, iou, limit);
  require(std::isfinite(px) && std::isfinite(py) && std::isfinite(ratio) && ratio > 0 &&
              std::isfinite(w) && std::isfinite(h) && w > 0 && h > 0, "invalid letterbox geometry");
  check(cudaStreamWaitEvent(s, finished, 0));
  if (x != arena[0])
    check(cudaMemcpyAsync(arena[0], x, ir.tensors[0].bytes(1), cudaMemcpyDeviceToDevice, s));
  detect(ir, kernels, conf, iou, limit, ratio, px, py, w, h, host, s);
}
void Batch::detect(const IR &ir, Kernels &kernels, float conf, float iou, int limit,
                   float ratio, float px, float py, float w, float h, void *host, cudaStream_t s) {
  float threshold = conf == 0 ? -INFINITY : conf == 1 ? INFINITY : logf(conf / (1.f - conf));
  check(cudaGraphLaunch(exec_heads, s));
  check(cudaMemsetAsync(count.ptr, 0, sizeof(int), s));
  kernels.sparse(ir.ops.back(), arena, threshold, iou, limit, ratio, px, py, w, h,
                 candidates.ptr, count.ptr, detections.ptr, s);
  check(cudaMemcpyAsync(host, detections.ptr, (1 + limit * 6) * sizeof(float),
                        cudaMemcpyDeviceToHost, s));
  check(cudaEventRecord(finished, s));
}
void Batch::profile(const IR &ir, char *weights, Kernels &kernels, cudaStream_t s,
                    const char *path) {
  require(path, "missing profile path");
  struct Events {
    std::vector<cudaEvent_t> v;
    ~Events() {
      for (auto e : v)
        if (e)
          cudaEventDestroy(e);
    }
  } events;
  auto &v = events.v;
  v.resize(plans.size() + 1);
  for (auto &e : v)
    check(cudaEventCreate(&e));
  check(cudaStreamWaitEvent(s, finished, 0));
  dn(cudnnSetStream(handle.h, s));
  arena.attention.bind(s, arena.workspace.ptr);
  for (int j = 0; j < 5; ++j)
    execute(ir, weights, kernels, s);
  // Serialize the branches for per-op attribution.
  for (auto &a : aux)
    if (a.handle)
      dn(cudnnSetStream(a.handle->h, s));
  execute(ir, weights, kernels, s, v.data());
  for (auto &a : aux)
    if (a.handle)
      dn(cudnnSetStream(a.handle->h, a.stream));
  check(cudaStreamSynchronize(s));
  std::ofstream f(path);
  f << "[\n";
  for (size_t i = 0; i < plans.size(); i++) {
    float ms;
    check(cudaEventElapsedTime(&ms, v[i], v[i + 1]));
    if (arena.skip_op[i])
      ms = 0;
    auto &o = ir.ops[i];
    if (i)
      f << ",\n";
    f << "{\"id\":" << i << ",\"name\":" << std::quoted(o.name) << ",\"op\":" << std::quoted(o.kind)
      << ",\"plan_mode\":" << (o.kind == "conv" ? plans[i].plan_mode : -1) << ",\"ms\":" << ms
      << "}";
  }
  f << "\n]\n";
  f.close();
  require(bool(f), "profile write failed");
}
Batch &Engine::get(int b) {
  auto it = batches.find(b);
  require(it != batches.end(), "call fs_prepare for this batch first");
  int current;
  check(cudaGetDevice(&current));
  require(current == device, "engine device mismatch");
  return *it->second;
}
void Engine::prepare(int b, cudaStream_t stream) {
  require(b == 1 || b == 8 || b == 16, "expected batch 1, 8 or 16");
  if (batches.contains(b)) {
    get(b);
    latest = b;
    return;
  }
  int current;
  check(cudaGetDevice(&current));
  check(cudaSetDevice(current));
  require(device < 0 || device == current, "engine device mismatch");
  device = current;
  if (!kernels)
    kernels = std::make_unique<Kernels>();
  if (!weights.ptr) {
    weights.allocate(ir.blob.size());
  }
  if (!ir.blob.empty()) {
    check(
        cudaMemcpyAsync(weights.ptr, ir.blob.data(), weights.size, cudaMemcpyHostToDevice, stream));
    check(cudaStreamSynchronize(stream));
    ir.blob.clear();
    ir.blob.shrink_to_fit();
  }
  struct PrivateStream {
    cudaStream_t s = nullptr;
    ~PrivateStream() {
      if (s)
        cudaStreamDestroy(s);
    }
  } tmp;
  check(cudaStreamCreateWithFlags(&tmp.s, cudaStreamNonBlocking));
  auto batch = std::make_unique<Batch>(b);
  batch->prepare(ir, weights.ptr, *kernels, tmp.s);
  batches.emplace(b, std::move(batch));
  latest = b;
}
} // namespace fs
