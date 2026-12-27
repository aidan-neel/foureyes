#include "api.hpp"
#include "executor.hpp"
namespace {
using namespace fs;
thread_local std::string error;
template <class F> int guard(F fn) {
  try {
    error.clear();
    fn();
    return 0;
  } catch (const std::exception &e) {
    error = e.what();
  } catch (...) {
    error = "unknown native exception";
  }
  return -1;
}
Engine &engine(void *p) {
  require(p, "null engine");
  return *static_cast<Engine *>(p);
}
cudaStream_t stream(void *s) { return static_cast<cudaStream_t>(s); }
} // namespace
extern "C" {
int fs_create(const char *path, void **out) {
  return guard([&] {
    require(out, "null engine destination");
    *out = nullptr;
    *out = new Engine(path);
  });
}
int fs_prepare(void *p, int b, void *s) {
  return guard([&] { engine(p).prepare(b, stream(s)); });
}
int fs_run(void *p, int b, const void *x, void *y, void *s) {
  return guard([&] {
    require(x && y, "null IO");
    auto &e = engine(p);
    e.get(b).replay(e.ir, x, y, stream(s));
  });
}
int fs_get_io_ptrs(void *p, int b, void **x, void **y) {
  return guard([&] {
    require(x && y, "null IO destination");
    auto &e = engine(p);
    auto &a = e.get(b).arena;
    *x = a[0];
    *y = a[e.ir.output_tensor];
  });
}
int fs_run_static(void *p, int b, void *s) {
  return guard([&] {
    auto &e = engine(p);
    auto &batch = e.get(b);
    batch.replay(e.ir, batch.arena[0], batch.arena[e.ir.output_tensor], stream(s));
  });
}
int fs_run_e2e_sparse(void *engine_ptr, const void *d_input_nhwc_fp16, float conf_thres,
                      float iou_thres, int max_det, float inv_ratio, float pad_x, float pad_y,
                      float orig_w, float orig_h, void *h_pinned_out_f32, void *cuda_stream) {
  return guard([&] {
    auto &e = engine(engine_ptr);
    e.get(1).sparse(e.ir, *e.kernels, d_input_nhwc_fp16, conf_thres, iou_thres, max_det,
                    inv_ratio, pad_x, pad_y, orig_w, orig_h, h_pinned_out_f32, stream(cuda_stream));
  });
}
int fs_run_e2e_rgb(void *p, const uint8_t *rgb, int h, int w, float conf, float iou,
                   int limit, float *out, void *s) {
  return guard([&] {
    auto &e = engine(p);
    e.get(1).rgb(e.ir, *e.kernels, rgb, h, w, conf, iou, limit, out, stream(s));
  });
}
int fs_memory_stats(void *p, int b, uint64_t *w, uint64_t *a, uint64_t *ws) {
  return guard([&] {
    require(w && a && ws, "null stats");
    auto &e = engine(p);
    auto &batch = e.get(b);
    auto &ar = batch.arena;
    *w = e.weights.size;
    *a = ar.data.size;
    *ws = ar.workspace.size + batch.candidates.size + batch.count.size + batch.detections.size;
    *ws += batch.d_rgb.size;
    for (auto &aux : batch.aux)
      *ws += aux.workspace.size;
  });
}
int fs_fusion_stats(void *p, int *total, int *sw, int *sm, int *fall) {
  return guard([&] {
    require(total && sw && sm && fall, "null stats");
    auto &e = engine(p);
    auto &batch = e.get(e.latest);
    *total = *sw = *sm = *fall = 0;
    for (size_t i = 0; i < batch.plans.size(); i++) {
      auto &o = e.ir.ops[i];
      if (o.kind != "conv")
        continue;
      ++*total;
      int m = batch.plans[i].plan_mode;
      if (m >= 2)
        ++*fall;
      else if (m == 1)
        ++*sm;
      else if (o.silu)
        ++*sw;
    }
  });
}
int fs_profile_ops(void *p, int b, void *s, const char *path) {
  return guard([&] {
    auto &e = engine(p);
    e.get(b).profile(e.ir, e.weights.ptr, *e.kernels, stream(s), path);
  });
}
const char *fs_last_error(void *) { return error.c_str(); }
void fs_destroy(void *p) { delete static_cast<Engine *>(p); }
}
