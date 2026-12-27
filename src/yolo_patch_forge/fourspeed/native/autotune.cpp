#include "autotune.hpp"
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <unistd.h>
namespace fs {
Tuner::Tuner() {
  require(precision == "0" || precision == "safe" || precision == "all" ||
              precision.starts_with("list:"), "invalid FS_FP16_ACC");
  if (!path.empty()) {
    std::ifstream file(path);
    std::string line;
    while (std::getline(file, line)) {
      std::istringstream row(line);
      int batch, xs, ys, as;
      std::string name;
      bool requested;
      Choice c;
      if (row >> batch >> std::quoted(name) >> requested >> c.plan_mode >> c.heuristic >>
          c.index >> c.half >> xs >> ys >> as && (!c.half || requested) && c.index >= 0 && c.index < 16 &&
          c.plan_mode >= 0 && c.plan_mode <= 3)
        cache[{batch, name, requested, xs, ys, as}] = c;
    }
  }
  scratch.allocate(workspace_limit);
}
void Tuner::save() {
  if (!dirty || path.empty())
    return;
  std::string tmp = path + ".XXXXXX";
  int fd = mkstemp(tmp.data());
  require(fd >= 0, "cannot create plan cache " + path);
  close(fd);
  std::ofstream file(tmp);
  for (auto &[key, c] : cache) {
    auto &[batch, name, requested, xs, ys, as] = key;
    file << batch << ' ' << std::quoted(name) << ' ' << requested << ' ' << c.plan_mode
         << ' ' << c.heuristic << ' ' << c.index << ' ' << c.half
         << ' ' << xs << ' ' << ys << ' ' << as << '\n';
  }
  file.close();
  if (!file || std::rename(tmp.c_str(), path.c_str())) {
    std::remove(tmp.c_str());
    throw std::runtime_error("cannot update plan cache " + path);
  }
}
bool Tuner::half(const std::string &name) const {
  if (precision == "safe")
    return name != "m0.conv" && !name.starts_with("m10.") && !name.starts_with("m23.");
  if (precision == "all")
    return !(name.starts_with("m23.") && name.ends_with(".2"));
  if (precision.starts_with("list:"))
    return ("," + precision.substr(5) + ",").find("," + name + ",") != std::string::npos;
  return false;
}
namespace {
struct Timer {
  cudaEvent_t start = nullptr, stop = nullptr;
  ~Timer() {
    if (start)
      cudaEventDestroy(start);
    if (stop)
      cudaEventDestroy(stop);
  }
};
// Engines can expose several different tile configurations under the same index.
bool duplicate(Plan::D cfg, std::set<std::vector<int64_t>> &seen) {
  Plan owner;
  auto engine = owner.make(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
  int64_t n = 0, id = 0;
  if (cudnnBackendGetAttribute(cfg, CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR,
                               1, &n, &engine) ||
      cudnnBackendGetAttribute(engine, CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, 1, &n, &id))
    return false;
  std::vector<int64_t> key{id};
  auto choices = CUDNN_ATTR_ENGINECFG_KNOB_CHOICES;
  auto type = CUDNN_TYPE_BACKEND_DESCRIPTOR;
  if (cudnnBackendGetAttribute(cfg, choices, type, 0, &n, nullptr))
    return false;
  std::vector<Plan::D> knobs;
  for (int i = 0; i < n; ++i)
    knobs.push_back(owner.make(CUDNN_BACKEND_KNOB_CHOICE_DESCRIPTOR));
  if (n && cudnnBackendGetAttribute(cfg, choices, type, n, &n, knobs.data()))
    return false;
  for (auto knob : knobs) {
    cudnnBackendKnobType_t k;
    int64_t value;
    if (cudnnBackendGetAttribute(knob, CUDNN_ATTR_KNOB_CHOICE_KNOB_TYPE, CUDNN_TYPE_KNOB_TYPE,
                                 1, &n, &k) ||
        cudnnBackendGetAttribute(knob, CUDNN_ATTR_KNOB_CHOICE_KNOB_VALUE, CUDNN_TYPE_INT64,
                                 1, &n, &value))
      return false;
    key.insert(key.end(), {k, value});
  }
  return !seen.insert(key).second;
}
} // namespace
Plan Tuner::select(cudnnHandle_t h, const IR &ir, const Op &op, int batch, const Arena &arena,
                   char *weights, Kernels &kernels) {
  cudaStream_t stream;
  dn(cudnnGetStream(h, &stream));
  Timer timer;
  if (tune) {
    check(cudaEventCreate(&timer.start));
    check(cudaEventCreate(&timer.stop));
  }
  auto measure = [&](Plan &p, bool timed) {
    p.bind(scratch.ptr);
    auto run = [&] {
      dn(cudnnBackendExecute(h, p.plan, p.pack));
      if (p.plan_mode >= 2)
        kernels.run(ir, op, batch, arena, weights, stream, p.plan_mode);
    };
    run();
    if (!timed) {
      check(cudaStreamSynchronize(stream));
      return 0.f;
    }
    run();
    check(cudaEventRecord(timer.start, stream));
    for (int j = 0; j < 6; ++j)
      run();
    check(cudaEventRecord(timer.stop, stream));
    check(cudaEventSynchronize(timer.stop));
    float ms;
    check(cudaEventElapsedTime(&ms, timer.start, timer.stop));
    return ms / 6;
  };
  bool requested = half(op.name);
  int xs = arena.stride(op.x), ys = arena.stride(op.y), as = arena.stride(op.add);
  Key key{batch, op.name, requested, xs, ys, as};
  auto &x = ir.tensors[op.x];
  Shape shape{batch, x.c, x.h, x.w, ir.tensors[op.y].c, op.k, op.stride, op.pad,
              op.silu, op.add >= 0, xs, ys, as, requested};
  auto hit = cache.find(key);
  auto search = [&](bool fp16, const Choice *cached) {
    Plan best;
    float fastest = std::numeric_limits<float>::infinity();
    bool timed = tune && !cached;
    bool all_modes = env("FS_TUNE_ALL_MODES", "0") == "1";
    int max_cfgs = std::max(1, std::min(16, std::stoi(env("FS_TUNE_MAX_CFGS", "12"))));
    for (int mode = 0; mode <= 3; ++mode) {
      if ((cached && mode != cached->plan_mode) ||
          (!op.silu && (mode == 1 || (mode == 2 && op.add < 0))))
        continue;
      if (!cached && best.plan && !all_modes)
        break;
      Plan base;
      base.half = fp16;
      base.plan_mode = mode;
      Plan::D graph;
      try {
        graph = base.graph(h, ir, op, batch, arena, weights);
      } catch (const std::runtime_error &) {
        continue;
      }
      bool improved = false;
      std::set<std::vector<int64_t>> seen;
      for (auto heur : {CUDNN_HEUR_MODE_A, CUDNN_HEUR_MODE_B, CUDNN_HEUR_MODE_FALLBACK}) {
        if (cached && heur != cached->heuristic)
          continue;
        if (!cached && heur == CUDNN_HEUR_MODE_FALLBACK && best.plan)
          break;
        std::vector<Plan::D> configs;
        try {
          configs = base.configs(graph, heur);
        } catch (const std::runtime_error &) {
          continue;
        }
        int limit = cached ? int(configs.size()) : std::min(int(configs.size()), max_cfgs);
        for (int i = 0; i < limit; ++i) {
          if (cached && i != cached->index)
            continue;
          try {
            if (timed && duplicate(configs[i], seen))
              continue;
            Plan p;
            static_cast<Choice &>(p) = {mode, heur, i, fp16};
            p.ids = base.ids;
            p.ptrs = base.ptrs;
            p.finalize(h, configs[i]);
            float ms = measure(p, timed);
            // The tuning pack references temporary storage. Rebind after workspace sizing.
            p.owned.pop_back();
            p.pack = nullptr;
            if (ms < fastest) {
              best = std::move(p);
              fastest = ms;
              improved = true;
            }
          } catch (const std::runtime_error &) {
            check(cudaStreamSynchronize(stream));
            continue;
          }
          if (!timed)
            break;
        }
        if (improved && !timed)
          break;
      }
      if (improved) {
        for (auto &d : base.owned)
          best.owned.push_back(std::move(d));
        if (!timed)
          break;
      }
    }
    return best;
  };
  if (hit != cache.end()) {
    auto p = search(hit->second.half, &hit->second);
    if (p.plan) {
      shapes[shape] = hit->second;
      return p;
    }
  } else if (auto it = shapes.find(shape); tune && it != shapes.end()) {
    auto p = search(it->second.half, &it->second);
    if (p.plan) {
      cache[key] = it->second;
      dirty = true;
      return p;
    }
  }
  Plan best;
  if (requested)
    best = search(true, nullptr);
  if (!best.plan)
    best = search(false, nullptr);
  if (best.plan) {
    if (tune) {
      cache[key] = shapes[shape] = best;
      dirty = true;
    }
    return best;
  }
  require(op.x == 0 && op.k == 3 && op.stride == 2 && ir.tensors[op.y].c == 32 &&
              op.silu && op.add < 0, op.name + ": no supported cuDNN plan");
  best.plan_mode = 4;
  return best;
}
} // namespace fs
