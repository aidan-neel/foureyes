#include "arena.hpp"
#include <algorithm>
#include <cstdlib>
#include <numeric>
namespace fs {
size_t Arena::layout(const IR &ir, int batch, bool parallel) {
  struct Block {
    size_t start, end;
    int last;
  };
  std::vector<Block> live;
  const char *setting = std::getenv("FS_ZERO_COPY");
  std::string mode = setting ? setting : "all";
  require(mode == "0" || mode == "slice" || mode == "all", "invalid FS_ZERO_COPY");
  int count = ir.tensors.size();
  offsets.assign(count, 0);
  strides.resize(count);
  skip_op.assign(ir.ops.size(), false);
  std::vector<int> root(count), producer(count, -1), last(count);
  std::iota(root.begin(), root.end(), 0);
  std::vector<std::vector<int>> uses(count);
  for (int i = 0; i < int(ir.ops.size()); ++i) {
    auto &o = ir.ops[i];
    producer[o.y] = i;
    if (o.other >= 0)
      producer[o.other] = i;
    for (int id : {o.x, o.add})
      if (id >= 0)
        uses[id].push_back(i);
    for (int id : o.ins)
      uses[id].push_back(i);
  }
  for (int i = 0; mode != "0" && i < int(ir.ops.size()); ++i) {
    auto &o = ir.ops[i];
    if (o.kind == "slice_hi" && o.c0 % 8 == 0 && ir.tensors[o.y].c % 8 == 0 &&
        ir.tensors[o.x].c % 8 == 0 && std::ranges::all_of(uses[o.y], [&](int j) {
          return ir.ops[j].kind == "conv";
        }))
      skip_op[i] = true;
  }
  for (int i = 0; mode == "all" && i < int(ir.ops.size()); ++i) {
    auto &o = ir.ops[i];
    if (o.kind != "concat" || o.ins.size() != 2 || o.ins[0] == o.ins[1])
      continue;
    auto eligible = [&](int id) {
      if (producer[id] < 0 || ir.tensors[id].c % 8)
        return false;
      auto &p = ir.ops[producer[id]];
      if (p.kind != "conv" && p.kind != "split2" && p.kind != "up2x_add_silu")
        return false;
      return std::ranges::all_of(uses[id], [&](int j) {
        return j == i || (ir.ops[j].kind == "slice_hi" && skip_op[j]);
      });
    };
    if (eligible(o.ins[0]) && eligible(o.ins[1])) {
      root[o.ins[0]] = root[o.ins[1]] = o.y;
      offsets[o.ins[1]] = 2 * ir.tensors[o.ins[0]].c;
      skip_op[i] = true;
    }
  }
  // Resolve slices after concat destinations so nested views inherit the physical pitch.
  for (size_t i = 0; i < ir.ops.size(); ++i) {
    auto &o = ir.ops[i];
    if (skip_op[i] && o.kind == "slice_hi") {
      root[o.y] = root[o.x];
      offsets[o.y] = offsets[o.x] + 2 * o.c0;
    }
  }
  for (int id = 0; id < count; ++id) {
    strides[id] = ir.tensors[root[id]].c;
    last[root[id]] = std::max(last[root[id]], ir.tensors[id].last);
  }
  std::vector<bool> placed(count);
  int fork = int(ir.ops.size());
  if (parallel)
    for (int i = 0; i < fork; ++i)
      if (ir.ops[i].name.starts_with("m23."))
        fork = i;
  size_t peak = 0;
  auto place = [&](int tid) {
    int id = root[tid];
    if (placed[id])
      return;
    placed[id] = true;
    auto t = ir.tensors.at(id);
    size_t size = (t.bytes(batch) + 255) & ~size_t(255);
    size_t start = 0;
    auto it = live.begin();
    for (; it != live.end() && start + size > it->start; ++it)
      start = it->end;
    // Input & output must survive replay when callers reuse the static pointer.
    int keep_until = (id == 0 || id == ir.output_tensor) ? int(ir.ops.size()) : last[id];
    // Protect both neck inputs and branch temporaries until all streams join.
    if (fork < int(ir.ops.size()) && (last[id] >= fork || id >= ir.ops.at(fork).y))
      keep_until = int(ir.ops.size());
    live.insert(it, {start, start + size, keep_until});
    offsets[id] = start;
    peak = std::max(peak, start + size);
  };
  place(0);
  for (int i = 0; i < int(ir.ops.size()); i++) {
    std::erase_if(live, [i](Block b) { return b.last < i; });
    auto &o = ir.ops[i];
    place(o.y);
    if (o.other >= 0)
      place(o.other);
  }
  for (int id = 0; id < count; ++id)
    if (root[id] != id)
      offsets[id] += offsets[root[id]];
  return peak;
}
} // namespace fs
