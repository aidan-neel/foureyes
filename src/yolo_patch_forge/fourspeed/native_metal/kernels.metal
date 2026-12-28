#include <metal_stdlib>
using namespace metal;

struct Geometry {
  int w, h, nw, nh, nhwc;
};

kernel void letterbox_rgb_u8_to_fp16(device const uchar *src [[buffer(0)]],
                                     device half *dst [[buffer(1)]],
                                     constant Geometry &g [[buffer(2)]],
                                     uint2 pos [[thread_position_in_grid]]) {
  int2 size(g.nw, g.nh), original(g.w, g.h);
  int2 p = int2(pos) - (640 - size) / 2;
  int3 rgb(114);
  if (all(p >= 0) && all(p < size)) {
    if (all(size == original)) {
      rgb = int3(*(device const packed_uchar3 *)(src + 3 * (p.y * g.w + p.x)));
    } else {
      float2 xy = (float2(p) + 0.5f) * float2(original) / float2(size) - 0.5f;
      int2 base = int2(floor(xy));
      int2 a = clamp(base, 0, original - 1),
           b = clamp(base + 1, 0, original - 1);
      int2 f = int2(rint((xy - floor(xy)) * 65536));
      // OpenCV 5 rounds each separable pass back to uint8.
      int3 tl =
          int3(*(device const packed_uchar3 *)(src + 3 * (a.y * g.w + a.x)));
      int3 tr =
          int3(*(device const packed_uchar3 *)(src + 3 * (a.y * g.w + b.x)));
      int3 bl =
          int3(*(device const packed_uchar3 *)(src + 3 * (b.y * g.w + a.x)));
      int3 br =
          int3(*(device const packed_uchar3 *)(src + 3 * (b.y * g.w + b.x)));
      int3 top = (tl * (65536 - f.x) + tr * f.x + 32768) >> 16;
      int3 bot = (bl * (65536 - f.x) + br * f.x + 32768) >> 16;
      rgb = (top * (65536 - f.y) + bot * f.y + 32768) >> 16;
    }
  }
  uint i = pos.y * 640 + pos.x;
  for (int c = 0; c < 3; c++)
    dst[g.nhwc ? 3 * i + c : i + 409600 * c] = half(float(rgb[c]) / 255.f);
}

kernel void filter_scores(device const float *raw [[buffer(0)]],
                          device float *scores [[buffer(1)]],
                          constant float &threshold [[buffer(2)]],
                          uint i [[thread_position_in_grid]]) {
  float best = threshold;
  for (int c = 4; c < 84; c++)
    best = max(best, raw[c * 8400 + i]);
  scores[i] = best > threshold ? best : 0;
}

struct Decode {
  uint grid, offset;
  float threshold, confidence, inv, padX, padY;
};
struct Candidate {
  float l, t, r, b, score;
  int cls, index;
};
struct List {
  atomic_uint count;
  Candidate items[512];
};

inline float4 corners(device const half *box, uint i, constant Decode &p) {
  uint n = p.grid * p.grid;
  float4 dist;
  for (uint side = 0; side < 4; ++side) {
    float bins[16], peak = -INFINITY;
    for (uint j = 0; j < 16; ++j) {
      bins[j] = float(box[(side * 16 + j) * n + i]);
      peak = max(peak, bins[j]);
    }
    float total = 0, weighted = 0;
    for (uint j = 0; j < 16; ++j) {
      float weight = precise::exp(bins[j] - peak);
      total += weight;
      weighted += weight * j;
    }
    dist[side] = weighted / total;
  }
  float2 center = float2(i % p.grid, i / p.grid) + .5f;
  return float4(center - dist.xy, center + dist.zw) * (640 / p.grid);
}

inline float probability(float logit) {
  return 1.f / (1.f + precise::exp(-logit));
}

kernel void detect_dfl_dense(device const half *box [[buffer(0)]],
                             device const half *cls [[buffer(1)]],
                             constant Decode &p [[buffer(2)]],
                             device float *out [[buffer(3)]],
                             uint2 pos [[thread_position_in_grid]]) {
  uint i = pos.x, n = p.grid * p.grid;
  float4 xy = corners(box + pos.y * n * 64, i, p);
  float4 rect((xy.xy + xy.zw) * .5f, xy.zw - xy.xy);
  out += pos.y * 84 * 8400 + p.offset + i;
  for (uint j = 0; j < 4; ++j)
    out[j * 8400] = rect[j];
  for (uint c = 0; c < 80; ++c)
    out[(4 + c) * 8400] = probability(cls[(pos.y * 80 + c) * n + i]);
}

kernel void detect_dfl_sparse_filter(device const half *box [[buffer(0)]],
                                     device const half4 *cls [[buffer(1)]],
                                     constant Decode &p [[buffer(2)]],
                                     device List &list [[buffer(3)]],
                                     device Candidate *spill [[buffer(4)]],
                                     uint group [[thread_position_in_grid]]) {
  // Four adjacent anchors keep reads contiguous in each NCHW class plane.
  uint n = p.grid * p.grid / 4;
  half4 peak = cls[group];
  ushort4 label(0);
  for (ushort c = 1; c < 80; ++c) {
    half4 value = cls[c * n + group];
    label = select(label, ushort4(c), value > peak);
    peak = max(peak, value);
  }
  for (uint lane = 0; lane < 4; ++lane) {
    float logit = float(peak[lane]);
    if (logit < p.threshold)
      continue;
    float score = probability(logit);
    if (!(score > p.confidence))
      continue;
    uint i = group * 4 + lane;
    float4 xy =
        (corners(box, i, p) - float4(p.padX, p.padY, p.padX, p.padY)) * p.inv;
    uint j = atomic_fetch_add_explicit(&list.count, 1u, memory_order_relaxed);
    Candidate item = {
        xy.x, xy.y, xy.z, xy.w, score, int(label[lane]), int(p.offset + i)};
    if (j < 512)
      list.items[j] = item;
    else
      spill[j - 512] = item;
  }
}
