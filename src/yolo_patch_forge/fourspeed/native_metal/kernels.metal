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
    float2 xy = (float2(p) + 0.5f) * float2(original) / float2(size) - 0.5f;
    int2 base = int2(floor(xy));
    int2 a = clamp(base, 0, original - 1), b = clamp(base + 1, 0, original - 1);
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
