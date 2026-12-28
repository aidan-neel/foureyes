#pragma once
#include "engine.hpp"
#include <algorithm>
#include <arm_neon.h>
#include <cmath>

namespace coreml {
using Half = float16_t;

inline float distance(const Half *src, int n) {
  float peak = -INFINITY;
  for (int j = 0; j < 16; j++)
    peak = std::max(peak, float(src[j * n]));
  float sum = 0, weighted = 0;
  for (int j = 0; j < 16; j++) {
    float p = std::exp(float(src[j * n]) - peak);
    sum += p;
    weighted += j * p;
  }
  return weighted / sum;
}

inline int sparse(const Half *const *heads, float conf, Box *boxes) {
  float gate = std::log(conf / (1 - conf));
  int count = 0, offset = 0;
  alignas(64) Half best[6400];
  for (int level = 0; level < 3; level++) {
    int side = 80 >> level, n = side * side, stride = 8 << level;
    auto cls = heads[level + 3];
    std::copy_n(cls, n, best);
    for (int c = 1; c < 80; c++)
      for (int i = 0; i < n; i += 8)
        vst1q_f16(best + i,
                  vmaxq_f16(vld1q_f16(best + i), vld1q_f16(cls + c * n + i)));
    for (int i = 0; i < n; i++) {
      if (!(float(best[i]) > gate))
        continue;
      int label = 0;
      while (label < 80 && cls[label * n + i] != best[i])
        label++;
      float score = 1.f / (1.f + std::exp(-float(best[i])));
      if (score <= conf)
        continue;
      float x = i % side + .5f, y = i / side + .5f;
      auto d = [&](int k) {
        return distance(heads[level] + i + 16 * k * n, n);
      };
      boxes[count++] = {(x - d(0)) * stride,
                        (y - d(1)) * stride,
                        (x + d(2)) * stride,
                        (y + d(3)) * stride,
                        score,
                        label,
                        offset + i};
    }
    offset += n;
  }
  return count;
}

inline float16x8_t normalized(uint8x8_t u) {
  auto h = vmovl_u8(u);
  auto cv = [](uint16x4_t a) {
    return vcvt_f16_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(a)), 1.f / 255));
  };
  return vcombine_f16(cv(vget_low_u16(h)), cv(vget_high_u16(h)));
}

struct Axis {
  int a, b, f;
  Axis() = default;
  Axis(int i, int src, int dst, bool vectorLane = false) {
    // OpenCV 5.1 KleidiCV rounds Q16 coordinates to Q15. Horizontal
    // vectors round their origin and lane offset independently.
    int lane = vectorLane ? i % 16 : 0;
    auto fixed = [&](int twice) {
      return (int64_t(twice) * 32768 * src + dst / 2) / dst;
    };
    int q = fixed(2 * (i - lane) + 1) + fixed(2 * lane) - 32768 + 1;
    int j = q >> 16;
    a = std::clamp(j, 0, src - 1);
    b = std::clamp(j + 1, 0, src - 1);
    f = q & 65534;
  }
  int mix(int x, int y) const {
    return (x * (65536 - f) + y * f + 32768) >> 16;
  }
};

// Gather 16 packed channels from a bounded 64-byte window in each source row.
// Q15 rounded multiply-high preserves OpenCV's rounding after each axis.
struct Span {
  int offset;
  uint8x16_t a, b;
  int16x8_t lo, hi;

  static uint8x16_t mix(uint8x16_t x, uint8x16_t y, int16x8_t l, int16x8_t h) {
    auto blend = [](uint8x8_t p, uint8x8_t q, int16x8_t f) {
      auto delta = vreinterpretq_s16_u16(vsubl_u8(q, p));
      auto step = vqrdmulhq_s16(delta, f);
      return vadd_u8(p, vreinterpret_u8_s8(vmovn_s16(step)));
    };
    return vcombine_u8(blend(vget_low_u8(x), vget_low_u8(y), l),
                       blend(vget_high_u8(x), vget_high_u8(y), h));
  }

  uint8x16_t sample(const uint8_t *row) const {
    auto data = vld1q_u8_x4(row + offset);
    return mix(vqtbl4q_u8(data, a), vqtbl4q_u8(data, b), lo, hi);
  }
};

inline void resize(const uint8_t *rgb, int w, int h, Half *dst, bool bgr = false) {
  double scale = 640. / std::max(w, h);
  int nw = std::nearbyint(w * scale), nh = std::nearbyint(h * scale);
  fs::require(nw && nh, "empty resize");
  int left = (640 - nw) / 2, top = (640 - nh) / 2;
  Axis cols[640 * 3];
  // The scalar tail may begin between channels of the same RGB pixel.
  int vectorEnd = (3 * nw / 32) * 32;
  if (vectorEnd < 3 * nw)
    vectorEnd = std::min(vectorEnd, 3 * nw - 8);
  Span spans[640 * 3 / 16];
  int packed = 0;
  if (nw != w || nh != h) {
    for (int i = 0; i < 3 * nw; i++) {
      int channel = bgr ? 2 - i % 3 : i % 3;
      Axis u(i / 3, w, nw, i < vectorEnd);
      u.a = 3 * u.a + channel;
      u.b = 3 * u.b + channel;
      cols[i] = u;
    }
    for (; w * 3 >= 64 && packed + 16 <= 3 * nw; packed += 16) {
      auto &span = spans[packed / 16];
      span.offset = std::min(cols[packed].a / 3 * 3, w * 3 - 64);
      uint8_t a[16], b[16];
      int16_t f[16];
      int i = 0;
      for (; i < 16; i++) {
        auto u = cols[packed + i];
        if (u.a < span.offset || u.b >= span.offset + 64)
          break;
        a[i] = u.a - span.offset;
        b[i] = u.b - span.offset;
        f[i] = u.f >> 1;
      }
      if (i != 16)
        break;
      span.a = vld1q_u8(a);
      span.b = vld1q_u8(b);
      span.lo = vld1q_s16(f);
      span.hi = vld1q_s16(f + 8);
    }
  }
  constexpr int plane = 640 * 640;
  bool swap = bgr && nw == w && nh == h;
  auto rows = [&](int first, int last) {
    for (int y = first; y < last; y++) {
      int row = y - top;
      uint8_t scratch[640 * 3];
      const uint8_t *src = scratch;
      if (row < 0 || row >= nh)
        memset(scratch, 114, sizeof scratch);
      else if (nw == w && nh == h) {
        if (w == 640)
          src = rgb + row * w * 3;
        else {
          memset(scratch, 114, sizeof scratch);
          memcpy(scratch + 3 * left, rgb + row * w * 3, 3 * w);
        }
      } else {
        memset(scratch, 114, sizeof scratch);
        Axis v(row, h, nh);
        auto a = rgb + v.a * w * 3, b = rgb + v.b * w * 3;
        auto out = scratch + 3 * left;
        for (int i = 0; i < packed; i += 16) {
          const auto &span = spans[i / 16];
          auto f = vdupq_n_s16(v.f >> 1);
          vst1q_u8(out + i, Span::mix(span.sample(a), span.sample(b), f, f));
        }
        for (int i = packed; i < 3 * nw; i++) {
          auto u = cols[i];
          out[i] = v.mix(u.mix(a[u.a], a[u.b]), u.mix(b[u.a], b[u.b]));
        }
      }
      for (int x = 0; x < 640; x += 8) {
        auto pixels = vld3_u8(src + 3 * x);
        for (int c = 0; c < 3; c++)
          vst1q_f16(dst + (swap ? 2 - c : c) * plane + y * 640 + x, normalized(pixels.val[c]));
      }
    }
  };
  if (nw == w && nh == h) {
    rows(0, 640);
    return;
  }
  // Synchronous stripes share the coordinate table and write disjoint rows.
  dispatch_apply(16, DISPATCH_APPLY_AUTO, ^(size_t i) {
    rows(i * 40, (i + 1) * 40);
  });
}
} // namespace coreml
