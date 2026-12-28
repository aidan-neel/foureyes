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

inline void resize(const uint8_t *rgb, int w, int h, Half *dst) {
  double scale = 640. / std::max(w, h);
  int nw = std::nearbyint(w * scale), nh = std::nearbyint(h * scale);
  fs::require(nw && nh, "empty resize");
  int left = (640 - nw) / 2, top = (640 - nh) / 2;
  Axis cols[640 * 3];
  // The scalar tail may begin between channels of the same RGB pixel.
  int vectorEnd = (3 * nw / 32) * 32;
  if (vectorEnd < 3 * nw)
    vectorEnd = std::min(vectorEnd, 3 * nw - 8);
  if (nw != w || nh != h)
    for (int i = 0; i < 3 * nw; i++)
      cols[i] = Axis(i / 3, w, nw, i < vectorEnd);
  constexpr int plane = 640 * 640;
  for (int y = 0; y < 640; y++) {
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
      for (int x = 0; x < nw; x++) {
        for (int c = 0; c < 3; c++) {
          Axis u = cols[3 * x + c];
          auto sample = [&](int r) {
            auto p = rgb + r * w * 3 + c;
            return u.mix(p[3 * u.a], p[3 * u.b]);
          };
          scratch[(left + x) * 3 + c] = v.mix(sample(v.a), sample(v.b));
        }
      }
    }
    for (int x = 0; x < 640; x += 8) {
      auto pixels = vld3_u8(src + 3 * x);
      for (int c = 0; c < 3; c++)
        vst1q_f16(dst + c * plane + y * 640 + x, normalized(pixels.val[c]));
    }
  }
}
} // namespace coreml
