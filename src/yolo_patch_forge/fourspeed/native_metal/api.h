#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// One caller per context. Returned buffer views expire on prepare or destroy.
void *fs_metal_create(const char *library);
void fs_metal_destroy(void *);
const char *fs_metal_last_error(void);
// Null manifest prepares pre/post only. Optimization -1 uses the SDK default,
// 0/1 select a level.
int fs_metal_prepare(void *, const char *manifest, int batch, int nhwc,
                     int optimization);
// Optional 121-byte mask indexed by IR output ID promotes convolution and bias.
// tap > 0 compiles a diagnostic prefix only. Buffer 2 holds its FP16 NCHW
// result. raw_heads=1 uses Metal decode. Mode 2 uses NCHW NEON E2E,
// with six borrowed FP16 heads at buffers 3..8 for all forward calls.
int fs_metal_prepare_ex(void *, const char *, int batch, int nhwc,
                        int optimization, int raw_heads, const uint8_t *promote,
                        int tap);
// Isolated raw-head or sparse dispatch for profiling. Run raw heads first.
int fs_metal_stage(void *, int sparse, int w, int h);
// Last submission GPU interval and whether MPSGraph changed the Metal buffer.
// Direct queue execution has no command-buffer profile. Use stage for timing.
int fs_metal_profile(void *, double *ms, int *split);
void *fs_metal_buffer(void *, int output);
int fs_metal_run_fp16(void *, const void *input);
int fs_metal_run_static(void *);
int fs_metal_letterbox(void *, const uint8_t *rgb, int w, int h);
// Post and E2E return count or -1. Supply max_det x 6 floats, and three doubles
// for CPU input copy/encode, graph + GPU wait, and CPU post in ms.
// In raw-head mode E2E leaves dense output undefined. Replay in mode 1 to refresh it.
int fs_metal_post(void *, const float *raw, int w, int h, float conf, float iou,
                  int max_det, int gpu, float *detections);
// Packed uint8 B1 input, NEON preprocessing. Set bgr=1 for OpenCV frames.
int fs_metal_detect(void *, const uint8_t *, int w, int h, int bgr,
                     float conf, float iou, int max_det, float *dst, double *ms);
int fs_metal_run_e2e_rgb(void *, const uint8_t *rgb, int w, int h, float conf,
                         float iou, int max_det, int gpu, float *detections,
                         double *ms);
// Current Metal allocation, source weights, input, output, scratch (bytes).
int fs_metal_memory_stats(void *, uint64_t *bytes);
#ifdef __cplusplus
}
#endif
