#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// Units 0=all, 1=CPU+ANE, 2=CPU+GPU. Single caller per handle.
// Buffer 0=input, 1=decoded or 1..6=box P3-P5 then class P3-P5.
// Borrowed contiguous views expire on destroy. B1 E2E writes up to 300x6
// detections and four timings (resize, forward, decode, NMS) in milliseconds.
void *fs_coreml_create(const char *library, const char *model, int batch,
                       int raw, int units);
void fs_coreml_destroy(void *);
const char *fs_coreml_last_error(void);
void *fs_coreml_buffer(void *, int index);
int fs_coreml_run_fp16(void *, const void *);
int fs_coreml_run_static(void *);
int fs_coreml_letterbox(void *, const uint8_t *, int w, int h, int metal);
// Packed uint8 B1 input, NEON preprocessing. Set bgr=1 for OpenCV frames.
int fs_coreml_detect(void *, const uint8_t *, int w, int h, int bgr,
                     float conf, float iou, int max_det, float *dst, double *ms);
int fs_coreml_run_e2e_rgb(void *, const uint8_t *, int w, int h, int metal,
                          float conf, float iou, float *dst, double *ms);
// Metal device allocation, input and output backing sizes in bytes.
int fs_coreml_memory_stats(void *, uint64_t *);
#ifdef __cplusplus
}
#endif
