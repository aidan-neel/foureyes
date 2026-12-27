#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
int fs_create(const char *ir_json_path, void **out_engine);
int fs_prepare(void *engine, int batch, void *cuda_stream);
int fs_run(void *engine, int batch, const void *d_input, void *d_output, void *cuda_stream);
int fs_get_io_ptrs(void *engine, int batch, void **d_input_out, void **d_output_out);
int fs_run_static(void *engine, int batch, void *cuda_stream);
// Batch 1. Synchronize the stream before reading count and up to max_det six-float rows.
int fs_run_e2e_sparse(void *engine_ptr, const void *d_input_nhwc_fp16, float conf_thres,
                      float iou_thres, int max_det, float inv_ratio, float pad_x, float pad_y,
                      float orig_w, float orig_h, void *h_pinned_out_f32, void *cuda_stream);
// Prepared batch 1. Contiguous host RGB -> count followed by up to max_det xyxy/conf/class
// rows. Supply 1 + 6 * max_det floats. Both host buffers may be pageable. Synchronous.
int fs_run_e2e_rgb(void *engine_ptr, const uint8_t *h_rgb, int orig_h, int orig_w,
                   float conf_thres, float iou_thres, int max_det, float *h_out_f32,
                   void *cuda_stream);
int fs_memory_stats(void *engine, int batch, uint64_t *weights_bytes, uint64_t *arena_bytes,
                    uint64_t *workspace_bytes);
// Most recently prepared batch. Fully fused linear convs are the remainder.
int fs_fusion_stats(void *engine, int *total_convs, int *fused_swish, int *fused_sigmul,
                    int *unfused_fallback);
int fs_profile_ops(void *engine, int batch, void *cuda_stream, const char *out_json_path);
const char *fs_last_error(void *engine);
void fs_destroy(void *engine);
#ifdef __cplusplus
}
#endif
