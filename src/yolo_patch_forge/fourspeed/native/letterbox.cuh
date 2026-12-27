R"CUDA(
// Exact OpenCV INTER_LINEAR uint8 resize + letterbox pad=114 + /255.0 -> FP16 NHWC [640, 640, 3]
// Matches cv2.resize(..., INTER_LINEAR) 11-bit fixed-point arithmetic (INTER_RESIZE_COEF_BITS=11).
extern "C" __global__ void letterbox_rgb_u8_to_nhwc_fp16(
    const unsigned char* __restrict__ src,
    __half* __restrict__ dst,
    int src_h, int src_w,
    int new_h, int new_w,
    int pad_top, int pad_left,
    int dst_size
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dst_size * dst_size;
    if (idx >= total) return;

    int dy = idx / dst_size;
    int dx = idx - dy * dst_size;
    int out_base = idx * 3;

    int ry = dy - pad_top;
    int rx = dx - pad_left;

    if (ry < 0 || ry >= new_h || rx < 0 || rx >= new_w) {
        const __half pad_h = __float2half(114.0f / 255.0f);
        dst[out_base + 0] = pad_h;
        dst[out_base + 1] = pad_h;
        dst[out_base + 2] = pad_h;
        return;
    }

    // OpenCV exact bilinear coordinate mapping:
    // fx = (rx + 0.5) * (src_w / new_w) - 0.5
    double scale_x = (double)src_w / (double)new_w;
    double scale_y = (double)src_h / (double)new_h;
    float fx = (float)((rx + 0.5) * scale_x - 0.5);
    float fy = (float)((ry + 0.5) * scale_y - 0.5);

    int sx0 = (int)floorf(fx);
    int sy0 = (int)floorf(fy);
    fx -= (float)sx0;
    fy -= (float)sy0;

    if (sx0 < 0) { fx = 0.0f; sx0 = 0; }
    if (sx0 >= src_w - 1) { fx = 0.0f; sx0 = src_w - 1; }
    if (sy0 < 0) { fy = 0.0f; sy0 = 0; }
    if (sy0 >= src_h - 1) { fy = 0.0f; sy0 = src_h - 1; }

    int sx1 = (sx0 + 1 < src_w) ? (sx0 + 1) : (src_w - 1);
    int sy1 = (sy0 + 1 < src_h) ? (sy0 + 1) : (src_h - 1);

    // 11-bit fixed-point weights matching OpenCV INTER_RESIZE_COEF_SCALE = 2048
    int wx1 = __float2int_rn(fx * 2048.0f);
    int wx0 = 2048 - wx1;
    int wy1 = __float2int_rn(fy * 2048.0f);
    int wy0 = 2048 - wy1;

    const unsigned char* p00 = src + (sy0 * src_w + sx0) * 3;
    const unsigned char* p01 = src + (sy0 * src_w + sx1) * 3;
    const unsigned char* p10 = src + (sy1 * src_w + sx0) * 3;
    const unsigned char* p11 = src + (sy1 * src_w + sx1) * 3;

    const float inv255 = 1.0f / 255.0f;
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        int h0 = (wx0 * (int)p00[c] + wx1 * (int)p01[c]) >> 4;
        int h1 = (wx0 * (int)p10[c] + wx1 * (int)p11[c]) >> 4;
        int v = (wy0 * h0 + wy1 * h1 + (1 << 17)) >> 18;
        if (v < 0) v = 0;
        if (v > 255) v = 255;
        dst[out_base + c] = __float2half((float)v * inv255);
    }
}
)CUDA"
