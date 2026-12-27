"""Round 3: Bare-metal NVRTC SM 8.6 CUDA E2E Preprocessing + Sparse Decode & GPU NMS."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import torch

_NVIDIA_ROOT = Path(__file__).resolve().parents[3] / ".venv/lib/python3.12/site-packages/nvidia"
_CUDA_INC = _NVIDIA_ROOT / "cu13/include"
_NVRTC_SO = _NVIDIA_ROOT / "cu13/lib/libnvrtc.so.13"

# Bare-metal CUDA C++ kernels compiled via libnvrtc.so.13 for SM 8.6 (Ampere)
_E2E_CUDA_SRC = r"""
#include <cuda_fp16.h>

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

// Stage 1: Filter [84, 8400] FP32 predictions on GPU by conf_thres, convert xywh->xyxy,
// rescale to original (orig_h, orig_w), and compact candidates into cand_buf [MAX_CAND, 6].
extern "C" __global__ void filter_compact_preds_f32(
    const float* __restrict__ pred,  // [84, 8400] contiguous
    float* __restrict__ cand_buf,    // [max_cand, 6]: x1, y1, x2, y2, score, cls
    int* __restrict__ cand_count,
    int num_anchors,
    int num_classes,
    float conf_thres,
    int max_cand,
    float inv_ratio,
    float pad_x,
    float pad_y,
    float orig_w,
    float orig_h
) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= num_anchors) return;

    float best_score = conf_thres;
    int best_cls = -1;
    // Scan 80 classes with strided read (coalesced across adjacent anchors!)
    for (int c = 0; c < num_classes; ++c) {
        float s = pred[(4 + c) * num_anchors + a];
        if (s > best_score) {
            best_score = s;
            best_cls = c;
        }
    }
    if (best_cls < 0) return;

    int slot = atomicAdd(cand_count, 1);
    if (slot >= max_cand) return;

    float cx = pred[0 * num_anchors + a], cy = pred[1 * num_anchors + a];
    float hw = pred[2 * num_anchors + a] * 0.5f, hh = pred[3 * num_anchors + a] * 0.5f;
    float* out = cand_buf + slot * 6;
    out[0] = fminf(fmaxf((cx - hw - pad_x) * inv_ratio, 0.0f), orig_w);
    out[1] = fminf(fmaxf((cy - hh - pad_y) * inv_ratio, 0.0f), orig_h);
    out[2] = fminf(fmaxf((cx + hw - pad_x) * inv_ratio, 0.0f), orig_w);
    out[3] = fminf(fmaxf((cy + hh - pad_y) * inv_ratio, 0.0f), orig_h);
    out[4] = best_score;
    out[5] = (float)best_cls;
}

extern "C" __global__ void single_block_nms_f32(
    const float* __restrict__ cand_buf, const int* __restrict__ cand_count_ptr,
    float* __restrict__ out_buf, float iou_thres, int max_cand, int max_det
) {
    __shared__ float s_x1[1024], s_y1[1024], s_x2[1024], s_y2[1024], s_sc[1024];
    __shared__ int s_cl[1024], s_ord[1024], s_n, s_kept;
    __shared__ unsigned char s_sup[1024];

    int tid = threadIdx.x;
    if (tid == 0) {
        int raw_n = *cand_count_ptr;
        s_n = (raw_n > max_cand) ? max_cand : raw_n;
        if (s_n > 1024) s_n = 1024;
    }
    __syncthreads();
    int n = s_n;
    if (n <= 0) { if (tid == 0) out_buf[0] = 0.0f; return; }

    int np2 = 1;
    while (np2 < n) np2 <<= 1;
    for (int i = tid; i < np2; i += blockDim.x) {
        s_ord[i] = i;
        if (i < n) {
            const float* c = cand_buf + i * 6;
            s_x1[i] = c[0]; s_y1[i] = c[1]; s_x2[i] = c[2]; s_y2[i] = c[3];
            s_sc[i] = c[4]; s_cl[i] = (int)c[5]; s_sup[i] = 0;
        } else {
            s_sc[i] = -1.0f; s_sup[i] = 1;
        }
    }
    __syncthreads();

    for (int k = 2; k <= np2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < np2; i += blockDim.x) {
                int ixj = i ^ j;
                if (ixj > i) {
                    int a = s_ord[i], b = s_ord[ixj];
                    float sa = s_sc[a], sb = s_sc[b];
                    bool a_before_b = (sa > sb) || (sa == sb && a < b);
                    if (((i & k) == 0) ? (!a_before_b) : a_before_b) {
                        s_ord[i] = b; s_ord[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) s_kept = 0;
    __syncthreads();
    for (int pos = 0; pos < n && s_kept < max_det; ++pos) {
        int idx_i = s_ord[pos];
        if (s_sup[idx_i]) continue;
        float ax1 = s_x1[idx_i], ay1 = s_y1[idx_i], ax2 = s_x2[idx_i], ay2 = s_y2[idx_i];
        float area_a = fmaxf(0.0f, ax2 - ax1) * fmaxf(0.0f, ay2 - ay1);
        int cls_a = s_cl[idx_i];
        if (tid == 0) {
            float* dst = out_buf + 1 + s_kept * 6;
            dst[0] = ax1; dst[1] = ay1; dst[2] = ax2; dst[3] = ay2;
            dst[4] = s_sc[idx_i]; dst[5] = (float)cls_a;
            s_kept += 1;
        }
        for (int p2 = pos + 1 + tid; p2 < n; p2 += blockDim.x) {
            int idx_j = s_ord[p2];
            if (s_sup[idx_j] || s_cl[idx_j] != cls_a) continue;
            float bx1 = s_x1[idx_j], by1 = s_y1[idx_j], bx2 = s_x2[idx_j], by2 = s_y2[idx_j];
            float inter = fmaxf(0.0f, fminf(ax2, bx2) - fmaxf(ax1, bx1)) *
                          fmaxf(0.0f, fminf(ay2, by2) - fmaxf(ay1, by1));
            if (inter > 0.0f) {
                float area_b = fmaxf(0.0f, bx2 - bx1) * fmaxf(0.0f, by2 - by1);
                if (inter / (area_a + area_b - inter + 1e-7f) > iou_thres) s_sup[idx_j] = 1;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_buf[0] = (float)s_kept;
}
"""


class NvrtcModule:
    """Minimal zero-dependency NVRTC -> CUBIN -> CUDA Driver API kernel loader."""

    def __init__(self, source: str, arch: str = "sm_86") -> None:
        self._nvrtc = ctypes.CDLL(str(_NVRTC_SO))
        self._cuda = ctypes.CDLL("libcuda.so.1")

        # Compile source -> CUBIN via NVRTC
        prog = ctypes.c_void_p()
        rc = self._nvrtc.nvrtcCreateProgram(
            ctypes.byref(prog),
            source.encode("utf-8"),
            b"e2e_kernels.cu",
            0,
            None,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")

        opts = [
            f"--gpu-architecture={arch}".encode(),
            f"-I{_CUDA_INC}".encode(),
            b"--std=c++17",
        ]
        c_opts = (ctypes.c_char_p * len(opts))(*opts)
        rc = self._nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
        if rc != 0:
            log_size = ctypes.c_size_t()
            self._nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
            buf = ctypes.create_string_buffer(log_size.value)
            self._nvrtc.nvrtcGetProgramLog(prog, buf)
            self._nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            msg = buf.value.decode("utf-8", "replace")
            raise RuntimeError(f"NVRTC compile failed ({rc}):\n{msg}")

        cubin_size = ctypes.c_size_t()
        rc = self._nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(cubin_size))
        if rc != 0:
            raise RuntimeError(f"nvrtcGetCUBINSize failed: {rc}")
        cubin = ctypes.create_string_buffer(cubin_size.value)
        rc = self._nvrtc.nvrtcGetCUBIN(prog, cubin)
        self._nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        if rc != 0:
            raise RuntimeError(f"nvrtcGetCUBIN failed: {rc}")

        # Ensure PyTorch has initialized the primary CUDA context
        torch.cuda.init()
        _ = torch.empty(1, device="cuda:0")

        self._mod = ctypes.c_void_p()
        rc = self._cuda.cuModuleLoadData(ctypes.byref(self._mod), cubin)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadData failed: {rc}")
        self._funcs: dict[str, ctypes.c_void_p] = {}

    def get_func(self, name: str) -> ctypes.c_void_p:
        if name not in self._funcs:
            fn = ctypes.c_void_p()
            rc = self._cuda.cuModuleGetFunction(ctypes.byref(fn), self._mod, name.encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({name}) failed: {rc}")
            self._funcs[name] = fn
        return self._funcs[name]

    def launch(
        self,
        name: str,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        stream_ptr: int = 0,
        shared_mem: int = 0,
    ) -> None:
        fn = self.get_func(name)
        arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
        rc = self._cuda.cuLaunchKernel(
            fn,
            ctypes.c_uint(grid[0]),
            ctypes.c_uint(grid[1]),
            ctypes.c_uint(grid[2]),
            ctypes.c_uint(block[0]),
            ctypes.c_uint(block[1]),
            ctypes.c_uint(block[2]),
            ctypes.c_uint(shared_mem),
            ctypes.c_void_p(stream_ptr),
            arg_ptrs,
            None,
        )
        if rc != 0:
            raise RuntimeError(f"cuLaunchKernel({name}) failed: {rc}")


class BareMetalE2EPipeline:
    """Zero-allocation pinned H2D + NVRTC letterbox + model + NVRTC GPU NMS + pinned D2H."""

    def __init__(
        self,
        max_h: int = 2160,
        max_w: int = 3840,
        img_size: int = 640,
        max_cand: int = 1024,
        max_det: int = 300,
        device: torch.device | None = None,
    ) -> None:
        self.img_size = img_size
        self.max_cand = max_cand
        self.max_det = max_det
        self.device = torch.device("cuda:0") if device is None else device
        self.nvrtc = NvrtcModule(_E2E_CUDA_SRC, arch="sm_86")

        # Reusable pinned host staging + GPU input buffer
        max_bytes = max_h * max_w * 3
        self.h_rgb_pinned = torch.empty(max_bytes, dtype=torch.uint8, pin_memory=True)
        self.h_rgb_np = self.h_rgb_pinned.numpy()
        self.d_rgb_u8 = torch.empty(max_bytes, dtype=torch.uint8, device=device)

        # Static NHWC FP16 tensor [1, 3, 640, 640] channels_last (contiguous [640, 640, 3])
        self.d_model_in = torch.empty(
            (1, 3, img_size, img_size), dtype=torch.float16, device=device
        ).to(memory_format=torch.channels_last)

        # Reusable GPU NMS scratch + pinned D2H result [1 + max_det * 6]
        self.d_cand_buf = torch.empty((max_cand, 6), dtype=torch.float32, device=device)
        self.d_cand_count = torch.zeros((1,), dtype=torch.int32, device=device)
        self.d_out_buf = torch.empty((1 + max_det * 6,), dtype=torch.float32, device=device)
        self.h_out_pinned = torch.empty((1 + max_det * 6,), dtype=torch.float32, pin_memory=True)
        self.h_out_np = self.h_out_pinned.numpy()

    def preprocess_into(
        self,
        img_rgb: np.ndarray,
        dst_nhwc_fp16: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float, tuple[float, float]]:
        """Copy uint8 RGB -> pinned -> async H2D -> NVRTC exact OpenCV letterbox FP16 NHWC."""
        h, w = img_rgb.shape[:2]
        nbytes = h * w * 3
        flat = np.ascontiguousarray(img_rgb).reshape(-1)
        self.h_rgb_np[:nbytes] = flat

        stream = torch.cuda.current_stream(self.device)
        self.d_rgb_u8[:nbytes].copy_(self.h_rgb_pinned[:nbytes], non_blocking=True)

        r = min(self.img_size / h, self.img_size / w)
        new_w = int(round(w * r))
        new_h = int(round(h * r))
        dw = (self.img_size - new_w) / 2.0
        dh = (self.img_size - new_h) / 2.0
        pad_top = int(round(dh - 0.1))
        pad_left = int(round(dw - 0.1))

        dst = self.d_model_in if dst_nhwc_fp16 is None else dst_nhwc_fp16
        threads = 256
        blocks = (self.img_size * self.img_size + threads - 1) // threads
        self.nvrtc.launch(
            "letterbox_rgb_u8_to_nhwc_fp16",
            grid=(blocks, 1, 1),
            block=(threads, 1, 1),
            args=[
                ctypes.c_uint64(self.d_rgb_u8.data_ptr()),
                ctypes.c_uint64(dst.data_ptr()),
                ctypes.c_int32(h),
                ctypes.c_int32(w),
                ctypes.c_int32(new_h),
                ctypes.c_int32(new_w),
                ctypes.c_int32(pad_top),
                ctypes.c_int32(pad_left),
                ctypes.c_int32(self.img_size),
            ],
            stream_ptr=stream.cuda_stream,
        )
        return dst, r, (dw, dh)

    def postprocess_gpu_nms(
        self,
        pred_f32: torch.Tensor,
        orig_hw: tuple[int, int],
        ratio: float,
        pad: tuple[float, float],
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
    ) -> np.ndarray:
        """GPU conf filter + xyxy rescale + single-block exact class-aware NMS + 1 pinned D2H."""
        stream = torch.cuda.current_stream(self.device)
        self.d_cand_count.zero_()

        num_anchors = int(pred_f32.shape[2])
        num_classes = int(pred_f32.shape[1]) - 4
        threads = 256
        blocks = (num_anchors + threads - 1) // threads

        self.nvrtc.launch(
            "filter_compact_preds_f32",
            grid=(blocks, 1, 1),
            block=(threads, 1, 1),
            args=[
                ctypes.c_uint64(pred_f32.data_ptr()),
                ctypes.c_uint64(self.d_cand_buf.data_ptr()),
                ctypes.c_uint64(self.d_cand_count.data_ptr()),
                ctypes.c_int32(num_anchors),
                ctypes.c_int32(num_classes),
                ctypes.c_float(conf_thres),
                ctypes.c_int32(self.max_cand),
                ctypes.c_float(1.0 / ratio),
                ctypes.c_float(pad[0]),
                ctypes.c_float(pad[1]),
                ctypes.c_float(orig_hw[1]),
                ctypes.c_float(orig_hw[0]),
            ],
            stream_ptr=stream.cuda_stream,
        )

        self.nvrtc.launch(
            "single_block_nms_f32",
            grid=(1, 1, 1),
            block=(256, 1, 1),
            args=[
                ctypes.c_uint64(self.d_cand_buf.data_ptr()),
                ctypes.c_uint64(self.d_cand_count.data_ptr()),
                ctypes.c_uint64(self.d_out_buf.data_ptr()),
                ctypes.c_float(iou_thres),
                ctypes.c_int32(self.max_cand),
                ctypes.c_int32(min(max_det, self.max_det)),
            ],
            stream_ptr=stream.cuda_stream,
        )

        # Single fixed-size 7.2 KB pinned D2H copy (avoids extra count sync!)
        self.h_out_pinned.copy_(self.d_out_buf, non_blocking=True)
        stream.synchronize()
        kept = int(self.h_out_np[0])
        if kept <= 0:
            return np.empty((0, 6), dtype=np.float32)
        return self.h_out_np[1 : 1 + kept * 6].reshape(kept, 6).copy()
