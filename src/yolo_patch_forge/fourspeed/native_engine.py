"""Python ctypes wrapper for the bare-metal C++ / cuDNN 9.19 / NVRTC FourSpeed engine."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

import numpy as np
import torch

_DEFAULT_SO = Path(__file__).resolve().parent / "native" / "fourspeed_engine.so"


class NativeFourSpeedEngine:
    """Thin zero-overhead ctypes handle around `fourspeed_engine.so`."""

    def __init__(
        self,
        ir_json_path: Path | str = Path("runs/fourspeed/yolo11s_ir.json"),
        so_path: Path | str = _DEFAULT_SO,
        device: torch.device | None = None,
    ) -> None:
        self.device = torch.device("cuda:0") if device is None else device
        # Ensure PyTorch primary CUDA context is active BEFORE loading native engine
        torch.cuda.init()
        _ = torch.empty(1, device=device)

        self.so_path = Path(so_path)
        if not self.so_path.exists():
            raise FileNotFoundError(f"Native engine not built: {self.so_path}")
        self._lib = ctypes.CDLL(str(self.so_path))
        self._bind_signatures()

        self._handle = ctypes.c_void_p()
        rc = self._lib.fs_create(str(ir_json_path).encode("utf-8"), ctypes.byref(self._handle))
        if rc != 0:
            err = self.last_error()
            raise RuntimeError(f"fs_create failed ({rc}): {err}")
        self._prepared_batches: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._pinned_sparse = torch.empty(1 + 300 * 6, dtype=torch.float32, pin_memory=True)
        self._rgb_out_buf = np.empty(1 + 300 * 6, dtype=np.float32)

    def _bind_signatures(self) -> None:
        L = self._lib
        L.fs_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        L.fs_create.restype = ctypes.c_int

        L.fs_prepare.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        L.fs_prepare.restype = ctypes.c_int

        L.fs_run.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        L.fs_run.restype = ctypes.c_int

        L.fs_get_io_ptrs.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        L.fs_get_io_ptrs.restype = ctypes.c_int

        L.fs_run_static.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        L.fs_run_static.restype = ctypes.c_int

        L.fs_run_e2e_sparse.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        L.fs_run_e2e_sparse.restype = ctypes.c_int

        L.fs_run_e2e_rgb.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
        ]
        L.fs_run_e2e_rgb.restype = ctypes.c_int

        L.fs_memory_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        L.fs_memory_stats.restype = ctypes.c_int

        L.fs_fusion_stats.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        L.fs_fusion_stats.restype = ctypes.c_int

        L.fs_profile_ops.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        L.fs_profile_ops.restype = ctypes.c_int

        L.fs_last_error.argtypes = [ctypes.c_void_p]
        L.fs_last_error.restype = ctypes.c_char_p

        L.fs_destroy.argtypes = [ctypes.c_void_p]
        L.fs_destroy.restype = None

    def last_error(self) -> str:
        if not self._handle:
            return "(no engine handle)"
        raw = self._lib.fs_last_error(self._handle)
        return raw.decode("utf-8", "replace") if raw else ""

    def prepare(self, batch: int) -> None:
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = self._lib.fs_prepare(self._handle, batch, ctypes.c_void_p(stream))
        if rc != 0:
            raise RuntimeError(f"fs_prepare(batch={batch}) failed ({rc}): {self.last_error()}")
        out_buf = torch.empty((batch, 84, 8400), device=self.device, dtype=torch.float32)
        in_buf = torch.empty((batch, 3, 640, 640), device=self.device, dtype=torch.float16).to(
            memory_format=torch.channels_last
        )
        self._prepared_batches[batch] = (in_buf, out_buf)

    def get_static_io_ptrs(self, batch: int) -> tuple[int, int]:
        d_in = ctypes.c_void_p()
        d_out = ctypes.c_void_p()
        rc = self._lib.fs_get_io_ptrs(self._handle, batch, ctypes.byref(d_in), ctypes.byref(d_out))
        if rc != 0:
            raise RuntimeError(f"fs_get_io_ptrs failed ({rc}): {self.last_error()}")
        return int(d_in.value or 0), int(d_out.value or 0)

    def run(self, x_nhwc_fp16: torch.Tensor, out_f32: torch.Tensor | None = None) -> torch.Tensor:
        batch = int(x_nhwc_fp16.shape[0])
        if batch not in self._prepared_batches:
            self.prepare(batch)
        if not x_nhwc_fp16.is_contiguous(memory_format=torch.channels_last):
            x_nhwc_fp16 = x_nhwc_fp16.to(memory_format=torch.channels_last)
        dst = self._prepared_batches[batch][1] if out_f32 is None else out_f32
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = self._lib.fs_run(
            self._handle,
            batch,
            ctypes.c_void_p(x_nhwc_fp16.data_ptr()),
            ctypes.c_void_p(dst.data_ptr()),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"fs_run(batch={batch}) failed ({rc}): {self.last_error()}")
        return dst

    def run_static(self, batch: int) -> None:
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = self._lib.fs_run_static(self._handle, batch, ctypes.c_void_p(stream))
        if rc != 0:
            raise RuntimeError(f"fs_run_static(batch={batch}) failed ({rc}): {self.last_error()}")

    def run_e2e_sparse(
        self,
        d_input_ptr: int,
        orig_hw: tuple[int, int],
        ratio: float,
        pad: tuple[float, float],
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
    ) -> Any:
        if 1 + max_det * 6 > self._pinned_sparse.numel():
            self._pinned_sparse = torch.empty(1 + max_det * 6, dtype=torch.float32, pin_memory=True)
        stream_obj = torch.cuda.current_stream(self.device)
        rc = self._lib.fs_run_e2e_sparse(
            self._handle,
            ctypes.c_void_p(d_input_ptr),
            float(conf_thres),
            float(iou_thres),
            int(max_det),
            float(1.0 / ratio),
            float(pad[0]),
            float(pad[1]),
            float(orig_hw[1]),
            float(orig_hw[0]),
            ctypes.c_void_p(self._pinned_sparse.data_ptr()),
            ctypes.c_void_p(stream_obj.cuda_stream),
        )
        if rc != 0:
            raise RuntimeError(f"fs_run_e2e_sparse failed ({rc}): {self.last_error()}")
        stream_obj.synchronize()
        raw = self._pinned_sparse.numpy()
        n = int(raw[0])
        if n <= 0:
            return raw[1:1].reshape(0, 6).copy()
        return raw[1 : 1 + n * 6].reshape(n, 6).copy()

    def run_e2e_rgb(
        self,
        img_rgb: np.ndarray,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        max_det: int = 300,
    ) -> np.ndarray:
        if 1 + max_det * 6 > self._rgb_out_buf.size:
            self._rgb_out_buf = np.empty(1 + max_det * 6, dtype=np.float32)
        arr = np.ascontiguousarray(img_rgb, dtype=np.uint8)
        h, w = int(arr.shape[0]), int(arr.shape[1])
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = self._lib.fs_run_e2e_rgb(
            self._handle,
            ctypes.c_void_p(arr.ctypes.data),
            h,
            w,
            float(conf_thres),
            float(iou_thres),
            int(max_det),
            ctypes.c_void_p(self._rgb_out_buf.ctypes.data),
            ctypes.c_void_p(stream),
        )
        if rc != 0:
            raise RuntimeError(f"fs_run_e2e_rgb failed ({rc}): {self.last_error()}")
        n = int(self._rgb_out_buf[0])
        if n <= 0:
            return np.empty((0, 6), dtype=np.float32)
        return self._rgb_out_buf[1 : 1 + n * 6].reshape(n, 6).copy()

    def memory_stats(self, batch: int) -> dict[str, float]:
        w = ctypes.c_uint64()
        a = ctypes.c_uint64()
        ws = ctypes.c_uint64()
        rc = self._lib.fs_memory_stats(
            self._handle, batch, ctypes.byref(w), ctypes.byref(a), ctypes.byref(ws)
        )
        if rc != 0:
            raise RuntimeError(f"fs_memory_stats failed ({rc}): {self.last_error()}")
        mb = 1024.0 * 1024.0
        return {
            "weights_mb": round(w.value / mb, 2),
            "arena_mb": round(a.value / mb, 2),
            "workspace_mb": round(ws.value / mb, 2),
            "total_native_mb": round((w.value + a.value + ws.value) / mb, 2),
        }

    def fusion_stats(self) -> dict[str, int]:
        tot = ctypes.c_int()
        sw = ctypes.c_int()
        sm = ctypes.c_int()
        uf = ctypes.c_int()
        rc = self._lib.fs_fusion_stats(
            self._handle,
            ctypes.byref(tot),
            ctypes.byref(sw),
            ctypes.byref(sm),
            ctypes.byref(uf),
        )
        if rc != 0:
            raise RuntimeError(f"fs_fusion_stats failed ({rc}): {self.last_error()}")
        return {
            "total_convs": tot.value,
            "fused_swish": sw.value,
            "fused_sigmul": sm.value,
            "unfused_fallback": uf.value,
        }

    def profile_ops(self, batch: int, out_json_path: Path | str) -> None:
        stream = torch.cuda.current_stream(self.device).cuda_stream
        rc = self._lib.fs_profile_ops(
            self._handle,
            batch,
            ctypes.c_void_p(stream),
            str(out_json_path).encode("utf-8"),
        )
        if rc != 0:
            raise RuntimeError(f"fs_profile_ops failed ({rc}): {self.last_error()}")

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.fs_destroy(self._handle)
            self._handle = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()
