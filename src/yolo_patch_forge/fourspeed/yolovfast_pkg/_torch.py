"""Cross-platform PyTorch CUDA Graph (FP16) and CPU (FP32) backend."""

from contextlib import ExitStack, nullcontext, suppress

import numpy as np
import torch
from torch.nn import functional

from ._coreml import _axis, _resize, _row_pairs, _sample_centers

_PAD = 114.0 / 255.0
_OPTIONAL_CUDA_ERRORS = (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError)


class Model:
    def __init__(self, path, fast, load_meta, *, device, gate):
        self.resources = ExitStack()
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda"
        self.fast = bool(fast and self.is_cuda)
        model = torch.jit.load(str(path / "model.ts"), map_location=self.device).eval()
        if self.is_cuda:
            torch.backends.cudnn.benchmark = True
            model = model.half()
            dtype = torch.float16
        else:
            model = model.float()
            dtype = torch.float32
        self._model = model
        self._graph = None
        self._static_out = None

        # Read expected size from metadata, then probe once to validate static shapes.
        meta_file = path / "yolovfast_meta.json"
        if not meta_file.is_file():
            raise FileNotFoundError(meta_file)
        import json

        size = int(json.loads(meta_file.read_text())["imgsz"])
        self.imgsz = size
        self.input = torch.full((1, 3, size, size), _PAD, device=self.device, dtype=dtype)
        if self.is_cuda:
            self.input = self.input.to(memory_format=torch.channels_last)
        with torch.inference_mode():
            outputs = self._model(self.input)
            if self.is_cuda:
                with suppress(Exception):
                    self._model = torch.jit.freeze(self._model)
                for _ in range(3):
                    outputs = self._model(self.input)
                torch.cuda.synchronize(self.device)
        del model  # The unfrozen module can keep the original weight storage alive.
        shapes = [tuple(int(d) for d in t.shape) for t in outputs]
        self.meta = load_meta(path, size, shapes)
        self._ids = None
        self._gate = gate
        if self.fast:
            # Some PyTorch builds expose nonzero_static without a CUDA kernel.
            with suppress(AttributeError, NotImplementedError):
                torch.nonzero_static(torch.zeros(1, device=self.device, dtype=torch.bool), size=1)
                # The extra index detects overflow without dropping any candidates.
                capacity = 128
                channels = 4 * self.meta["reg_max"] + self.meta["nc"]
                self._ids = torch.empty(capacity + 1, dtype=torch.long, pin_memory=True)
                self._rows = torch.empty((capacity, channels), dtype=dtype, pin_memory=True)
            with torch.inference_mode():
                self._fusion = None
                with suppress(*_OPTIONAL_CUDA_ERRORS):
                    from ._cuda import prepare

                    self._fusion = prepare(self._model, self.input, outputs)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    with self._fusion or nullcontext():
                        self._static_out = self._model(self.input)
                    if self._ids is not None:
                        self._pack(self._static_out, capture=True)
                torch.cuda.synchronize(self.device)
            self._graph = graph

    def forward_tensors(self):
        with torch.inference_mode():
            if self._graph is not None:
                self._graph.replay()
                return self._static_out
            return self._model(self.input)

    def forward(self):
        outputs = self.forward_tensors()
        return [t[0].detach().cpu().numpy() for t in outputs]

    def _pack(self, outputs, *, capture):
        nl = len(outputs) // 3
        maxima = torch.cat([t.flatten() for t in outputs[2 * nl :]]).float()
        active = maxima > self._gate
        if capture:
            ids = torch.nonzero_static(active, size=self._ids.numel()).flatten()
            self._ids.copy_(ids, non_blocking=True)
            ids = ids[:-1].clamp_min(0)
        else:
            ids = torch.nonzero(active).flatten()

        def gather(levels):
            packed = torch.cat([t[0].flatten(1).T for t in levels])
            return packed.index_select(0, ids)

        rows = torch.cat((gather(outputs[:nl]), gather(outputs[nl : 2 * nl])), 1)
        if capture:
            self._rows.copy_(rows, non_blocking=True)
        else:
            return ids.cpu().numpy(), rows.float().cpu().numpy()

    def extract_sparse(self):
        outputs = self.forward_tensors()
        if self._ids is not None:
            torch.cuda.current_stream(self.device).synchronize()
            ids = self._ids.numpy()
            if ids[-1] < 0:
                count = np.count_nonzero(ids >= 0)
                return ids[:count], self._rows.numpy()[:count].astype(np.float32)
        return self._pack(outputs, capture=False)


class Letterbox:
    def __init__(self, size, exact, device="cuda"):
        self.size = size
        self.exact = exact
        self.is_cuda = torch.device(device).type == "cuda"
        self.device = torch.device(device)
        self.last = None
        self._pinned = None
        self._gpu_u8 = None
        self._source = None
        self._resize_kernel = None
        if self.is_cuda and exact:
            with suppress(*_OPTIONAL_CUDA_ERRORS):
                from ._cuda import _launcher

                self._resize_kernel = _launcher(torch.cuda.current_device(), b"resize")

    def _resize_exact(self, dest, swap, height, pairs):
        source = self._gpu_u8
        w = source.shape[1]
        _, nh, nw = dest.shape
        # Different frame heights can produce the same compact upload shape.
        if self._source != (height, w):
            vertical = _axis(height, nh, False) if pairs is None else pairs[1]
            arrays = (*_axis(w, nw, True), *vertical)
            self._axes = tuple(torch.as_tensor(a, device=self.device) for a in arrays)
            self._source = (height, w)
        if (
            self._resize_kernel
            and dest.dtype == torch.float16
            and dest.stride(0) == 1
            and dest.stride(2) == 3
        ):
            self._resize_kernel(
                (source, dest, *self._axes), dest.numel(), 3 * nw, 3 * w, dest.stride(1), int(swap)
            )
            return None
        a, b, frac, y, z, t = self._axes

        # Match the two integer rounding steps of the portable resizer.
        def mix(rows, axis, lo, hi, weight):
            first = rows.index_select(axis, lo).int()
            delta = rows.index_select(axis, hi).int().sub_(first)
            return delta.mul_(weight).add_(32768).bitwise_right_shift_(16).add_(first).byte()

        x = mix(source.flatten(1), 1, a, b, frac)
        return mix(x, 0, y, z, t).view(nh, nw, 3)

    def __call__(self, m, arr, swap):
        size, h, w = self.size, *arr.shape[:2]
        ratio = size / max(w, h)
        nw, nh = round(w * ratio), round(h * ratio)
        if not nw or not nh:
            raise ValueError("Empty resize")
        top, left = (size - nh) // 2, (size - nw) // 2
        if self.last != (nw, nh):
            m.input.fill_(_PAD)
            self.last = (nw, nh)
        # Bound the pinned upload buffer for large camera frames.
        factor = w // nw
        centers = (
            self.is_cuda
            and self.exact
            and factor > 1
            and factor % 2
            and (w, h) == (factor * nw, factor * nh)
        )
        pairs = None
        if centers:
            h, w = nh, nw
        elif self.is_cuda and self.exact and h > 3 * nh and 2 * nh * w <= 9 * size**2:
            pairs = _row_pairs(h, nh)
            h = 2 * nh
        elif (nw, nh) != (w, h) and (not self.is_cuda or (self.exact and w * h > 9 * size**2)):
            arr = _resize(arr, nw, nh)
            h, w = nh, nw
        dest = m.input[0, :, top : top + nh, left : left + nw]
        if self.is_cuda:
            if self._pinned is None or self._pinned.shape != (h, w, 3):
                self._pinned = torch.empty((h, w, 3), dtype=torch.uint8, pin_memory=True)
                self._gpu_u8 = torch.empty((h, w, 3), dtype=torch.uint8, device=self.device)
            upload = self._pinned.numpy()
            if centers:
                _sample_centers(arr, upload, factor)
            elif pairs is not None:
                np.take(arr, pairs[0], axis=0, out=upload, mode="clip")
            else:
                upload[:] = arr
            self._gpu_u8.copy_(self._pinned, non_blocking=True)
            pixels = self._gpu_u8
            if self.exact and (nw, nh) != (w, h):
                pixels = self._resize_exact(dest, swap, arr.shape[0], pairs)
                if pixels is None:
                    return
            img = pixels.permute(2, 0, 1)
            if swap:
                img = img.flip(0)
            if not self.exact and (nw, nh) != (w, h):
                img = functional.interpolate(
                    img.unsqueeze(0).float(), size=(nh, nw), mode="bilinear", align_corners=False
                )[0].half()
            torch.mul(img, 1.0 / 255.0, out=dest)
        else:
            if swap:
                arr = arr[:, :, ::-1]
            np.multiply(arr.transpose(2, 0, 1), np.float32(1 / 255), out=dest.numpy())
