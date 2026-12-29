"""Cross-platform PyTorch CUDA Graph (FP16) and CPU (FP32) backend."""

import os
from contextlib import ExitStack, nullcontext, suppress

import numpy as np
import torch
from torch.nn import functional

from ._coreml import _axis, _resize, _row_pairs, _sample_centers

_PAD = 114.0 / 255.0
_OPTIONAL_CUDA_ERRORS = (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError)


class Captured:
    """Fixed-shape raw outputs for models with their own preprocessing and decoder."""

    @torch.inference_mode()
    def __init__(self, model, example):
        from torch.utils._pytree import tree_flatten

        if not isinstance(model, torch.nn.Module) or any(
            getattr(m, "training", False) for m in model.modules()
        ):
            raise ValueError("Expected an eval-mode torch module")
        if (
            not isinstance(example, torch.Tensor)
            or not example.is_cuda
            or example.dtype not in (torch.float16, torch.float32)
            or example.ndim != 4
            or not example.numel()
        ):
            raise ValueError(
                "Expected a CUDA FP16 or FP32 tensor shaped [batch, channels, height, width]"
            )
        if any(t.device != example.device for t in (*model.parameters(), *model.buffers())):
            raise ValueError("Place the model and example on the same CUDA device")
        # A replay uses the original parameter addresses. Keep the module alive.
        self._model = model
        self._input = example.clone()
        self._stream = torch.cuda.current_stream(example.device)
        with torch.cuda.device(example.device):
            stream = torch.cuda.Stream()
            stream.wait_stream(self._stream)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._input.copy_(example)
                    reference, spec = tree_flatten(model(self._input))
                if not reference or not all(
                    isinstance(t, torch.Tensor) and t.device == example.device for t in reference
                ):
                    raise ValueError("Expected raw CUDA tensor outputs")
                reference = [t.clone() for t in reference]

                def matches(result):
                    values, layout = tree_flatten(result)
                    return layout == spec and all(
                        x.dtype == y.dtype and torch.equal(x, y)
                        for x, y in zip(reference, values, strict=True)
                    )

                mode = nullcontext()
                with suppress(*_OPTIONAL_CUDA_ERRORS):
                    from ._raw import RawMode

                    self._input.copy_(example)
                    trial = RawMode(model, self._input)
                    self._input.copy_(example)
                    with trial:
                        candidate = model(self._input)
                    if (
                        trial.used
                        and trial.expected is None
                        and trial.resize.pending is None
                        and trial.joins.pending is None
                        and trial.joins.prediction is None
                        and trial.residual is None
                        and matches(candidate)
                    ):
                        mode = trial
                        # Graph replay reads the packed statistics at fixed addresses.
                        self._norms = trial.layers
                        self._packed = dict(trial.packed)
                        self._packed.update(
                            (w, (f, True)) for w, f in trial.stems.items() if f is not None
                        )
                        self._packed.update(
                            (k, (op.weight, False))
                            for k, op in trial.heads.items()
                            if op.weight is not k[0]
                        )
                        self._packed.update(
                            (w, (op.partial.weight, False))
                            for w, op in trial.points.items()
                            if op.partial is not None and op.partial.weight is not w
                        )
                        self._leaky_count = len(trial.leaky)
                    del candidate
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=stream), mode:
                self._output = model(self._input)
            self._input.copy_(example)
            self._graph.replay()
            if not matches(self._output):
                raise ValueError("CUDA replay differs from warmup. Use a stateless, static model.")

    def __call__(self, image, *, copy=True):
        from torch.utils._pytree import tree_map

        x = self._input
        if not isinstance(image, torch.Tensor) or (image.shape, image.dtype, image.device) != (
            x.shape,
            x.dtype,
            x.device,
        ):
            raise ValueError("Expected the captured shape, dtype and device")
        if torch.cuda.current_stream(x.device) != self._stream:
            raise RuntimeError("Use the CUDA stream that created the capture")
        with torch.inference_mode():
            x.copy_(image)
            self._graph.replay()
        return tree_map(torch.clone, self._output) if copy else self._output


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
        self._gather = None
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
                    from ._cuda import gather_kernel, prepare

                    self._fusion = prepare(self._model, self.input, outputs)
                    self._gather = gather_kernel(self.input.get_device())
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
            ids = ids[:-1]
        else:
            ids = torch.nonzero(active).flatten()

        def gather(levels):
            packed = torch.cat([t[0].flatten(1).T for t in levels])
            return packed.index_select(0, ids)

        rows = self._gather(outputs, ids) if self._gather else None
        if rows is None:
            if capture:
                ids = ids.clamp_min(0)
            rows = torch.cat((gather(outputs[:nl]), gather(outputs[nl : 2 * nl])), 1)
        if capture:
            self._rows.copy_(rows, non_blocking=True)
        else:
            return ids.cpu().numpy(), rows.float().cpu().numpy()

    def extract_sparse(self):
        return self._read_sparse(self.forward_tensors())

    def _read_sparse(self, outputs):
        if self._ids is not None:
            torch.cuda.current_stream(self.device).synchronize()
            ids = self._ids.numpy()
            if ids[-1] < 0:
                count = np.count_nonzero(ids >= 0)
                return ids[:count], self._rows.numpy()[:count].astype(np.float32)
        return self._pack(outputs, capture=False)

    @staticmethod
    def can_pair():
        # Allow for two logical CPUs per core. Concurrent forwards slow down
        # when each PyTorch team already uses most of the physical cores.
        cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        return 4 * torch.get_num_threads() <= (cpus or 1)

    def cpu_pairs(self, frames, letterbox, swap, decode):
        from concurrent.futures import ThreadPoolExecutor
        from copy import copy

        spare = copy(self)
        spare.input = torch.empty_like(self.input)
        resize = Letterbox(self.imgsz, letterbox.exact, self.device)
        results = []
        # Consume each source before advancing an iterator that may reuse
        # its camera buffer. Only the read-only graph and weights are shared.
        with ThreadPoolExecutor(1, initializer=torch.init_num_threads) as worker:
            for first in frames:
                resize(spare, first, swap)
                pending = worker.submit(spare.forward)
                second = next(frames, None)
                if second is not None:
                    letterbox(self, second, swap)
                    heads = self.forward()
                results.append(decode(pending.result(), first.shape[1], first.shape[0]).copy())
                if second is not None:
                    results.append(decode(heads, second.shape[1], second.shape[0]).copy())
        return results

    def pipeline(self, frames, letterbox, swap, decode):
        main = torch.cuda.current_stream(self.device)
        transfer = torch.cuda.Stream(device=self.device)
        previous = None
        results = []
        try:
            for frame in frames:
                # Upload during the preceding graph. The resize stays on the
                # graph stream, so it cannot overwrite a live model input.
                letterbox(self, frame, swap, transfer if previous else None)
                if previous:
                    ids, rows = self._read_sparse(self._static_out)
                    ids = ids.copy()  # The next replay overwrites pinned indices.
                else:
                    # Like _read_sparse, finish using both upload buffers before reuse.
                    main.synchronize()
                self._graph.replay()
                if previous:
                    results.append(decode(ids, rows, *previous).copy())
                previous = frame.shape[1], frame.shape[0]
            if previous:
                results.append(decode(*self._read_sparse(self._static_out), *previous).copy())
        finally:
            # An invalid frame or interrupted iterator can leave a graph in flight.
            main.synchronize()
        return results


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

                self._compact = _launcher(torch.cuda.current_device(), b"compact")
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

    @staticmethod
    def _pack_samples(arr, upload, factor, rows):
        # Copy the central RGB pixel or pair as one 4- or 8-byte word.
        # A factor >= 3 leaves at least one more pixel before the row ends.
        pitch = arr.shape[1] * 3
        word = np.uint32 if rows == 1 else np.uint64
        src = np.ndarray(
            (upload.shape[0] // rows, rows, upload.shape[1]),
            dtype=word,
            buffer=arr,
            offset=((factor - rows) // 2) * (pitch + 3),
            strides=(pitch * factor, pitch, 3 * factor),
        )
        upload.view(word).reshape(src.shape)[:] = src

    def __call__(self, m, arr, swap, transfer=None):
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
        dest = m.input[0, :, top : top + nh, left : left + nw]
        regular = (w, h) == (factor * nw, factor * nh)
        compact = (
            self._resize_kernel
            and factor >= 3
            and regular
            and arr.flags.c_contiguous
            and dest.dtype == torch.float16
            and dest.stride(0) == 1
            and dest.stride(2) == 3
        )
        centers = self.is_cuda and self.exact and factor > 1 and factor % 2 and regular
        pairs = None
        rows = 1 if factor % 2 else 2
        if compact:
            h, w = rows * nh, nw
        elif centers:
            h, w = nh, nw
        elif self.is_cuda and self.exact and h > 3 * nh and 2 * nh * w <= 9 * size**2:
            pairs = _row_pairs(h, nh)
            h = 2 * nh
        elif (nw, nh) != (w, h) and (not self.is_cuda or (self.exact and w * h > 9 * size**2)):
            arr = _resize(arr, nw, nh)
            h, w = nh, nw
        if self.is_cuda:
            shape = (h, w, 4 * rows if compact else 3)
            if self._pinned is None or self._pinned.shape != shape:
                self._pinned = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
                self._gpu_u8 = torch.empty(shape, dtype=torch.uint8, device=self.device)
                transfer = None  # The allocator can reuse storage from the current stream.
            upload = self._pinned.numpy()
            if compact:
                self._pack_samples(arr, upload, factor, rows)
            elif centers:
                _sample_centers(arr, upload, factor)
            elif pairs is not None:
                np.take(arr, pairs[0], axis=0, out=upload, mode="clip")
            else:
                upload[:] = arr
            if transfer is None:
                self._gpu_u8.copy_(self._pinned, non_blocking=True)
            else:
                with torch.cuda.stream(transfer):
                    self._gpu_u8.copy_(self._pinned, non_blocking=True)
                torch.cuda.current_stream(self.device).wait_stream(transfer)
            if compact:
                self._compact((self._gpu_u8, dest), nw * nh, nw, rows, dest.stride(1), int(swap))
                return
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
