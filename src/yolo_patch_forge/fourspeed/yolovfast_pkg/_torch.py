"""Cross-platform PyTorch CUDA Graph (FP16) and CPU (FP32) backend."""

from contextlib import ExitStack, suppress

import numpy as np
import torch
from torch.nn import functional

from ._coreml import _resize

_PAD = 114.0 / 255.0


class Model:
    def __init__(self, path, fast, backings, load_meta, device="cuda"):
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
        self._dtype = dtype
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
        shapes = [tuple(int(d) for d in t.shape) for t in outputs]
        self.meta = load_meta(path, size, shapes)
        if self.fast:
            with torch.inference_mode():
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self._static_out = self._model(self.input)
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

    def extract_sparse(self, gate, end2end, limit, strides, imgsz):
        """Filter maxima on GPU so only surviving anchors cross PCIe."""
        outputs = self.forward_tensors()
        nl = len(strides)
        maxima = torch.cat([t[0, 0].reshape(-1) for t in outputs[2 * nl :]]).float()
        ids = torch.nonzero(maxima > gate, as_tuple=False).reshape(-1)
        if ids.numel() == 0:
            return None
        ids_cpu = ids.cpu().numpy()
        if end2end:
            scores = 1.0 / (
                1.0 + np.exp(-maxima[ids].cpu().numpy(), dtype=np.float64).astype(np.float32)
            )
            order = np.argsort(-scores, kind="stable")[:limit]
            ids_cpu = ids_cpu[order]
            ids = torch.from_numpy(ids_cpu).to(self.device)
        num = len(ids_cpu)
        reg_ch = outputs[0].shape[1]
        nc = outputs[nl].shape[1]
        boxes = np.empty((num, reg_ch), np.float32)
        logits = np.empty((num, nc), np.float32)
        start = 0
        for i, stride in enumerate(strides):
            side = imgsz // stride
            span = side * side
            mask = (ids >= start) & (ids < start + span)
            if bool(mask.any()):
                rows = torch.nonzero(mask, as_tuple=False).reshape(-1)
                local = ids[rows] - start
                y = torch.div(local, side, rounding_mode="floor")
                x = local - y * side
                idx = rows.cpu().numpy()
                boxes[idx] = outputs[i][0, :, y, x].transpose(0, 1).float().cpu().numpy()
                logits[idx] = outputs[i + nl][0, :, y, x].transpose(0, 1).float().cpu().numpy()
            start += span
        return ids_cpu, boxes, logits, int(maxima.numel())


class Letterbox:
    def __init__(self, size, exact, device="cuda"):
        self.size = size
        self.exact = exact
        self.is_cuda = torch.device(device).type == "cuda"
        self.device = torch.device(device)
        self.last = None
        self._pinned = None
        self._gpu_u8 = None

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
        if (nw, nh) != (w, h) and (self.exact or not self.is_cuda):
            arr = _resize(arr, nw, nh)
            h, w = nh, nw
        if self.is_cuda:
            if self._pinned is None or self._pinned.shape != (h, w, 3):
                self._pinned = torch.empty((h, w, 3), dtype=torch.uint8, pin_memory=True)
                self._gpu_u8 = torch.empty((h, w, 3), dtype=torch.uint8, device=self.device)
            self._pinned.numpy()[:] = arr
            self._gpu_u8.copy_(self._pinned, non_blocking=True)
            img = self._gpu_u8.permute(2, 0, 1)
            if swap:
                img = img.flip(0)
            if (nw, nh) != (w, h):
                img = functional.interpolate(
                    img.unsqueeze(0).float(), size=(nh, nw), mode="bilinear", align_corners=False
                )[0]
            m.input[0, :, top : top + nh, left : left + nw] = img.to(torch.float16) * (1.0 / 255.0)
        else:
            if swap:
                arr = arr[:, :, ::-1]
            buf = np.array(arr, copy=True) if not arr.flags.writeable else np.ascontiguousarray(arr)
            tensor = torch.from_numpy(buf).permute(2, 0, 1).float()
            m.input[0, :, top : top + nh, left : left + nw] = tensor * (1.0 / 255.0)
