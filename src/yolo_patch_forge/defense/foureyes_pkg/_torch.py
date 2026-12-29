"""Cross-platform PyTorch CUDA (FP16 autocast + CUDA Graphs) and CPU (FP32) backend for Foureyes."""

from contextlib import suppress

import numpy as np
import torch


def load_module(path, device, *, fast=True):
    """Load one TorchScript stage archive once so full and roi share weights in memory."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    # Stored as FP16 on disk; upcast to FP32 so CPU runs natively and CUDA uses autocast FP16
    # (keeping SafeForensicBranch norms and reductions safe in FP32).
    mod = torch.jit.load(str(path), map_location=dev).float().eval()
    if dev.type == "cuda" and fast:
        with suppress(Exception):
            mod = torch.jit.freeze(mod, preserved_attrs=["full", "roi"])
    return mod


class Model:
    """Matches `_coreml.Model` so Guard runs identically on Apple Silicon, CUDA, and CPU."""

    def __init__(
        self,
        module,
        function="full",
        size=576,
        *,
        device="cuda",
        fast=True,
        shared=None,
        output_key="logits_s4",
        shares_evidence=False,
    ):
        self._module = module
        self._fn = getattr(module, function)
        self._device = torch.device(device)
        self._is_cuda = self._device.type == "cuda"
        self._fast = bool(fast) and self._is_cuda
        self._shared = shared
        self._out_key = output_key
        self._shares_evidence = shares_evidence
        self._evidence = None
        self._graph = None
        self._graph_failed = False
        self._graph_out = None
        self._gpu_rgb = None
        self._host_rgb = None
        if shared is not None:
            self.inputs = {"rgb": shared.inputs["rgb"]}
        elif self._is_cuda:
            self._host_rgb = torch.empty((1, 3, size, size), dtype=torch.float32, pin_memory=True)
            self._gpu_rgb = torch.empty(
                (1, 3, size, size), dtype=torch.float32, device=self._device
            )
            self.inputs = {"rgb": self._host_rgb.numpy()}
        else:
            self.inputs = {"rgb": np.empty((1, 3, size, size), np.float32)}

    def _capture_graph(self, args):
        if self._shared is not None and self._shared._graph is None:
            self._graph_failed = True
            return None
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with (
                torch.cuda.stream(stream),
                torch.inference_mode(),
                torch.amp.autocast("cuda", dtype=torch.float16),
            ):
                for _ in range(3):
                    self._fn(*args)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(graph),
                torch.inference_mode(),
                torch.amp.autocast("cuda", dtype=torch.float16),
            ):
                out = self._fn(*args)
            graph.replay()
            self._graph = graph
            self._graph_out = out
            return out
        except Exception:
            self._graph = None
            self._graph_out = None
            self._graph_failed = True
            return None

    def forward(self):
        if self._module is None:
            raise RuntimeError("Model is closed")
        with torch.inference_mode():
            if self._shared is not None:
                args = self._shared._evidence
                if args is None:
                    raise RuntimeError("Primary stage must run before secondary stage")
            elif self._is_cuda:
                self._gpu_rgb.copy_(self._host_rgb, non_blocking=True)
                args = (self._gpu_rgb,)
            else:
                args = (torch.from_numpy(self.inputs["rgb"]),)

            if self._graph is not None:
                self._graph.replay()
                result = self._graph_out
            elif self._fast and not self._graph_failed:
                result = self._capture_graph(args)
                if result is None:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        result = self._fn(*args)
            elif self._is_cuda:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    result = self._fn(*args)
            else:
                result = self._fn(*args)

            if self._shares_evidence:
                logits = result[0]
                self._evidence = (args[0], *result[1:])
            else:
                logits = result
            return {self._out_key: logits.float().cpu().numpy()}

    def close(self):
        self._graph = None
        self._graph_out = None
        self._gpu_rgb = None
        self._host_rgb = None
        self._module = None
        self._fn = None
        self._evidence = None
