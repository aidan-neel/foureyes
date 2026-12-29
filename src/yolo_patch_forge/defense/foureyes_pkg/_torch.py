"""Cross-platform PyTorch CUDA (FP16 autocast + CUDA Graphs) and CPU (FP32) backend for Foureyes."""

from contextlib import suppress

import numpy as np
import torch


def load_module(path, device, *, fast=True):
    """Load one TorchScript stage archive once so full and roi share weights in memory."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
    # Upcast packed FP16 weights so CPU runs natively and CUDA uses autocast FP16
    # (keeping SafeForensicBranch norms and reductions safe in FP32).
    mod = torch.jit.load(str(path), map_location=dev).float().eval()
    return _prepare_cuda(mod, fast) if dev.type == "cuda" else mod


def _prepare_cuda(mod, fast):
    methods = ["full", "roi"] if hasattr(mod, "roi") else ["full"]
    if fast:
        with suppress(Exception):
            return torch.jit.freeze(mod, preserved_attrs=methods)
    # AMP must see the scripted autocast boundary and the forensic convolutions
    # together. Freezing already inlines them, but an unfrozen module needs this pass.
    for name in methods:
        torch._C._jit_pass_inline(getattr(mod, name).graph)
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
        self._graph_source = None
        self._graph_failed = False
        self._size = size
        self._use_u8 = False
        self._host_u8 = self._gpu_u8 = None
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
            if function == "full" and size == 576:
                shape = (640, 640, 3)
                self._host_u8 = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
                self._gpu_u8 = torch.empty(shape, dtype=torch.uint8, device=self._device)
                self.inputs["rgb_u8"] = self._host_u8.numpy()
                self.feed_u8 = self._feed_u8
        else:
            self.inputs = {"rgb": np.empty((1, 3, size, size), np.float32)}

    def _feed_u8(self, canvas):
        """Select the pinned byte input for the next forward only."""
        if canvas.shape != self.inputs["rgb_u8"].shape:
            raise ValueError("Expected a 640×640 RGB canvas")
        np.copyto(self.inputs["rgb_u8"], canvas, casting="no")
        self._use_u8 = True

    def _run(self, args, use_u8):
        if use_u8:
            x = self._gpu_u8.permute(2, 0, 1).unsqueeze(0).float()
            x = torch.nn.functional.interpolate(
                x, size=(self._size, self._size), mode="bilinear", align_corners=False
            )
            self._gpu_rgb.copy_(x * (1.0 / 255.0))
        return self._fn(*args)

    def _capture_graph(self, args, use_u8):
        try:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with (
                torch.cuda.stream(stream),
                torch.inference_mode(),
                torch.amp.autocast("cuda", dtype=torch.float16),
            ):
                for _ in range(3):
                    self._run(args, use_u8)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with (
                torch.cuda.graph(graph),
                torch.inference_mode(),
                torch.amp.autocast("cuda", dtype=torch.float16),
            ):
                out = self._run(args, use_u8)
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
        use_u8, self._use_u8 = self._use_u8, False
        with torch.inference_mode():
            if self._shared is not None:
                args = self._shared._evidence
                if args is None:
                    raise RuntimeError("Primary stage must run before secondary stage")
            elif self._is_cuda:
                if use_u8:
                    self._gpu_u8.copy_(self._host_u8, non_blocking=True)
                else:
                    self._gpu_rgb.copy_(self._host_rgb, non_blocking=True)
                args = (self._gpu_rgb,)
            else:
                args = (torch.from_numpy(self.inputs["rgb"]),)

            # Recapturing the primary also changes the addresses of its evidence.
            source = self._shared._graph if self._shared is not None else use_u8
            if self._graph_source is not source:
                self._graph_source = source
                self._graph = self._graph_out = None
                self._graph_failed = False
            if self._graph is not None:
                self._graph.replay()
                result = self._graph_out
            elif self._is_cuda:
                result = None
                if self._fast and source is not None and not self._graph_failed:
                    result = self._capture_graph(args, use_u8)
                if result is None:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        result = self._run(args, use_u8)
            else:
                result = self._fn(*args)

            if self._shares_evidence:
                logits = result[0]
                self._evidence = (args[0], *result[1:])
            else:
                logits = result
            return {self._out_key: logits.float().cpu().numpy()}

    def close(self):
        if hasattr(self, "feed_u8"):
            del self.feed_u8
        self.inputs.clear()
        self._host_u8 = self._gpu_u8 = None
        self._graph_source = None
        self._graph = None
        self._graph_out = None
        self._gpu_rgb = None
        self._host_rgb = None
        self._module = None
        self._fn = None
        self._evidence = None
