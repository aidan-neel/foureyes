"""Compare native R7 heads and instrumented prefixes. Use export's NumPy environment."""

import json
from collections import defaultdict
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from ultralytics import YOLO

from .coreml_engine import CoreML
from .coreml_export import SpatialAttention
from .coreml_rounds import placement, setup
from .metal_bench import WEIGHTS
from .mps_bench import _input
from .py_opt import build_fused_yolo11s


class Stem(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = build_fused_yolo11s(str(WEIGHTS)).model[0].conv

    def forward(self, x):
        x = self.conv(x)
        return x, torch.nn.functional.silu(x), x * (torch.tanh(0.5 * x) * 0.5 + 0.5)


def stem_test(frames):
    x = torch.zeros(1, 3, 640, 640)
    package = ct.convert(
        torch.jit.trace(Stem(), x),
        inputs=[ct.TensorType(name="rgb", shape=x.shape, dtype=np.float16)],
        outputs=[ct.TensorType(name=k, dtype=np.float16) for k in ("pre", "post", "tanh")],
        minimum_deployment_target=ct.target.macOS15,
    )
    result = {}
    with CoreML(7, "ALL") as e:
        for unit in (ct.ComputeUnit.ALL, ct.ComputeUnit.CPU_AND_GPU):
            model = ct.models.MLModel(
                package.get_spec(), weights_dir=package.weights_dir, compute_units=unit
            )
            plan = placement(Path(model.get_compiled_model_path()), unit.name)
            stats = []
            for rgb in frames:
                out = model.predict({"rgb": e.letterbox(rgb)})
                ref = torch.nn.functional.silu(torch.from_numpy(out["pre"]).float()).numpy()
                stats.append([np.abs(out[k] - ref).mean() for k in ("post", "tanh")])
            silu, tanh = np.mean(stats, axis=0)
            result[unit.name] = dict(compute_plan=plan, silu_mae=float(silu), tanh_mae=float(tanh))
    return result


class Probes(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = build_fused_yolo11s(str(WEIGHTS)).model
        block = self.model[10].m[0]
        block.attn = SpatialAttention(block.attn)
        self.taps = {}
        for name in (
            "0.conv",
            "0",
            "1",
            "4",
            "6",
            "8.cv2.conv",
            "8",
            "9",
            "10.m.0.attn",
            "10",
            "16",
            "22",
        ):
            self.model.get_submodule(name).register_forward_hook(
                self.capture("m" + name.replace(".", "_"))
            )

    def capture(self, name):
        def hook(_, inputs, out):
            self.taps[name] = out.clone()

        return hook

    def forward(self, x):
        saved = []
        for m in self.model[:23]:
            if m.f != -1:
                x = saved[m.f] if isinstance(m.f, int) else [saved[i] for i in m.f]
            x = m(x)
            saved.append(x)
        return tuple(self.taps.values())


def compare(log, key, a, b):
    diff = np.abs(a.astype(np.float32) - b.astype(np.float32))
    log[key].append([float(diff.mean()), float(diff.max())])


@torch.no_grad()
def main():
    _, frames, _, _ = setup()
    probes = Probes().eval()
    x = torch.zeros(1, 3, 640, 640)
    traced = torch.jit.trace(probes, x, check_trace=False)
    package = ct.convert(
        traced,
        inputs=[ct.TensorType(name="rgb", shape=x.shape, dtype=np.float16)],
        outputs=[ct.TensorType(name=k, dtype=np.float16) for k in probes.taps],
        minimum_deployment_target=ct.target.macOS15,
        skip_model_load=True,
    )
    models = [
        ct.models.MLModel(package.get_spec(), weights_dir=package.weights_dir, compute_units=unit)
        for unit in (ct.ComputeUnit.ALL, ct.ComputeUnit.CPU_AND_GPU)
    ]
    stock = YOLO(str(WEIGHTS)).model.eval()
    stock.fuse()
    stock.to("mps")
    outputs = {}

    def capture(name):
        def hook(_, inputs, out):
            outputs[name] = out

        return hook

    for branch, kind in (("cv2", "box"), ("cv3", "cls")):
        for i, m in enumerate(getattr(stock.model[23], branch)):
            m.register_forward_hook(capture(f"{kind}_P{i + 3}"))
    log = defaultdict(list)
    with CoreML(7, "ALL") as ane, CoreML(7, "CPU_AND_GPU") as gpu:
        for rgb in frames:
            stock(_input(rgb, False)[0])
            inp = ane.letterbox(rgb)
            a, g = ane.run_static(), gpu.run_fp16(inp)
            for i, key in enumerate(("box_P3", "box_P4", "box_P5", "cls_P3", "cls_P4", "cls_P5")):
                ref = outputs[key].cpu().numpy()
                compare(log, key + "_ane_r0", a[i], ref)
                compare(log, key + "_gpu_r0", g[i], ref)
                compare(log, key + "_ane_gpu", a[i], g[i])
            p, q = [model.predict({"rgb": inp}) for model in models]
            for key in probes.taps:
                compare(log, key + "_all_gpu", p[key], q[key])
    result = {
        k: dict(
            image139_mae_max=v[0],
            mean_abs=float(np.mean(v, axis=0)[0]),
            max_abs=float(np.max(v, axis=0)[1]),
        )
        for k, v in log.items()
    }
    result["stem"] = stem_test(frames)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
