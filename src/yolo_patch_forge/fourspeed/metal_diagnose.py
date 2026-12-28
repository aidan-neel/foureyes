"""Compare separately compiled Metal prefixes against the fused R0 on the benchmark frames."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from .metal_bench import ROUNDS, WEIGHTS, CocoDataset, MetalEngine
from .metal_rounds import PROMOTE
from .mps_bench import _input


@torch.inference_mode()
def diagnose(frames):
    stock = YOLO(str(WEIGHTS)).model.eval()
    stock.fuse()
    stock.to("mps")
    ids = {1: 0, 2: 1, 8: 2, 15: 4, 29: 6, 43: 8, 46: 9, 56: 10, 72: 16, 80: 19, 95: 22}
    targets = {tap: stock.model[idx] for tap, idx in ids.items()}
    for level in range(3):
        for branch in range(2):
            targets[98 + 8 * level + 5 * branch] = getattr(stock.model[-1], f"cv{branch + 2}")[
                level
            ][-1]
    # One output at a time bounds memory even at the stem.
    result = {}
    for tap in [*targets, 0]:
        outputs = []
        if tap:
            hook = targets[tap].register_forward_hook(
                lambda m, x, y, values=outputs: values.append(y.cpu().numpy())
            )
        for rgb in frames:
            raw = stock(_input(rgb, False)[0])[0]
            if not tap:
                outputs.append(raw.cpu().numpy())
        if tap:
            hook.remove()
        row = {}
        for name, kwargs in (
            ("nchw", {}),
            ("nhwc", {"nhwc": True}),
            ("guarded", {"promote": PROMOTE}),
        ):
            with MetalEngine(tap=tap, optimization=1, **kwargs) as e:
                diffs = []
                for rgb, ref in zip(frames, outputs, strict=True):
                    e.letterbox(rgb)
                    diff = np.abs(e.run_static() - ref)
                    diffs.append([float(diff.mean()), float(diff.max())])
                row[name] = dict(
                    mae=float(np.mean(diffs, axis=0)[0]),
                    maximum=max(x[1] for x in diffs),
                    image139=diffs[0],
                )
        result[tap] = row
        print(tap, row, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, default=Path("/tmp/fourspeed-coco"))
    args = parser.parse_args()
    ds = CocoDataset(
        "sorted500", args.coco / "val2017", args.coco / "annotations/instances_val2017.json"
    )
    frames = [ds.load_rgb(i) for i in json.loads(ROUNDS.read_text())["R0"]["frame_ids"]]
    ROUNDS.with_name("mps_prefix_errors.json").write_text(
        json.dumps(diagnose(frames), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
