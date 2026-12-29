# Foureyes (Apple Silicon + NVIDIA CUDA / CPU)

`foureyes_v1.zip` (also copied as `foureyes.zip`) ships the flagship Foureyes cascade
for **both** Apple Silicon Core ML (`.mlmodelc`) and NVIDIA CUDA / CPU TorchScript (`.ts`)
with the YOLO11n evidence extractor baked in. Unzip the archive next to your application
and keep `foureyes/_models` intact.

- **Apple Silicon (macOS 15+, arm64):** Runs Core ML automatically via pure-Python `ctypes`
  and **NumPy only** (zero `torch`, `ultralytics`, `timm`, `cv2`, or `.dylib` files).
  The flagship runs the Neural Engine and Metal GPU concurrently and uses Accelerate
  for CPU operations. On an M2, median scan time was 30.22 ms for a primary hit
  and 45.34 ms for a clean frame at 640 pixels. Flash is retired in this release.
- **NVIDIA CUDA / CPU (Linux, Windows, x86_64):** Runs TorchScript automatically via
  **PyTorch + NumPy only** (FP16 autocast + CUDA Graphs on CUDA, FP32 on CPU; zero
  `ultralytics`, `timm`, `cv2`, or `.so` files). Use a CUDA-enabled PyTorch build for NVIDIA.

`Guard()` selects Core ML on Apple Silicon, CUDA when PyTorch sees an NVIDIA GPU,
and CPU otherwise. Check `guard.backend` after loading. Pass `backend="coreml"`,
`backend="cuda"` or `backend="cpu"` to select a backend explicitly.

```python
import numpy as np
from foureyes import Guard

rgb = np.full((480, 640, 3), 114, np.uint8)
with Guard() as guard:
    result = guard(rgb)
    print(guard.model_name, result.flagged, result.score, result.stage, result.boxes)
    safe = guard.mitigate(rgb, result, mode="gray")
    guard.benchmark(rgb, warmup=20, iters=100)
```

Use `scan_bgr(frame)` for BGR input. Mitigation always takes RGB. Each scan returns an
independent float32 probability map and a boolean mask in original pixel coordinates.
The mask is empty on clean frames. Dilation happens once on the unpadded 640 canvas,
then the mask is mapped back to the frame. Each box holds left, top, exclusive right,
exclusive bottom, peak probability, mean probability and masked pixel count. The score
is a pooled logit. Compare it with `result.threshold`, not a probability.

`gate="recall"` uses the frozen 5% operating point. `gate="strict"` selects the 1% point.
`roi=False` disables the catalog's zoom refinement and can change results. `fast=False`
disables specialization hints. Use `Guard(model_dir=path)` to open another bundle directory
containing `foureyes_meta.json`.

For video, use one guard per stream. Calls reuse model buffers and must be serialized.
Use `Guard(stabilize=True)` and `guard.scan(rgb, source_seq=sequence, capture_ms=timestamp)`.
Use increasing capture times in milliseconds and sequence numbers. Repeated or stale
frames earn no hit credit. Call `guard.tracker.reset()` when changing sources. The
compact tracker keeps up to three confirmed regions for at most three frames or 150 ms.
It omits the Forge display heatmap and scene-cut detector.

`mitigate(rgb, mask, mode, dilation_margin=12)` expects an already dilated boolean mask.
Choose `gray` for 114 gray, `bleed` to extend surrounding color with deterministic grain,
or `svd80` to keep the top 20% of singular values in the affected bounding region.
The margin controls feathering. SVD can be expensive on large regions.

## Export and verification in a Forge checkout

Conversion requires the Forge source, its training dependencies and Xcode.
For Core ML export, use a separate conversion environment. We tested Python 3.12,
PyTorch 2.11.0, coremltools 9.0 and NumPy 2.3.5. With NumPy 2.5.5, coremltools 9.0
failed during conversion. Running the packaged models requires no conversion tools
or NumPy downgrade.

Exporting `foureyes_v1` requires the frozen `v13_fable.pt` release checkpoint and the
original `yolo11n.pt` checkpoint at conversion time. Use a fresh directory. On Apple
Silicon the default export builds Core ML and TorchScript together. The explicit
`target="both"` setting also builds both.
Other hosts default to TorchScript for CUDA and CPU. A release needs both formats.

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export PYTHONPATH=src
weights=/tmp/foureyes_weights
models=runs/fourspeed/foureyes_models
python -m yolo_patch_forge.defense.foureyes_pkg.export "$weights/v13_fable.pt" \
  "$models/foureyes_v1" --model foureyes_v1 --yolo-weights "$weights/yolo11n.pt" --target both
python scripts/bench_foureyes.py inputs
python scripts/bench_foureyes.py prepare --model foureyes_v1
python scripts/bench_foureyes.py compare --model foureyes_v1
python scripts/bench_foureyes.py plans --model foureyes_v1
python scripts/bench_foureyes.py benchmark --model foureyes_v1
bash scripts/package_foureyes.sh foureyes_v1
```

The benchmark defaults to `/tmp/fourspeed-coco/val2017` and `/tmp/foureyes_weights`.
Override them with `--coco` and `--weights`. Use the same images for preparation and comparison.
Run each timing in a fresh process. Use `--precision mps` for the PyTorch baseline.
The benchmark folds the FPN on CPU because MPS lacks float64, then runs inference on MPS.
The packager writes `runs/fourspeed/foureyes_v1.zip` and `runs/fourspeed/foureyes.zip`.
The lightweight ResNet18 `foureyes_nano_v1` remains available for export.
