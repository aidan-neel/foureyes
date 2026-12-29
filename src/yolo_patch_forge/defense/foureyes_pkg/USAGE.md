# Foureyes (Apple Silicon + NVIDIA CUDA / CPU)

Choose `foureyes_v1.zip` for the flagship cascade or `foureyes_flash_v1.zip` for the
faster single model. Both archives ship FP16 weights for **both** Apple Silicon Core ML
(`.mlmodelc`) and NVIDIA CUDA / CPU TorchScript (`.ts`) with the YOLO evidence extractor
baked in. Unzip one archive next to your application and keep `foureyes/_models` intact.
Both archives extract to `foureyes/`, so use separate directories to try both.

- **Apple Silicon (macOS 15+, arm64):** Runs Core ML automatically via pure-Python `ctypes`
  and **NumPy only** (zero `torch`, `ultralytics`, `timm`, `cv2`, or `.dylib` files).
- **NVIDIA CUDA / CPU (Linux, Windows, x86_64):** Runs TorchScript automatically via
  **PyTorch + NumPy only** (FP16 autocast on CUDA, FP32 on CPU; zero `ultralytics`, `timm`,
  `cv2`, or `.so` files). Pass `Guard(backend="coreml" | "cuda" | "cpu")` to override auto.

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
containing `foureyes_meta.json`. Some macOS versions require CPU/GPU execution for Swin.
The runtime tries that configuration if Core ML rejects a model with all devices enabled.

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

Conversion requires the Forge source and its training dependencies, Xcode and coremltools.
Both models require the release checkpoint and the
original YOLO11n checkpoint at conversion time. Always export into a new directory.

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export PYTHONPATH=src
weights=/tmp/foureyes_weights
models=runs/fourspeed/foureyes_models
for model in foureyes_v1 foureyes_flash_v1; do
  checkpoint=v13_fable.pt
  if [ "$model" = foureyes_flash_v1 ]; then checkpoint=v13_opus.pt; fi
  python -m yolo_patch_forge.defense.foureyes_pkg.export "$weights/$checkpoint" \
    "$models/$model" --model "$model" --yolo-weights "$weights/yolo11n.pt"
  python scripts/bench_foureyes.py inputs
  python scripts/bench_foureyes.py prepare --model "$model"
  python scripts/bench_foureyes.py compare --model "$model"
  python scripts/bench_foureyes.py plans --model "$model"
  python scripts/bench_foureyes.py benchmark --model "$model"
  bash scripts/package_foureyes.sh "$model"
done
```

The benchmark defaults to `/tmp/fourspeed-coco/val2017` and `/tmp/foureyes_weights`.
Override them with `--coco` and `--weights`. Use the same images for preparation and comparison.
Run each timing in a fresh process. Use `--precision mps` for the PyTorch baseline.
The benchmark folds the FPN on CPU because MPS lacks float64, then runs inference on MPS.
The packager defaults to `foureyes_v1` and writes archives under `runs/fourspeed/`.
Only the two verified FP16 models above are packaged. The lightweight ResNet18
`foureyes_nano_v1` is available for export. For experimental `--compress w8` runs,
append `_w8` to the output directory name and use `--precision w8` for comparison.
