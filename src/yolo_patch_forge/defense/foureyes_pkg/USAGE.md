# Foureyes on Apple Silicon

Unzip the archive next to your application. Keep the `foureyes/_models` directory intact.
Use macOS 15 or later, Python 3.12 and NumPy 2. The archive includes the FP16 v13 Fable
cascade with its YOLO evidence extractor. Scanning works offline.

```python
import numpy as np
from foureyes import Guard

rgb = np.full((480, 640, 3), 114, np.uint8)
with Guard() as guard:
    result = guard(rgb)
    print(result.flagged, result.score, result.stage, result.boxes)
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
Use the release checkpoint for the requested tier. The v13 exports also require the
original YOLO11n checkpoint at conversion time. Always export into a new directory.

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export PYTHONPATH=src
weights=/tmp/foureyes_weights
models=runs/fourspeed/foureyes_models
python -m yolo_patch_forge.defense.foureyes_pkg.export "$weights/v13_fable.pt" \
  "$models/v13_fable_fp16" --yolo-weights "$weights/yolo11n.pt" --compress fp16
python scripts/bench_foureyes.py inputs
python scripts/bench_foureyes.py prepare --tier v13_fable
python scripts/bench_foureyes.py compare --tier v13_fable --precision fp16
python scripts/bench_foureyes.py plans --tier v13_fable --precision fp16
python scripts/bench_foureyes.py benchmark --tier v13_fable --precision fp16
bash scripts/package_foureyes.sh
```

The benchmark defaults to `/tmp/fourspeed-coco/val2017` and `/tmp/foureyes_weights`.
Override them with `--coco` and `--weights`. Use the same images for preparation and comparison.
Run each timing in a fresh process. Use `--precision mps` for the PyTorch baseline.
The benchmark folds the FPN on CPU because MPS lacks float64, then runs inference on MPS.
The `--compress w8` export is experimental. The packager accepts only the verified FP16
flagship. v8 Fable includes a zoom function but keeps refinement off per the frozen catalog.
