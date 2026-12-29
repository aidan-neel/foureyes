# yolovfast

```python
from yolovfast import speedup

det = speedup("yolo26s.pt")
boxes = det(rgb)
```

You can also pass a live Ultralytics detector. Conversion works on a copy.

```python
from ultralytics import YOLO
from yolovfast import speedup

det = speedup(YOLO("yolo11s.pt"))
```

Copy the extracted `yolovfast` folder into your project. Use arm64 Python on
Apple Silicon with macOS 15+ and NumPy. For a first conversion, install
PyTorch, Ultralytics and coremltools. Only load trusted local checkpoints.

- `speedup()` and `speedup("yolo11s")` use the bundled YOLO11s.
- A bare name checks bundled `<name>_ane.mlmodelc`, then `<name>.mlmodelc`,
  then `<name>.pt` in the current directory. yolovfast never downloads weights.
- Pass a local `.pt`, an Ultralytics YOLO instance or its PyTorch detection
  module to compile once. Cache keys include weights and conversion settings.
  Set `cache_dir` or `YOLOVFAST_CACHE_DIR` to override `~/.cache/yolovfast`.
- A yolovfast `.mlmodelc` directory or a cached `.pt` needs only NumPy.
  A compiled bundle keeps its input size. An explicit mismatch raises
  `ValueError`. Keep `yolovfast_meta.json` with the model.

`yolovfast.YOLO` and `Detector` accept the same models and options as
`speedup`. Use one detector per thread. Pass H × W × 3 uint8 pixels.
Results are N × 6 float32 arrays in original image coordinates.

```python
with speedup("custom.pt", imgsz=416, conf=0.25, iou=0.45) as det:
    for x1, y1, x2, y2, score, label in det.detect_bgr(frame):
        print(det.names[int(label)], score, x1, y1, x2, y2)
    det.benchmark()
```

`det(rgb)` calls `detect_rgb`. Both color paths accept strided arrays.
Consume `copy=False` views before the next call. `max_det` defaults to the
smaller of 300 and the anchor count. NMS-free heads ignore `iou`.
`fast=False` and `backings=False` disable specialization and output reuse.
`exact_resize=False` switches from R8 rounding to vImage scaling.

## Export a portable bundle

```sh
python3 -m yolovfast.export custom.pt --imgsz 416 --out custom.mlmodelc
```

Or call `yolovfast.export_weights(model, "custom.mlmodelc")`. Without an
output path the bundle goes beside the checkpoint. Supply a path for an
in-memory model with no checkpoint. New exports default to 640 pixels
square. Choose a size divisible by every stride. Use `tanh_modules="auto"`,
a tuple of layer indices or `()` for native SiLU. Override branch selection
with `end2end=True` or `False` (`--end2end` or `--no-end2end`).

The exporter supports standard Ultralytics `Detect` heads, including custom
classes. Pose, segmentation, oriented boxes and general Core ML exports
use different output formats. Legacy R9 bundles infer labels and head mode
from tensor shapes. Re-export for custom labels.
