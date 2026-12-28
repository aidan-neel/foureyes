# yolovfast

Copy the entire folder into your project. Inference needs arm64 Python on
Apple Silicon, macOS 15+ and NumPy. The package uses ctypes to call Apple
system frameworks. It includes a compiled YOLO11s model by default.

```python
from yolovfast import Detector  # or from vendor.yolovfast import Detector

with Detector(conf=0.25, iou=0.45, max_det=300) as det:
    for x1, y1, x2, y2, score, cls in det(rgb_u8):
        print(det.names[int(cls)], score, x1, y1, x2, y2)
    view = det.detect_bgr(opencv_frame, copy=False)

with Detector("yolo26s_ane.mlmodelc") as det:
    print(det.imgsz, det.nc, det.end2end, det.meta["strides"])
    boxes = det(rgb_u8)
```

Use one detector per thread. Pass H × W × 3 uint8 arrays. Strided inputs
are packed automatically. Results are independent N × 6 float32 arrays in
original pixel coordinates. Consume borrowed views (`copy=False`) before the
next call. `YOLO` aliases `Detector`. The default limit is the smaller of
300 and the model's anchor count. Explicit limits must be between 1 and that
anchor count. NMS-free models ignore `iou` and can return several classes
for one anchor. Equal scores use stable anchor and class ordering.

Benchmark with `python3 -c "from yolovfast import Detector; Detector().benchmark()"`.
The benchmark reports mean throughput, p50 and p95 latency and median stage
times in milliseconds. Core ML uses persistent output buffers and requests
FastPrediction and infrequent reshaping by default. Set `backings=False`
or `fast=False` to disable those features. Set `exact_resize=False` to use
vImage scaling in place of the default R8 arm64 OpenCV rounding. This can
change scores and coordinates.

## Export a checkpoint

Use a separate environment with Xcode selected. Tested with Python 3.12,
NumPy 2.3.5, torch 2.11.0, ultralytics 8.4.230 and coremltools 9.0.
Only load trusted local checkpoints. Use the standard Ultralytics `Detect`
head from YOLOv8, YOLO11, YOLO12 or YOLO26, including custom class counts.
Segmentation, pose and oriented boxes require different decoders.

```python
import yolovfast

path = yolovfast.export_weights("yolo26s.pt", "yolo26s_ane.mlmodelc")
with yolovfast.Detector(path) as detector:
    print(detector.names)
```

```sh
python3 -m yolovfast.export yolo26s.pt --out yolo26s_ane.mlmodelc
python3 -m yolovfast.export custom.pt --imgsz 416 --out custom.mlmodelc
```

Each export fixes one square input size (default 640) divisible by every
detection stride, typically 32. Omitting the output path compiles beside
the checkpoint. The exporter checks the rewritten FP32 heads and runs a
compiled FP16 prediction before replacing an existing model.

- `tanh_modules="auto"` selects the stem, attention and top-down neck blocks.
  Pass `tanh_modules=()` for native SiLU or a sequence such as `(0, 10)`
  for specific layers. The CLI equivalents are an empty `--tanh-modules`
  and `--tanh-modules 0 10`.
- For older dual-head YOLO26 checkpoints the exporter honors the model
  YAML's end-to-end setting when the serialized head lacks an explicit
  selection. Use `end2end=True` (`--end2end`) for one-to-one inference or
  `end2end=False` (`--no-end2end`) for the one-to-many branch with NMS.
  Select the same branch before fusing a PyTorch reference model.

For the measured M2 bundles at 640, use native SiLU for YOLO11x,
`tanh_modules=(0, 10)` for YOLO26m, and the automatic setting for
YOLO11s and YOLO26s. Recheck accuracy on your own data for custom weights.

Keep `yolovfast_meta.json` inside each compiled directory. The runtime checks
the metadata against the Core ML tensor constraints. Legacy R9 bundles use
the constraints alone, with COCO names for 80 classes, numeric labels
otherwise and NMS-free decoding inferred from four box channels. Re-export
for custom labels or a different head mode. Ordinary Ultralytics Core ML
exports do not expose the required raw boxes, logits and score gates.

From the repository root, place the default model at
`runs/fourspeed/models/yolo11s_ane.mlmodelc` and run
`bash scripts/package_yolovfast.sh`. Append additional compiled directories
as arguments to include them under `yolovfast/_models/`. The archive is
written to `runs/fourspeed/yolovfast.zip`.
