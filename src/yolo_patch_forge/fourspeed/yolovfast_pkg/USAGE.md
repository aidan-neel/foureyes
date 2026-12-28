# yolovfast

Copy the entire folder into your project. Use arm64 Python on Apple Silicon
with macOS 15+ and NumPy. The bundled YOLO11s
uses Core ML automatic placement optimized for the Neural Engine.

```python
from yolovfast import Detector, COCO_NAMES  # or from vendor.yolovfast import ...

with Detector(conf=0.25, iou=0.45, max_det=300) as det:
    boxes = det(rgb_u8)
    for x1, y1, x2, y2, score, cls in boxes:
        print(COCO_NAMES[int(cls)], score, x1, y1, x2, y2)
    view = det.detect_bgr(opencv_frame, copy=False)
```

Use one detector per thread. Pass H × W × 3 uint8 arrays. Packed RGB and BGR
use Apple system frameworks through ctypes. Strided inputs are packed automatically.
Results are independent N × 6 float32 arrays in original pixel coordinates.
Consume borrowed views (`copy=False`) before the next call. `YOLO` aliases `Detector`.

Benchmark with `python3 -c "from yolovfast import Detector; Detector().benchmark()"`.

The default resize follows R8 arm64 OpenCV rounding. Set `exact_resize=False`
to use vImage scaling instead. This can change scores and coordinates.
The benchmark returns median stage times in milliseconds under `stage_p50_ms`.
Core ML uses persistent output buffers by default. The default `fast=True`
requests FastPrediction and infrequent reshaping, and `backings=False` lets
Core ML allocate outputs. Use R9 models with six heads and three logit maxima.

## Optional export

Use a separate environment with Xcode selected. Tested with Python 3.12,
NumPy 2.3.5, torch 2.11.0, ultralytics 8.4.230 and coremltools 9.0.
Only load trusted YOLO11s detection checkpoints with exactly 80 classes.
Use your own labels if the training order differs from COCO.

```sh
python3 -m yolovfast.export my_weights.pt --out custom.mlmodelc
```

Pass `Detector(model_path="custom.mlmodelc")` or export directly to
`yolovfast/_models/yolo11s_ane.mlmodelc` to replace the default.
In Python, `from yolovfast import export_weights` and call
`export_weights("my_weights.pt")` to compile beside the checkpoint.
