# yolovfast

Copy the entire folder into your project. Use arm64 Python on Apple Silicon
with macOS 15+ and NumPy (`python3 -m pip install numpy`). The bundled YOLO11s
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
go directly to the native engine. Strided inputs are packed automatically.
Results are independent N × 6 float32 arrays in original pixel coordinates.
Consume borrowed views (`copy=False`) before the next call. `YOLO` aliases `Detector`.

Benchmark with `python3 -c "from yolovfast import Detector; Detector().benchmark()"`.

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

If macOS blocks a downloaded copy, verify the source and SHA-256 first.
Only for a trusted copy, run `xattr -dr com.apple.quarantine yolovfast`
from the containing directory.
