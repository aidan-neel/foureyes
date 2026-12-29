# yolovfast

Drop-in YOLO detection for **Apple Silicon (Core ML)**, **NVIDIA CUDA** and
**CPU**. The package ships no custom native libraries.

```python
from yolovfast import speedup

det = speedup("yolo26s.pt")
boxes = det(rgb)
```

You can also pass a live Ultralytics detector. Conversion works on a copy so your
original model is never modified.

```python
from ultralytics import YOLO
from yolovfast import speedup

det = speedup(YOLO("yolo11s.pt"))
```

Copy the extracted `yolovfast` folder into your project.

## Supported models

Use a three-channel Ultralytics object detector with a `Detect` or `v10Detect`
head. Tested families include YOLOv3u, v5u (including P6), v8, v9, v10, 11,
12 and 26. YOLOv6 was tested with initialized configurations only. Older
anchor-based implementations, segmentation, pose, classification and
oriented boxes are outside this API.

- **Apple Silicon (macOS 15+, arm64):** Uses Core ML + CoreVideo + Accelerate via
  pure-Python `ctypes`. Pre-compiled `.mlmodelc` bundles and cached `.pt` models
  need **only NumPy** (zero `torch`, `ultralytics`, or `.dylib` files).
- **NVIDIA CUDA / CPU (Linux, Windows, x86_64):** Uses fused FP16 TorchScript +
  `torch.cuda.CUDAGraph` on CUDA (or FP32 on CPU). Pre-compiled `.torch` bundles
  and cached `.pt` models need **only PyTorch and NumPy** (zero `ultralytics` or
  `.so` files).
- `speedup()` and `speedup("yolo11s")` use the bundled YOLO11s for the current
  platform. Pass `backend="coreml" | "cuda" | "cpu"` to override auto-selection.
- Pass a local `.pt`, an Ultralytics YOLO instance, or a PyTorch detection module
  to compile once into `~/.cache/yolovfast` (override with `cache_dir` or
  `YOLOVFAST_CACHE_DIR`). Cache keys hash weights, backend target, and options.
- Bare names check bundled models, then `<name>.pt` in the current directory.
  `yolovfast` never downloads weights from the network.
- For the first conversion, install PyTorch and Ultralytics, plus coremltools
  on Apple Silicon. Only load trusted models and compiled bundles.

The default resize preserves the two integer rounding steps used in v1.2.
CUDA graphs transfer up to 128 candidate rows in one pass. If more qualify,
the detector gathers all qualifying rows from the same inference. Older
PyTorch builds can use dynamic filtering, and `fast=False` disables graph capture.

On CUDA, v1.4 checks convolution weight layouts during warmup. If the
environment already provides NVIDIA's `cuda.bindings` and NVRTC, it also
compiles two small kernels in memory for resizing and fused bias plus SiLU.
The graph optimizations compare every raw output against the original warmup
pass before capture. A mismatch disables the corresponding optimization.
Missing compiler support leaves the standard PyTorch operations available.
No compiler setup, new weights or cache conversion is required.

On Apple Silicon, v1.4 compiles a Metal resize pass in memory when the
first eligible frame arrives. It writes directly to the Core ML input
surface. Accelerate handles native-size and 3× sampling, with a portable
fallback for other sizes when Metal is unavailable. Include a frame at your
target resolution in warmup before measuring steady-state latency.

`yolovfast.YOLO` and `Detector` accept the same models and options as `speedup`.
Use one detector per thread. Pass `H x W x 3` uint8 arrays; results are `N x 6`
float32 `[x1, y1, x2, y2, score, class_id]` in original image coordinates.

```python
with speedup("custom.pt", imgsz=416, conf=0.25, iou=0.45) as det:
    for x1, y1, x2, y2, score, label in det.detect_bgr(frame):
        print(det.names[int(label)], score, x1, y1, x2, y2)
    det.benchmark()
```

## Export directly

```python
import yolovfast

yolovfast.export_weights("yolo26s.pt", "yolo26s_ane.mlmodelc", target="coreml")
yolovfast.export_weights("yolo26s.pt", "yolo26s.torch", target="torch")
```

```sh
python3 -m yolovfast.export yolo26s.pt --out yolo26s.torch --target torch
python3 -m yolovfast.export yolo26s.pt --out yolo26s_ane.mlmodelc --target coreml
```
