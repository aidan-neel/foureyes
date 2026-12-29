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

For `speedup`, use a three-channel Ultralytics object detector with a `Detect` or `v10Detect`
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

On CUDA, the runtime checks convolution weight layouts during warmup. If the
environment already provides NVIDIA's `cuda.bindings` and NVRTC, it also
compiles kernels in memory for resizing, fused bias plus SiLU, nearest-neighbor
upsampling, pooling, channel copies and class-score reduction. It checks all
65,536 FP16 input patterns at each SiLU vector width before selecting direct
evaluation. A mismatch keeps the lookup table. The spatial kernels require
aligned FP16 channels. Packed max pooling and class maxima require compute
capability 8.0 or later. Compatible feature-map sums run in storage order
and restore the expected layout before the next convolution.

For eligible 3×3 and 7×7 depthwise convolutions, each thread processes
four neighboring pixels with shared filter values. The kernel accumulates
in FP32 and rounds to FP16 before bias and optional SiLU. During warmup
each layer must match PyTorch on a separate test input and on its actual
activations. Any mismatch keeps the original convolution for that layer.
The graph optimizations compare every raw output against the original warmup
pass before capture. A mismatch disables the corresponding optimization.
Missing compiler support leaves the standard PyTorch operations available.
No compiler setup, new weights or cache conversion is required.

On Apple Silicon, the runtime compiles a Metal resize pass in memory when the
first eligible frame arrives. It writes directly to the Core ML input
surface. Accelerate handles native-size and 3× sampling, with a portable
fallback for other sizes when Metal is unavailable. Include a frame at your
target resolution in warmup before measuring steady-state latency.

For exact integer downscaling by a factor of three or more, the CUDA
resize kernel uploads the center pixel or four central pixels per block
in aligned words. With 640×640 input, the pinned host and GPU buffers each
use 3.52 MiB at 4K UHD and 0.88 MiB at 1080p. The CUDA fallback and Metal
can stage only the rows used for interpolation, using 7.91 MiB at 4K UHD.
The buffers are reused for subsequent frames of the same upload shape.

`yolovfast.YOLO` and `Detector` accept the same models and options as `speedup`.
Use one detector per thread. Pass `H x W x 3` uint8 arrays; results are `N x 6`
float32 `[x1, y1, x2, y2, score, class_id]` in original image coordinates.

```python
with speedup("custom.pt", imgsz=416, conf=0.25, iou=0.45) as det:
    for x1, y1, x2, y2, score, label in det.detect_bgr(frame):
        print(det.names[int(label)], score, x1, y1, x2, y2)
    det.benchmark()
```

## Sequences of images

Use `detect_many` for throughput when several frames are available together.
Pass a finite iterable of RGB arrays, or set `bgr=True` for OpenCV. The list
contains one independent detection array per image, in input order. Shapes
can change between frames. For a live feed, pass short chunks or keep using
`detect_rgb` and `detect_bgr` for the lowest time to the first result.

```python
with speedup("yolo26s.pt") as det:
    detections = det.detect_many(frames, bgr=True)
```

The inference batch size stays at one. All paths preserve the single-frame
thresholds, suppression and original image coordinates.

- CUDA overlaps frame transfers and decoding with graph replay. Without
  static candidate buffers it runs the single-frame path in order.
- Core ML prepares a second input surface while the model processes the
  first. Its extra surface and upload buffer live until the detector closes.
- CPU can run two frames concurrently with shared weights and separate
  inputs. This requires at least four available logical CPUs per configured
  PyTorch intra-op thread. The runtime leaves thread settings unchanged.

Use the detector from one caller at a time. Keep the model and its settings
fixed until the call finishes. A frame iterator may reuse a camera buffer
when advancing to the next frame.

## Raw PyTorch detectors on CUDA

Use `capture_cuda` when a model has its own head or decoder, including older
anchor-based YOLO variants. Supply an already loaded, stateless PyTorch module
in eval mode. Keep your existing preprocessing and postprocessing.

```python
from yolovfast import capture_cuda

# example and frame are preprocessed FP16 or FP32 CUDA tensors in BCHW order.
fast = capture_cuda(model.eval(), example)
predictions = fast(frame)
```

The module must accept a single BCHW tensor and return CUDA tensors
or nested lists, tuples or dictionaries of tensors. The operation sequence,
shapes and output structure must be fixed and CUDA Graph compatible. Keep
data-dependent filtering, CPU transfers and NMS outside the captured module.
The first replay must match the warmup output on the example. Raw capture
also supports grayscale inputs. Replay copies each input into an aligned
clone. For an offset view, compare outputs against the same aligned layout
because pointer alignment can change cuDNN algorithm selection.
The image-based `speedup` API expects RGB or BGR.

With CUDA bindings and NVRTC, capture can precompute evaluation statistics
for single-use BatchNorm2d layers. This works with eligible FP16 inputs in
either common layout and aligned, contiguous NCHW FP32 inputs. The kernels
preserve the original normalization precision and can apply an immediate
in-place SiLU or ReLU in the same pass. On large channels-last maps,
four spatial positions can share the same normalization parameters. For channels-last FP16 convolutions
followed by LeakyReLU with slope 0.1, the bias and activation can run together
while preserving the output before activation if another consumer needs it.
When only a 2×2 stride-two max pool reads the activation, a single kernel
can apply all three operations. On compute capability 8.0 or newer, the
first RGB convolution of some Tiny networks can also run inside this
kernel. A separate FP32 path can combine normalization, activation and
a private residual addition. These checks add capture time.
Each candidate must match PyTorch on both the example and a separate probe.
The model keeps its original weights, buffers and activation modules.

Capture can keep a private channels-last copy of eligible FP16 convolution
filters. It checks the convolution before activation on your example and
two generated inputs. A mismatch leaves that layer on its original path.
Contiguous NCHW activations use a tiled transpose that can also apply
normalization, activation and a private residual addition. Consecutive
packed convolutions can share a channels-last intermediate when its storage
has no other consumers. Exposed outputs keep their original layout. The
private copies stay alive with the graph, so budget extra GPU memory up
to the size of the eligible spatial filters. Some 1×1 filters need extra
storage for a padded copy with up to 31 more input and 63 more output channels.

On compute capability 8.6 with cuDNN 9.19.0 and benchmarking disabled,
selected batch-one FP16 3×3 layers can use a 3D convolution with a size-one
spatial dimension. This lets cuDNN select a different kernel without
resampling the image. Capture checks the output strides and FP16 bits
before normalization or bias on the example and two generated inputs.
If the checks fail, capture tries the previous 2D path. Other hardware
and cuDNN versions keep their existing dispatch.

On compute capability 8.0 or newer, eligible FP16 1×1 convolutions can
use Tensor Cores and apply normalization and activation in one pass. This
supports batch one, unit stride, aligned inputs in either layout and some
channels-last splits. Tiling also covers short spatial grids such as 20×20
with a partial final tile, wider projections on 40×40 maps and classification
maps with 49, 196 or 784 positions. Partial channel tiles can accommodate
uneven splits and prediction heads. Eligible NCHW projections with bias
round the convolution to FP16 before the addition. Narrow outputs with
fewer than four channels keep the native operation.
Capture checks the convolution bits before normalization
on the example and two generated inputs. A different reduction result keeps
the original convolution. The first use compiles these kernels in memory.

For contiguous FP32 feature maps, capture can use TF32 Tensor Cores for
eligible 1×1 convolutions on compute capability 8.0 or newer. It respects
the cuDNN TF32 setting and checks the convolution bits and output strides
against cuDNN on the example and two probes. A failed check keeps the
native convolution. Capture again after changing precision settings.
These probes can catch different reduction orders but cannot guarantee
identical results for every possible input.

When a 1×1 convolution is the only consumer of a channel concatenation,
it can read two to four inputs directly, including aligned channels-last
FP16 splits with different strides and contiguous FP32 planes.
For a two-input NCHW FP16 join, it can also read
the first input at its original resolution and apply the 2× nearest-neighbor
resize while loading the tile. Tensors returned by the model or read by
another operation keep their original storage and values.

If the only use of class probabilities is an immediate concatenation
with boxes, capture can write the PyTorch sigmoid result into the output
and copy just the box coordinates. A separate consumer of those scores
keeps the original operations.

Eligible FP16 3×3 RGB convolutions with stride two can load the input tile
once and write normalized activations in the layout the next layer uses.
For channels-last input and output, the implementation checks the
accumulation order against the original convolution. A stride-one,
16-channel RGB layer can also fuse a private 2×2 max pool.
For square NCHW inputs with side lengths divisible by 20, depthwise tiles
support 7×7 FP16 and 3×3 FP32 filters with unit stride, unit dilation and
same padding. The 3×3 path can also run in FP16 for bias-free filters with
normalization. Capture checks these convolutions against PyTorch before
selecting a kernel. The probes sample inputs and cannot prove equivalence
on all possible frames.

Contiguous NCHW tensors can use 2× nearest-neighbor upsampling in FP16
or FP32. When a two-input channel concatenation immediately consumes the
expanded tensor and no other operation needs it, capture can write directly
to the joined output. This also works with aligned channels-last inputs.
Eligible FP16 planes also support 2×2 average pooling with stride
one or two. On compatible GPUs, max pooling supports stride-two 2×2 and
padded 3×3 windows and stride-one padded 5×5 windows. For channels-last
FP16, max pooling supports 2×2 stride-two and padded 5×5, 9×9 and 13×13
stride-one windows. Unsupported layouts retain PyTorch operations.

Use the same CUDA stream, input shape, dtype and device for subsequent calls.
Keep weights and buffers fixed. Each call returns independent tensors by default.
Use `fast(frame, copy=False)` only if you finish reading the outputs before
the next call, which overwrites them. Release the callable to free its graph.

## Export directly

On Apple Silicon, direct export without a format suffix now creates a portable
directory with `model.mlmodelc` and `model.torch`. Use a new or empty directory.
Copy the whole directory to either machine and open it with `speedup(path)`.
CUDA requires a CUDA-enabled PyTorch installation. Other export hosts default
to TorchScript. The automatic per-device cache for `speedup("custom.pt")`
still builds only the local format.

```python
from yolovfast import export_weights, speedup

path = export_weights("yolo26s.pt", "portable", target="both")
with speedup(path) as detector:
    print(detector.backend)
```

The equivalent command is `python3 -m yolovfast.export yolo26s.pt --out portable --target both`.
To request a single format, use its explicit target or output suffix.

```python
import yolovfast

yolovfast.export_weights("yolo26s.pt", "yolo26s_ane.mlmodelc", target="coreml")
yolovfast.export_weights("yolo26s.pt", "yolo26s.torch", target="torch")
```

```sh
python3 -m yolovfast.export yolo26s.pt --out yolo26s.torch --target torch
python3 -m yolovfast.export yolo26s.pt --out yolo26s_ane.mlmodelc --target coreml
```
