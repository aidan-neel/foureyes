# yolovfast 1.9 benchmark

[See the v1.10 CUDA benchmark](YOLOVFAST_V1_10.md) for rounds 39–43, per-model setup costs and the longer comparisons.

Steady-state inference with `capture_cuda` ran faster on **87 of 87 pretrained models** on an RTX 3060. The median throughput gain over [v1.8](YOLOVFAST_V1_8.md) was **+20.60%**. A repeat with reversed capture order and reversed inputs measured **+20.66%**. All 81,024 tensors from 11,136 model and image pairs matched eager PyTorch and v1.8 exactly.

These are steady-state results for preprocessed tensors on the GPU, including independent output copies. The [87-model CSV](yolovfast_v19_measurements.csv) gives per-call times, graph timings for every round, setup costs and profiling data. The [supplemental CSV](yolovfast_v19_supplemental.csv) covers 12 initialized configurations and 24 more input layout tests.

## When to use this

Use the [raw tensor API](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/USAGE.md) when you already have a PyTorch model in evaluation mode and your own image preparation and decoder. Capture once and reuse it on a single CUDA stream with fixed weights, buffers and input shape.

```python
from yolovfast import capture_cuda

fast = capture_cuda(model.eval(), example)
predictions = fast(frame)
```

Each new capture pays for validation. The median additional capture time was **69.4 ms** and the median estimated break-even point was **75 calls**. For short jobs this setup can outweigh the savings.

The image API `speedup` uses a separate export path with normalization already folded into the detector. Its [end-to-end numbers](YOLOVFAST_V1_8.md#end-to-end-throughput) are separate from the raw results here. CPU and Apple Silicon support remain in the same package. The five new rounds target CUDA only.

## Throughput by model

FPS covers one image per invocation, including the device input copy, model forward and default output clones for captured calls. The last column estimates how many additional calls recover the extra setup time compared with v1.8. Measurements exclude CPU preprocessing, upload and any external decoding or NMS.

| Model | Side | Eager FPS | v1.8 FPS | v1.9 FPS | Gain | Repeat | Break-even calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s | 640 | 133.5 | 279.4 | 346.9 | +24.14% | +24.24% | 100 |
| YOLO11x | 640 | 53.3 | 55.9 | 64.8 | +15.89% | +15.84% | 45 |
| YOLO26s | 640 | 92.5 | 235.1 | 296.6 | +26.18% | +26.35% | 71 |
| YOLO26m | 640 | 87.9 | 116.8 | 142.1 | +21.70% | +21.77% | 51 |
| YOLOv1 Tiny | 448 | 1277.9 | 1605.1 | 1735.0 | +8.09% | +8.73% | 252 |
| YOLOv2 Tiny | 416 | 1393.1 | 1744.4 | 1903.6 | +9.13% | +9.28% | 215 |
| YOLOv3 Tiny | 416 | 1277.6 | 1604.6 | 1754.5 | +9.35% | +9.66% | 223 |
| YOLOv4 Tiny | 416 | 840.7 | 1411.7 | 1515.2 | +7.33% | +7.91% | 305 |
| YOLOv5n | 640 | 193.4 | 560.6 | 726.5 | +29.58% | +29.61% | 86 |
| YOLOv6n | 640 | 98.3 | 290.6 | 361.7 | +24.49% | +24.17% | 116 |
| YOLOv7 Tiny | 416 | 330.8 | 1045.2 | 1196.0 | +14.43% | +14.45% | 285 |
| YOLOv8n | 640 | 183.0 | 472.8 | 591.4 | +25.08% | +24.76% | 88 |
| YOLOv9t | 640 | 51.7 | 226.6 | 297.6 | +31.32% | +31.50% | 101 |
| YOLOv10n | 640 | 116.1 | 386.9 | 506.6 | +30.94% | +31.09% | 90 |
| YOLO12s | 640 | 87.6 | 203.1 | 244.9 | +20.60% | +20.66% | 91 |
| YOLOv13n | 640 | 66.0 | 258.2 | 321.2 | +24.40% | +24.60% | 121 |
| YOLOv13s | 640 | 63.5 | 145.4 | 171.0 | +17.58% | +17.65% | 85 |
| YOLOv13l | 640 | 37.3 | 49.0 | 55.8 | +13.84% | +13.94% | 62 |
| YOLOv13x | 640 | 27.4 | 29.6 | 33.5 | +13.08% | +13.03% | 43 |
| YOLO11n classification | 224 | 292.6 | 1786.3 | 2523.8 | +41.29% | +41.30% | 121 |
| YOLOE 11s segmentation | 640 | 118.1 | 125.8 | 141.4 | +12.35% | +12.43% | 105 |

## Coverage and variation

Each group gives every model equal weight. The range covers individual first-pass gains. Graph timings isolate replay and exclude input and output copies.

| Group | Models | Calls | Repeat | Graph | Call range |
|---|---:|---:|---:|---:|---:|
| All pretrained | 87 | +20.60% | +20.66% | +21.11% | +7.33% to +41.29% |
| Ultralytics detectors | 59 | +20.29% | +20.30% | +20.70% | +7.46% to +35.96% |
| Legacy models | 7 | +9.35% | +9.66% | +9.69% | +7.33% to +29.58% |
| iMoonLab YOLOv13 | 4 | +15.71% | +15.80% | +15.80% | +13.08% to +24.40% |
| Other heads and input variants | 17 | +28.32% | +28.29% | +29.23% | +12.35% to +41.29% |

### Ultralytics detectors

| Family | Models | Calls | Repeat | Graph | Call range |
|---|---:|---:|---:|---:|---:|
| YOLOv3u | 3 | +8.98% | +8.92% | +9.01% | +8.91% to +21.81% |
| YOLOv5u | 10 | +15.77% | +15.85% | +15.97% | +9.66% to +28.81% |
| YOLOv8 | 10 | +12.49% | +12.51% | +12.72% | +7.46% to +25.08% |
| YOLOv9 | 5 | +16.02% | +16.06% | +16.18% | +14.67% to +31.32% |
| YOLOv10 | 6 | +20.86% | +20.81% | +21.28% | +16.86% to +30.94% |
| YOLO11 | 5 | +21.49% | +21.44% | +21.68% | +15.89% to +31.83% |
| YOLO12 | 5 | +17.82% | +17.84% | +17.95% | +12.97% to +28.93% |
| YOLO26 | 15 | +21.99% | +22.06% | +22.32% | +15.83% to +35.96% |

YOLOv5u includes P6. YOLOv8 includes Open Images checkpoints. YOLO26 includes distillation and `objv1-150` variants. The latter have 365 classes. The five Tiny tests use PyTorch ports of the specific Darknet networks through their prediction layers, with BatchNorm folded in FP32 before both runs. These ports live in the benchmark harness. YOLOv5n and YOLOv6n use their upstream implementations.

### Task heads and inputs

| Task | Models | Calls | Repeat | Graph | Call range |
|---|---:|---:|---:|---:|---:|
| Pose | 3 | +28.32% | +28.29% | +29.02% | +23.60% to +28.37% |
| Segmentation | 3 | +28.20% | +28.24% | +29.67% | +23.02% to +30.76% |
| Oriented boxes | 3 | +31.82% | +31.90% | +32.81% | +26.64% to +35.85% |
| Classification | 3 | +41.16% | +41.20% | +42.20% | +38.83% to +41.29% |
| World | 2 | +14.92% | +14.89% | +15.21% | +13.85% to +15.99% |
| YOLOE segmentation | 2 | +12.46% | +12.46% | +12.95% | +12.35% to +12.57% |
| One input channel | 1 | +32.72% | +32.68% | +33.81% | +32.72% to +32.72% |

## Rounds 34–38

Step gains use the preceding graph on the same model. Cumulative gains use v1.8 on that row’s subset. The first three rows cover the same 80 FP16 models with BatchNorm. The final two rows cover different subsets. Adding the medians would overstate the benefit.

| Round | Change | Faster | Median step | Step range | Cumulative |
|---|---|---:|---:|---:|---:|
| 34 | Pack FP16 normalization statistics once | 80/80 | +9.21% | +2.33% to +22.63% | +9.21% |
| 35 | Apply in-place SiLU or ReLU in the same pass | 80/80 | +7.26% | +0.59% to +10.66% | +19.10% |
| 36 | Process up to eight aligned FP16 values per thread | 80/80 | +1.95% | +0.75% to +18.92% | +21.62% |
| 37 | Use four-wide FP32 normalization on eligible YOLOE layers | 2/2 | +12.91% | +12.76% to +13.06% | +12.89% |
| 38 | Combine bias and LeakyReLU on five Tiny networks | 5/5 | +9.65% | +7.75% to +14.81% | +9.42% |

The capture checks accepted **9,730 BatchNorm layers** and **101 bias and LeakyReLU pairs**. Each normalization candidate runs against the native layer on the example and a separate generated input. The FP16 implementation keeps the subtraction and multiplication order, performs the final multiply-add in FP32 and rounds back to FP16 before applying the activation. In-place activation preserves the original consumer behavior. The Tiny kernel writes both the biased convolution result and the activated result so a skip connection can read either.

The FP16 pilot compared six formulas across 99,123,200 values. Using `rsqrtf` matched every tested bit pattern. Computing one divided by `sqrtf` changed 11,547 values. Of 36 FP32 formulas tested, none matched every channels-last case. Those layers retain PyTorch. Shared or unsupported layers also retain the native path. The optional kernels compile in memory using CUDA bindings and NVRTC.

## Accuracy and regression checks

- **Raw outputs** matched in structure, tensor shape, dtype and value across all 56,526,801,920 values on the first pass. The test required finite eager values. The second comparison matched 6,960 model and image pairs. Another 640 checks covered the original unstaged prompts and YOLOv6 strides. Each stage matched v1.8 after every graph timing block, totaling 41,145 tensor comparisons.
- **Bundled YOLO11s** matched all 533,745 detections on 5,000 COCO val2017 images for v1.8 single calls and v1.9 single and grouped calls. COCO mAP50–95 was **45.922%**, AP50 was 62.581% and AP75 was 49.555%. The detector used confidence 0.001, IoU 0.7 and up to 300 detections. Evaluation used 100 detections. The overflow path ran on 3,484 images.
- **Visual check** on four animal images compared YOLO11s, YOLO26s, YOLO12s and YOLOv9e after the same external decoder with confidence 0.25 and IoU 0.45. All 33 boxes matched. With square resizing, YOLO11s and YOLO12s missed a second zebra in all three implementations.
- **Scope** includes representatives from YOLOv1 through YOLOv13 and YOLO26. The checks establish equality for these inputs and builds. Only the bundled YOLO11s image path has a full COCO score in this experiment. Other variants and devices need their own validation.

## Additional layouts and configurations

The original image conversion produces RGB tensors with strides `(3, 1, 1920, 3)` at 640×640. A different stride on the singleton batch dimension can change the kernel layout selected downstream. The [extra measurements](yolovfast_v19_supplemental.csv) compare v1.8 and v1.9 against eager execution separately for each layout. All 4,608 additional model and image pairs passed, as did 2,880 repeat comparisons.

| Test | Faster | Median | Faster on repeat | Repeat median | Call range |
|---|---:|---:|---:|---:|---:|
| Initialized configurations | 12/12 | +14.82% | 12/12 | +14.85% | +2.10% to +24.35% |
| Contiguous NCHW | 12/12 | +25.10% | 12/12 | +25.11% | +12.52% to +31.73% |
| Canonical channels-last | 11/12 | +21.61% | 12/12 | +21.62% | -0.07% to +37.04% |

The initialized tests cover five Ultralytics YOLOv6 sizes, YOLO26n P2 and P6, and five YOLOv8n P2, P6 and Ghost configurations. These use seed 42 and measure execution only. Both layout tests use the same 12 pretrained models. Their timings are separate from the main 87-model summary.

**One near tie.** Channels-last FP32 YOLOE 11s segmentation measured −0.070% on the first pass and +0.00045% on repeat. A longer comparison with four fresh capture pairs and 1,024 measured calls per version gave 9.6045 ms for v1.8 and 9.6067 ms for v1.9 (−0.023%). The individual runs ranged from −0.062% to +0.088%. Only two normalization layers qualified. Both graphs had 536 CUDA events. The data show no consistent improvement here and cannot rule out a small slowdown. All 1,088 additional comparisons matched.

## Setup and memory

After the CUDA modules were loaded, median repeat capture time rose from 70.7 to 141.7 ms. The median paired delta was +69.4 ms. For each model the break-even estimate divides that model’s extra capture time by the repeat saving per call, rounded up. Estimates ranged from 40 to 305 calls. Cold compilation and loading the weights can add time.

Packed statistics occupied a median 296.8 KiB on the 82 models with optimized BatchNorm. The largest allocation for statistics was 1.47 MiB. The median change in live PyTorch allocations during repeat capture was +298.0 KiB. This measure depends on allocator state and excludes driver reservations, peak workspace and the preloaded model.

## Remaining headroom

Across the 85 FP16 graphs, effective arithmetic throughput rose from a median 7.18 to 8.56 TFLOP/s. The [optimistic arithmetic estimate](YOLOVFAST_BENCHMARKS.md#remaining-headroom) uses 61.50 TFLOP/s and two operations per multiply-add in direct convolutions and matrix products. The graph columns are CUDA event times per replay.

| Model | Counted GFLOPs | Ideal FP16 ms | v1.8 ms | v1.9 ms | v1.9 TFLOP/s |
|---|---:|---:|---:|---:|---:|
| yolov1-tiny | 3.22 | 0.052 | 0.613 | 0.566 | 5.68 |
| yolov5n | 4.47 | 0.073 | 1.690 | 1.285 | 3.48 |
| yolo11s | 21.59 | 0.351 | 3.508 | 2.813 | 7.68 |
| yolo11x | 195.27 | 3.175 | 17.776 | 15.325 | 12.74 |
| yolov13x | 200.22 | 3.255 | 33.749 | 29.840 | 6.71 |
| yolo26s | 22.78 | 0.370 | 4.172 | 3.286 | 6.93 |
| yolo26m | 75.01 | 1.220 | 8.434 | 6.909 | 10.86 |

The estimate assumes full utilization at the maximum reported clock. It omits data movement, other operations and dependencies. Algorithms, accumulation precision, layout and available parallelism change the achievable rate. This experiment does **not** establish a theoretical speed limit.

A separate four-replay profile measured a median of 307 fewer CUDA events per model. Across models with optimized BatchNorm, median device time attributed to BatchNorm, SiLU and the new normalization kernels changed from 1345.2 to 517.2 µs. Across all 87 models, the median share of device time in kernels with convolution or matrix multiply names changed from 45.1% to 54.4%. Layout conversions between NCHW and NHWC still consumed a median 16.25% of profiled device time. These shares use kernel name matching and can miss operations. Profiled device time includes instrumentation overhead and excludes gaps.

## Measurement method

Linux ran on a Ryzen 5 5600 with an RTX 3060 12 GB, PyTorch 2.11.0+cu130 and Ultralytics 8.4.230. The harness resized 128 COCO val2017 images to each native test size, converted to RGB and divided by 255. Classification used 224×224 inputs. YOLOv1 Tiny used 448×448. The other Tiny ports used 416×416 and the remaining models used 640×640. Grayscale used the first channel. The two YOLOE models used FP32 for finite default zero-prompt outputs. World and YOLOE used fixed prompts. No model was retrained.

The first pass timed eager PyTorch and the two extracted packages in 12 blocks of eight calls after two warmup blocks. Eight more measured blocks used fresh captures in reverse order and the images in reverse order. Each arm synchronized before and after the block. The graph test used 12 blocks of four replays after one warmup block, with independent captures sharing the same model weights. Both tests rotated and reversed arm order. Throughput change is 100 × (old median time / new median time − 1). Across the captured wall timings, the largest relative interquartile range (Q3 / Q1 − 1) was 0.80%.

The Linux CPU suite passed 1,135 tests with 113 skips. Targeted checks passed 132 with 7 skips on CUDA and 43 with 96 skips on an Apple M2. The extracted package passed isolated smoke tests on CPU, CUDA and Core ML.

The `yolovfast-v1.9-benchmarks.zip` archive includes raw timing samples, kernel profiles, scripts, hashes and `REPRODUCE.md`. Run `python -I summarize.py` with NumPy in the extracted directory to validate the saved records and regenerate both CSV files. The benchmark archive SHA-256 is `3b4cccb73edfd4e988ded333557469b203832cba9420fc834684d22ec9c5699c`.

The package `yolovfast-v1.9.zip` grew by 3,505 bytes to 35,240,457 bytes. All eight bundled model files match v1.8 byte for byte. The package contains no custom native libraries. SHA-256 is `661f08b9d9381fbba61b00e1395de1a516811be7a0501bf9cf1d90b80a538bd8`.
