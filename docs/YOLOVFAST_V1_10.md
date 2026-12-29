# yolovfast 1.10 benchmark

[See the v1.11 CUDA benchmark](YOLOVFAST_V1_11.md) for rounds 44–50 and per-model comparisons with this version.

On an RTX 3060, `capture_cuda` delivered **+7.29% median throughput** over [v1.9](YOLOVFAST_V1_9.md) across 87 pretrained models. The repeat with reversed capture and input order measured **+7.27%**. All 87 models had a positive measured gain on both passes. Compared with eager PyTorch, the median throughput ratio was **1.97×**. The [longer comparisons](#longer-comparisons) cover all close or noisy results.

**No output mismatches** appeared against eager PyTorch or v1.9 on the 128-image suite. YOLO11s and YOLO26s also matched on the full 5,000-image COCO validation set. The [main CSV](yolovfast_v110_measurements.csv) gives every model’s timing, graph stages, memory, capture time and profile. The [supplemental CSV](yolovfast_v110_supplemental.csv) covers 36 extra cases.

## What the numbers mean

Each call receives one preprocessed tensor on the GPU. The timing includes the device input copy, model forward and independent output copies. It excludes host preprocessing, upload, external decoding and NMS. The separate `speedup` image API uses exported models and has its own [end-to-end results](YOLOVFAST_V1_8.md#end-to-end-throughput). These five rounds optimize raw CUDA inference. The same package supports the CPU and Apple Silicon image paths.

Use the [raw API](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/USAGE.md#raw-pytorch-detectors-on-cuda) with a fixed CUDA model, input shape, dtype and stream. The optional kernels use CUDA bindings and NVRTC. Capture once and reuse the result.

```python
from yolovfast import capture_cuda

fast = capture_cuda(model.eval(), example)
predictions = fast(frame)
```

**Cost of capture.** The median additional setup time was 36.7 ms. The median increase in live PyTorch allocations was 8.91 MiB. The largest was **227.08 MiB on YOLOv5x6u**. Per-model break-even estimates use the extra setup time divided by the saving per call on repeat, rounded up. They are sensitive to noise when gains are small.

## Throughput by model

All rows use batch size one. Extra MiB measures the change in live allocations during repeat capture. Values under 0.005 MiB round to zero. The CSV includes exact byte counts.

| Model | Eager FPS | v1.9 FPS | v1.10 FPS | Gain | Repeat | Extra MiB | Break-even calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | 129.4 | 347.5 | 377.3 | +8.59% | +8.50% | 8.86 | 141 |
| YOLO11x | 53.3 | 64.8 | 69.9 | +7.96% | +7.88% | 63.92 | 89 |
| YOLO26s | 93.1 | 296.3 | 319.8 | +7.90% | +8.12% | 8.68 | 145 |
| YOLO26m | 87.9 | 142.0 | 151.9 | +6.97% | +6.93% | 25.20 | 138 |
| YOLOv1 Tiny | 1277.7 | 1735.6 | 1741.9 | +0.36% | +0.26% | 0.48 | 3,286 |
| YOLOv2 Tiny | 1389.4 | 1900.3 | 1906.7 | +0.34% | +0.11% | 0.00 | 8,911 |
| YOLOv3 Tiny | 1273.2 | 1751.3 | 1752.6 | +0.07% | +0.47% | 0.00 | 2,197 |
| YOLOv4 Tiny | 830.0 | 1514.0 | 1518.9 | +0.32% | +0.84% | 0.00 | 1,284 |
| YOLOv5n | 192.4 | 728.2 | 782.2 | +7.41% | +6.97% | 2.06 | 198 |
| YOLOv6n | 98.3 | 361.5 | 394.8 | +9.20% | +9.14% | 8.21 | 129 |
| YOLOv7 Tiny | 327.1 | 1193.4 | 1193.8 | +0.03% | +0.57% | 0.00 | 1,495 |
| YOLOv3-tinyu | 358.8 | 455.1 | 565.7 | +24.31% | +24.25% | 23.22 | 61 |
| YOLOv5nu | 158.8 | 598.6 | 651.1 | +8.76% | +8.64% | 3.71 | 188 |
| YOLOv8n | 179.8 | 592.1 | 659.7 | +11.41% | +11.52% | 4.54 | 178 |
| YOLOv9t | 52.2 | 296.9 | 314.8 | +6.03% | +6.12% | 1.85 | 179 |
| YOLOv10n | 114.9 | 506.2 | 545.3 | +7.72% | +7.79% | 2.75 | 186 |
| YOLO12s | 89.6 | 245.0 | 256.0 | +4.49% | +4.48% | 6.99 | 186 |
| YOLOv13n | 65.2 | 321.0 | 328.0 | +2.20% | +2.19% | 1.06 | 384 |
| YOLOv13s | 63.6 | 170.8 | 173.9 | +1.81% | +1.89% | 1.48 | 160 |
| YOLOv13l | 37.1 | 55.6 | 56.2 | +1.13% | +1.26% | 6.12 | 158 |
| YOLOv13x | 27.4 | 33.4 | 33.8 | +1.19% | +1.15% | 12.50 | 72 |
| YOLO11n classification | 292.2 | 2517.6 | 2575.4 | +2.29% | +2.55% | 0.36 | 516 |
| YOLOE 11s segmentation | 118.7 | 141.7 | 141.8 | +0.09% | +0.18% | 0.00 | 1,791 |

Classification used 224×224. YOLOv1 Tiny used 448×448. The other four Darknet Tiny models used 416×416. All remaining models, including Ultralytics `yolov3-tinyu`, used 640×640.

## Throughput by group

Each model has equal weight. Calls, repeat and graph are median throughput changes. The range is for first-pass calls. The graph test measures only GPU replay. It excludes the device input copy and the output clones.

| Group | Models | Calls | Repeat | Graph | Call range |
| --- | ---: | ---: | ---: | ---: | ---: |
| All pretrained | 87 | +7.29% | +7.27% | +7.44% | +0.03% to +24.31% |
| Ultralytics detectors | 59 | +7.61% | +7.45% | +7.71% | +0.51% to +24.31% |
| Legacy models | 7 | +0.34% | +0.57% | +0.52% | +0.03% to +9.20% |
| iMoonLab YOLOv13 | 4 | +1.50% | +1.58% | +1.48% | +1.13% to +2.20% |
| Other heads and inputs | 17 | +7.23% | +7.33% | +7.51% | +0.09% to +11.70% |

### Ultralytics detectors and additional tasks

| Family or task | Models | Calls | Repeat | Graph | Call range |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv3u | 3 | +15.39% | +15.44% | +15.46% | +15.27% to +24.31% |
| YOLOv5u | 10 | +10.26% | +10.22% | +10.40% | +7.61% to +14.69% |
| YOLOv8 | 10 | +10.45% | +10.45% | +10.59% | +4.76% to +12.28% |
| YOLOv9 | 5 | +12.54% | +12.47% | +12.74% | +6.03% to +14.96% |
| YOLOv10 | 6 | +5.55% | +5.56% | +5.66% | +0.51% to +7.72% |
| YOLO11 | 5 | +7.96% | +7.88% | +8.06% | +7.34% to +8.59% |
| YOLO12 | 5 | +4.49% | +4.48% | +4.59% | +4.15% to +4.73% |
| YOLO26 | 15 | +7.15% | +7.15% | +7.33% | +5.88% to +8.01% |
| Pose | 3 | +7.06% | +6.86% | +7.23% | +4.90% to +9.56% |
| Segmentation | 3 | +7.47% | +7.56% | +7.84% | +6.52% to +9.83% |
| Oriented boxes | 3 | +8.51% | +8.50% | +8.81% | +7.23% to +11.70% |
| Classification | 3 | +2.47% | +2.55% | +2.49% | +2.29% to +4.25% |
| World | 2 | +10.68% | +10.64% | +10.88% | +10.17% to +11.19% |
| YOLOE segmentation | 2 | +0.16% | +0.16% | +0.14% | +0.09% to +0.23% |
| Grayscale | 1 | +8.68% | +8.82% | +9.12% | — |

These measurements include P6, Open Images, distillation and 365-class `objv1-150` variants. The five Darknet Tiny models use PyTorch ports through the prediction layers with BatchNorm folded in FP32 before casting for both versions. YOLOv5n, YOLOv6n and YOLOv13 use upstream implementations. The tests cover representatives from YOLOv1 through YOLOv13 and YOLO26. Other checkpoints, forks or devices can behave differently.

## Rounds 39–43

Each row covers only models that used the new optimization. The step compares with the preceding graph. The cumulative column compares the same subset against v1.9. The subsets differ, so the step medians cannot be added.

| Round | Change | Faster | Median step | Step range | Cumulative |
| ---: | --- | ---: | ---: | ---: | ---: |
| 39 | Cache verified spatial filters and transpose 64×64 tiles | 80/80 | +6.53% | +0.04% to +17.58% | +6.53% |
| 40 | Split 5×5 max pooling into horizontal and vertical passes | 66/66 | +0.59% | +0.09% to +1.47% | +7.38% |
| 41 | Duplicate pixels and rows in one pass for 2× upsampling | 78/78 | +0.42% | +0.04% to +0.77% | +7.55% |
| 42 | Specialize 2×2 averages and stride-two max pooling | 10/10 | +3.66% | +0.20% to +8.27% | +6.78% |
| 43 | Process eight FP16 values per thread for bias and LeakyReLU | 5/5 | +0.32% | +0.11% to +0.59% | +0.18% |

**Filter layout accounted for the largest gain.** Across 80 models, capture kept 3,389 private channels-last copies of eligible FP16 weights. The original parameters stay in place. With contiguous NCHW inputs, the tiled kernel transposes the data in each direction to restore the original layout before the next layer.

Changing layout can change cuDNN’s accumulation order. An unrestricted pilot changed some output bits in 9 of 88 YOLO11s convolutions and 104 of 228 on YOLOv9t. Capture checks the preactivation bits and strides against PyTorch for the example and two generated inputs. Layers that fail keep their original implementation. The packed path targets single-use, ungrouped, bias-free spatial filters. In a 15-case pilot, packing eligible spatial filters gained 6.36% at the median. Including 1×1 filters unconditionally lost 2.14%.

**Spatial operations** use aligned contiguous planes. The max kernels preserve the first maximum on a tie and the last NaN in scan order. Average pooling starts at positive zero and accumulates in FP32. The upsampling kernel duplicates FP16 or FP32 pixels and rows with one read of each input vector. The five Tiny ports use a wider bias and LeakyReLU kernel for aligned feature maps with at least 131,072 elements. It retains both the biased and activated outputs.

## Additional layouts and configurations

The main RGB conversion yields strides `(3, 1, 1920, 3)` at 640×640. Even a different stride on the singleton batch dimension can change kernel selection downstream. Each layout below uses its own eager reference. These measurements are separate from the 87-model summary.

| Test | Faster | Median | Faster on repeat | Repeat median | Call range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initialized configurations | 12/12 | +7.90% | 12/12 | +7.89% | +3.75% to +15.20% |
| Contiguous NCHW | 12/12 | +7.89% | 12/12 | +7.98% | +0.12% to +24.68% |
| Canonical channels-last | 12/12 | +4.19% | 12/12 | +4.25% | +0.01% to +13.17% |

The initialized models use seed 42 and cover five Ultralytics YOLOv6 sizes, YOLO26n P2 and P6, and five YOLOv8n P2, P6 and Ghost configurations. They measure execution only. The two layout tests use the same 12 pretrained models with contiguous NCHW and canonical channels-last inputs. All 4,608 first-pass and 2,880 repeat comparisons matched.

## Longer comparisons

A gain below 0.5% or a relative interquartile range above 5% on either captured wall comparison or the old and new graph endpoints triggered a retest. Each case used four fresh capture pairs with v1.9 captured first, second, second and first. Each version ran 768 measured calls plus 64 warmup calls. The long-run gain compares medians over 96 blocks per version. The last column counts pairs that improved independently.

| Model and layout | First | Repeat | v1.9 ms | v1.10 ms | Long run | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv1 Tiny | +0.364% | +0.259% | 0.57593 | 0.57469 | +0.216% | 4/4 |
| YOLOv2 Tiny | +0.337% | +0.111% | 0.52557 | 0.52406 | +0.290% | 4/4 |
| YOLOv3 Tiny | +0.074% | +0.467% | 0.57081 | 0.56990 | +0.160% | 4/4 |
| YOLOv4 Tiny | +0.322% | +0.840% | 0.66135 | 0.65748 | +0.589% | 4/4 |
| YOLOv7 Tiny | +0.028% | +0.572% | 0.83762 | 0.83451 | +0.372% | 4/4 |
| YOLOE 11s segmentation | +0.091% | +0.183% | 7.08294 | 7.07434 | +0.121% | 4/4 |
| YOLOE 26n segmentation | +0.228% | +0.136% | 4.88505 | 4.87909 | +0.122% | 4/4 |
| YOLOE 11s segmentation NCHW | +0.116% | +0.201% | 6.99626 | 6.98627 | +0.143% | 4/4 |
| YOLOE 11s segmentation channels-last | +0.013% | +0.021% | 9.60336 | 9.60198 | +0.014% | 3/4 |

All 7,488 longer comparisons matched. The five Darknet Tiny models and both YOLOE models showed small gains in every main-suite capture pair. The channels-last YOLOE 11s result is effectively a tie. It measured −0.004% on the first build’s first pass and +0.035% in its longer run. The final build measured +0.014% in the longer run, with one of four pairs slower. The timings cannot rule out small slowdowns on other runs.

## Setup and memory

After compilation and warmup, median capture time changed from 128.7 to 170.4 ms. The median estimated break-even point was 145 calls across all 87 models and 138 calls across the 80 models outside the longer retests. Cold compilation and weight loading can add time.

Private filter copies cost a median 13.06 MiB on the 80 models that used them, peaking at 222.58 MiB on YOLOv5x6u. Total live allocations can also change with intermediate tensors and allocator state. The allocation measurements exclude the preloaded model and input, peak workspace and driver reservations. Release the captured callable to free its graph and private buffers.

## Validation

- For 11,136 model and image pairs, the two packages matched eager PyTorch on nested structure, dtype, shape and all 56,526,801,920 finite values in 81,024 tensors. The repeat matched on 6,960 pairs. Another 640 checks restored the original model attributes for YOLOv6 strides and World or YOLOE prompts. All five stages matched v1.9 after each graph timing block, totaling 41,145 tensor comparisons.
- On all 5,000 COCO val2017 images, raw YOLO11s and YOLO26s matched both references across 85,000 tensors containing 41,664,000,000 values. This check includes the first 128 images. It tests raw outputs before any external decoder.
- On the separate bundled YOLO11s image path, all 533,745 detections matched across v1.9 single calls and v1.10 single calls and groups of eight. COCO mAP50–95 was **45.922%**, AP50 was 62.581% and AP75 was 49.555%. Inference used confidence 0.001, IoU 0.7 and a maximum of 300 detections. The evaluator used 100. The overflow path ran on 3,484 images.
- Visual inspection compared YOLO11s, YOLO26s, YOLO12s and YOLOv9e on four animal images after the same external decoder at confidence 0.25 and IoU 0.45. All 33 boxes matched. With square resizing, YOLO11s and YOLO12s missed the second zebra in all three implementations.
- The Linux CPU suite passed 1,135 tests with 141 skips. Targeted tests passed 160 with 7 skips on CUDA and 43 with 124 skips on an Apple M2. Isolated smoke tests passed on CPU, CUDA and Core ML. The pooling checks matched PyTorch bit patterns across 24 cases covering boundary shapes, signed zeros, infinities and NaNs. Three additional tests checked 9,616 output values including all-negative-zero windows and tiny negative sums that round to negative zero.

## Remaining headroom

A separate profile timed four replays after three warmups. Layout time includes the new tiled transpose. The kernel categories use name matches and may miss operations. Device durations include profiler overhead and omit gaps. Both versions now count PyTorch depthwise convolution and cuDNN kernels named `scudnn` in the convolution category.

| Profile median | v1.9 | v1.10 |
| --- | ---: | ---: |
| CUDA events per replay | 473.00 | 427.00 |
| Layout conversions (µs) | 645.05 | 368.74 |
| Layout share (%) | 16.26 | 10.41 |
| Pooling (µs) | 45.05 | 13.39 |
| Upsampling (µs) | 37.72 | 16.69 |
| Convolution and matrix multiply share (%) | 56.70 | 61.24 |

Across 85 FP16 models, median effective throughput rose from 8.57 to 9.41 TFLOP/s. The [optimistic hardware reference](YOLOVFAST_BENCHMARKS.md#remaining-headroom) uses 61.50 TFLOP/s at the maximum reported clock and counts two operations per direct convolution or matrix multiply-add. The ideal times omit transfers, activation functions, pooling, dependencies and scheduling. Algorithms and accumulation precision can change both the work and the achievable rate.

| Model | Counted GFLOPs | Ideal FP16 ms | v1.9 graph ms | v1.10 graph ms | Effective TFLOP/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv1 Tiny | 3.22 | 0.052 | 0.564 | 0.563 | 5.71 |
| YOLOv5n | 4.47 | 0.073 | 1.285 | 1.196 | 3.74 |
| YOLOv9t | 8.31 | 0.135 | 3.309 | 3.116 | 2.67 |
| YOLO11s | 21.59 | 0.351 | 2.808 | 2.580 | 8.37 |
| YOLO11x | 195.27 | 3.175 | 15.334 | 14.191 | 13.76 |
| YOLO26s | 22.78 | 0.370 | 3.280 | 3.028 | 7.52 |
| YOLO26m | 75.01 | 1.220 | 6.909 | 6.455 | 11.62 |
| YOLOv13x | 200.22 | 3.255 | 29.896 | 29.548 | 6.78 |

If all measured layout conversion time vanished and every other duration stayed fixed, the median profile would support another 11.62% in throughput. This estimate varies by model. The five Tiny models spent no measured time on layout conversion. YOLOv13x spent 2.07% there and 16.38% in a single family of PyTorch depthwise convolution kernels. The ideal arithmetic times do not establish an attainable end-to-end latency or prove a theoretical limit.

## Reproduction

The measurements used Linux, a Ryzen 5 5600, an RTX 3060 12 GB, PyTorch 2.11.0+cu130 and Ultralytics 8.4.230. Inputs were the first 128 COCO val2017 JPEGs in filename order, resized to a square and converted to RGB in [0, 1]. Grayscale used the first channel. YOLOE used FP32 for finite default zero-prompt results. Other models used FP16. The weights and thresholds were unchanged.

Each first pass timed eager PyTorch and the two extracted packages for 12 blocks of eight calls after two warmup blocks. The repeat used eight measured blocks after two warmups, with fresh captures and reversed input order. Each arm synchronized before and after the block. Outputs stayed live through the block. CUDA events timed 12 blocks of four graph replays after one warmup block. Both experiments rotated and reversed arm order. Gains are 100 × (old median time / new median time − 1). The largest relative interquartile range (100 × (Q3 / Q1 − 1)) across captured main-suite wall times was 0.80%.

An extra test found that averaging four negative zeros produced negative zero instead of PyTorch’s positive zero. Initializing the accumulator with positive zero fixed both average kernels. Comparing compiled SM86 instructions before and after the correction showed identical code for the other 28 kernels. We reran the nine affected pretrained models (YOLOv9 and YOLOv13), all 36 supplemental cases and the bundled detector check. Other measurements, including the two full raw comparisons, use the unchanged paths from the first build.

The `yolovfast-v1.10-benchmarks.zip` archive includes timing samples, profiles, pilot results, scripts, hashes and `REPRODUCE.md`. With NumPy installed, run `python -I summarize.py` in the extracted directory to check the records and rebuild both CSVs. Its SHA-256 is `c358c46a3c8071e887242712ec3deda2d29f97a5845d5c50fcb3574e741e0d53`.

The `yolovfast-v1.10.zip` package grew by 2,645 bytes to 35,243,102 bytes. All eight bundled model files match v1.9 byte for byte. The package ships without custom native libraries. Its SHA-256 is `730ed9dc9ab90a2f2b2324e82c6f72310c7919a5d36dfd5de579a9d5e67f05f4`.
