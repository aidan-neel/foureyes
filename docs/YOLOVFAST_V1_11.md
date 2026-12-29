# yolovfast 1.11 benchmark

[See the v1.12 CUDA benchmark](YOLOVFAST_V1_12.md) for rounds 51–56 and per-model comparisons with this version.

Across 87 pretrained YOLO models on an RTX 3060, `capture_cuda` delivered **+5.15% median throughput** over [v1.10](YOLOVFAST_V1_10.md). With fresh captures and reversed input order, the median was **+5.10%**. Throughput improved on 87/87 models on the first pass and 87/87 on repeat. Median throughput was **2.07× eager PyTorch**.

**All checked outputs matched** on the main and supplemental suites. YOLO11s and YOLO26s also matched over all 5,000 COCO val2017 images. The [main CSV](yolovfast_v111_measurements.csv) gives timings for each model and round, plus setup costs and profiles. The [supplemental CSV](yolovfast_v111_supplemental.csv) covers another 36 tests.

These seven rounds target [raw CUDA inference](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/USAGE.md#raw-pytorch-detectors-on-cuda). Each call includes a copy of one preprocessed GPU input, the forward pass and independent copies of the outputs. It excludes host preprocessing, upload, external decoding and NMS. The separate [image API](YOLOVFAST_V1_8.md#end-to-end-throughput) still supports Apple Silicon, CPU and NVIDIA GPUs in the same package.

```python
from yolovfast import capture_cuda

fast = capture_cuda(model.eval(), example)
predictions = fast(frame)
```

Capture once for a static model with fixed weights, shape, dtype and CUDA stream. The optional kernels compile in memory using CUDA bindings and NVRTC.

## Throughput by model

| Model | Eager FPS | v1.10 FPS | v1.11 FPS | Gain | Repeat | GPU replay | Extra MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | 132.3 | 377.4 | 402.9 | +6.74% | +6.70% | +6.88% | -1.56 |
| YOLO11x | 53.3 | 69.9 | 73.5 | +5.19% | +5.26% | +5.20% | -0.08 |
| YOLO26s | 94.6 | 320.3 | 338.1 | +5.55% | +5.57% | +5.76% | -1.53 |
| YOLO26m | 87.5 | 152.1 | 160.9 | +5.75% | +5.85% | +5.82% | +0.00 |
| YOLOv1 Tiny | 1278.4 | 1740.1 | 1885.0 | +8.33% | +8.03% | +8.22% | +0.48 |
| YOLOv2 Tiny | 1394.3 | 1915.1 | 2050.2 | +7.05% | +7.03% | +7.24% | +0.00 |
| YOLOv3 Tiny | 1276.3 | 1764.9 | 1876.4 | +6.31% | +6.44% | +6.54% | +0.00 |
| YOLOv4 Tiny | 811.6 | 1530.1 | 1628.4 | +6.43% | +6.35% | +6.73% | +0.00 |
| YOLOv5n | 194.0 | 773.9 | 795.5 | +2.80% | +2.81% | +3.08% | +0.00 |
| YOLOv6n | 99.3 | 395.3 | 404.9 | +2.43% | +2.29% | +2.42% | +0.00 |
| YOLOv7 Tiny | 327.2 | 1203.1 | 1262.8 | +4.96% | +4.79% | +5.00% | +0.00 |
| YOLOv3-tinyu | 358.3 | 564.9 | 596.7 | +5.62% | +5.59% | +5.73% | +0.00 |
| YOLOv5nu | 160.5 | 651.5 | 681.9 | +4.67% | +4.67% | +4.89% | +0.00 |
| YOLOv8n | 180.8 | 659.8 | 699.6 | +6.03% | +6.13% | +6.25% | +0.00 |
| YOLOv9t | 52.4 | 314.9 | 320.5 | +1.80% | +1.89% | +1.88% | +0.00 |
| YOLOv10n | 113.4 | 542.1 | 569.9 | +5.12% | +5.31% | +5.45% | +0.00 |
| YOLO12s | 89.9 | 256.1 | 278.8 | +8.86% | +9.00% | +9.02% | -0.60 |
| YOLOv13n | 65.9 | 329.2 | 362.7 | +10.18% | +10.15% | +10.31% | +0.00 |
| YOLOv13s | 63.9 | 174.0 | 191.8 | +10.25% | +10.42% | +10.40% | +0.00 |
| YOLOv13l | 37.6 | 56.4 | 66.9 | +18.62% | +18.76% | +18.73% | +0.00 |
| YOLOv13x | 27.4 | 33.8 | 39.4 | +16.50% | +16.46% | +16.56% | +0.00 |
| YOLO11n classification | 287.9 | 2579.7 | 2597.0 | +0.67% | +0.67% | +0.62% | +0.00 |
| YOLOE 11s segmentation | 117.2 | 141.3 | 144.0 | +1.89% | +1.96% | +1.94% | +0.00 |
| YOLOE 26n segmentation | 87.2 | 205.7 | 212.0 | +3.06% | +3.20% | +3.18% | +0.00 |

All tests used batch size one. GPU replay excludes the input and output copies. Extra MiB is the change in live PyTorch allocations measured at repeat capture. Negative values indicate savings. Classification used 224×224 inputs, YOLOv1 Tiny used 448×448 and the other four Darknet Tiny models used 416×416. All remaining models used 640×640.

The five Darknet Tiny models use PyTorch ports through the prediction layers. Both versions use the same BatchNorm folding in FP32 before casting. YOLOv5n, YOLOv6n and iMoonLab YOLOv13 use upstream implementations. The suite covers representatives from YOLOv1 through YOLOv13 and YOLO26, including P6, Open Images, distilled and 365-class variants. Results can differ for other checkpoints, forks and hardware.

## Throughput by group

| Group | Models | Calls | Repeat | GPU replay | Call range |
| --- | ---: | ---: | ---: | ---: | ---: |
| All pretrained | 87 | +5.15% | +5.10% | +5.22% | +0.67% to +18.62% |
| Legacy models | 7 | +6.31% | +6.35% | +6.54% | +2.43% to +8.33% |
| Ultralytics detectors | 59 | +5.24% | +5.31% | +5.45% | +1.29% to +9.58% |
| iMoonLab YOLOv13 | 4 | +13.38% | +13.44% | +13.48% | +10.18% to +18.62% |
| Other heads and inputs | 17 | +2.51% | +2.54% | +2.76% | +0.67% to +6.35% |

Each model has equal weight. The following table breaks down the Ultralytics detectors and additional tasks. The seven legacy models and four YOLOv13 models appear individually above.

| Family or task | Models | Calls | Repeat | GPU replay | Call range |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv3u | 3 | +6.21% | +6.16% | +6.26% | +5.62% to +6.25% |
| YOLOv5u | 10 | +4.86% | +4.80% | +4.98% | +3.65% to +7.16% |
| YOLOv8 | 10 | +5.40% | +5.43% | +5.51% | +3.23% to +7.47% |
| YOLOv9 | 5 | +2.79% | +2.66% | +2.80% | +1.80% to +5.24% |
| YOLOv10 | 6 | +4.78% | +4.86% | +4.98% | +3.07% to +8.16% |
| YOLO11 | 5 | +6.35% | +6.38% | +6.41% | +2.51% to +6.74% |
| YOLO12 | 5 | +8.30% | +8.16% | +8.41% | +5.32% to +9.58% |
| YOLO26 | 15 | +5.43% | +5.31% | +5.62% | +1.29% to +6.01% |
| Pose | 3 | +2.14% | +2.45% | +2.33% | +1.16% to +5.15% |
| Segmentation | 3 | +2.51% | +2.54% | +2.76% | +2.03% to +5.00% |
| Oriented boxes | 3 | +2.46% | +2.86% | +2.63% | +1.56% to +5.67% |
| Classification | 3 | +0.70% | +0.67% | +0.68% | +0.67% to +2.78% |
| World | 2 | +6.07% | +5.97% | +6.20% | +5.79% to +6.35% |
| YOLOE segmentation | 2 | +2.48% | +2.58% | +2.56% | +1.89% to +3.06% |
| Grayscale | 1 | +2.92% | +2.65% | +3.01% | — |

## Rounds 44–50

The median step column compares GPU replay to the preceding round on models that used the change. Cumulative gains compare that same subset to v1.10. Since the subsets differ, the step medians cannot be added. Sites count the eligible operations in one forward pass across those models.

| Round | Change | Faster | Sites | Median step | Step range | Cumulative |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 44 | Tile FP16 7×7 depthwise filters in shared memory | 11/11 | 118 | +4.13% | +1.03% to +18.60% | +4.13% |
| 45 | Normalize and activate while converting outputs to NCHW | 80/80 | 3,389 | +2.13% | +0.03% to +5.01% | +2.39% |
| 46 | Normalize and activate while packing the next input | 71/76 | 443 | +1.44% | -0.07% to +3.34% | +4.06% |
| 47 | Keep private activations channels-last between convolutions | 76/76 | 1,193 | +0.87% | +0.02% to +2.30% | +5.37% |
| 48 | Skip unused preactivation writes in Tiny networks | 5/5 | 101 | +6.83% | +4.93% to +8.34% | +6.72% |
| 49 | Tile FP32 3×3 depthwise filters in shared memory | 2/2 | 21 | +1.71% | +1.22% to +2.20% | +1.70% |
| 50 | Normalize and activate inside the FP32 depthwise kernel | 2/2 | 21 | +0.85% | +0.74% to +0.96% | +2.56% |

**Depthwise convolution.** Threads share a 20×20 or 40×40 tile plus its border. Each thread computes two adjacent columns and either two or four rows in the original accumulation order. The fast path checks shape, stride, dilation, padding, filter layout, bias and agreement with PyTorch on the example and a random probe. A first attempt changed YOLO12 outputs with channels-last filters because the native path rounded before adding bias. Those filters stay on PyTorch. A separate experiment packing FP32 filters lost 6.06% and 4.81% on the two YOLOE inputs, so it was discarded.

**Fewer layout conversions.** Normalization can run on the planar side of an existing transpose, where adjacent pixels use the same statistics. If two consecutive packed convolutions can share a private intermediate, the runtime skips both conversions. This happened 14 times per YOLO11s forward and 17 times on YOLO26s. The count for round 45 includes sites subsequently combined in round 47.

**Preserving skip connections.** During tracing, the runtime checks the operation sequence and uses weak storage references to detect surviving consumers, including aliases. A surviving tensor keeps its original output and layout. For the Tiny ports, only an unused preactivation can be overwritten with the LeakyReLU result. Capture also compares the model outputs against the original warmup. These checks and the sample comparisons cannot prove equality for every future input.

## Additional layouts and configurations

| Test | Faster | Median | Faster on repeat | Repeat median | Call range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initialized configurations | 12/12 | +2.77% | 12/12 | +2.60% | +0.70% to +4.20% |
| Contiguous NCHW | 12/12 | +5.39% | 12/12 | +5.60% | +1.71% to +8.91% |
| Canonical channels-last | 10/12 | +0.06% | 8/12 | +0.03% | -0.10% to +4.43% |

The 12 initialized models use seed 42. They cover five Ultralytics YOLOv6 sizes, YOLO26n P2 and P6, and five YOLOv8n P2, P6 and Ghost configurations. These tests measure execution only. Two other tests use the same 12 trained models with explicit NCHW and channels-last inputs.

At 640×640 the standard RGB conversion gives strides `(3, 1, 1920, 3)`. Canonical channels-last uses `(1228800, 1, 1920, 3)`. Even the singleton batch stride can change which kernels run. Each layout uses its own eager reference. All 4,608 first-pass comparisons and 2,880 repeats matched. These tests are separate from the 87 pretrained results.

## Longer comparisons

A gain below 0.5% or a relative interquartile range above 5% on either captured wall comparison or a graph endpoint triggered a longer test. Each case used four fresh pairs with v1.10 captured first, second, second and first. Each version ran 768 measured calls and 64 warmups. The long-run gain compares the medians over 96 blocks per version. The last column counts the pairs that improved independently.

| Model and layout | First | Repeat | v1.10 ms | v1.11 ms | Long run | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO26n classification | +0.696% | +0.453% | 0.38825 | 0.38552 | +0.707% | 4/4 |
| YOLOv3-tinyu channels-last | +0.108% | +0.057% | 1.50589 | 1.50709 | -0.079% | 0/4 |
| YOLOv5nu channels-last | -0.095% | -0.015% | 1.28467 | 1.28519 | -0.040% | 2/4 |
| YOLOv8n channels-last | +0.064% | +0.000% | 1.37260 | 1.37292 | -0.023% | 2/4 |
| YOLOv9t channels-last | +0.044% | +0.040% | 2.46529 | 2.46499 | +0.012% | 2/4 |
| YOLOv10n channels-last | +0.138% | -0.122% | 1.73316 | 1.73367 | -0.030% | 2/4 |
| YOLO11s channels-last | -0.075% | +0.090% | 2.45984 | 2.45987 | -0.001% | 2/4 |
| YOLO11x channels-last | +0.011% | +0.051% | 13.60423 | 13.60405 | +0.001% | 2/4 |
| YOLO26s channels-last | +0.063% | -0.115% | 2.93382 | 2.93301 | +0.028% | 3/4 |
| YOLO26m channels-last | +0.030% | +0.019% | 6.18510 | 6.18470 | +0.006% | 2/4 |
| YOLO11n-pose channels-last | +0.075% | -0.217% | 1.62629 | 1.62632 | -0.002% | 2/4 |
| YOLOE 11s segmentation channels-last | +0.064% | +0.063% | 9.60899 | 9.60377 | +0.054% | 4/4 |

All 9,984 additional output comparisons matched. Timing differences were generally close to zero. YOLOv3-tinyu in channels-last format was slower in all four capture pairs. The difference between the overall medians was 1.2 µs per call.

The longer run confirmed a small gain for YOLO26n classification. On explicit channels-last inputs the 11 close cases ranged from −0.079% to +0.054%. YOLO12s improved 4.43% on the first pass and 4.45% on repeat with the 7×7 tiles.

For nine of the 12 channels-last inputs, a separate replay showed the same sequence of GPU event names and identical compiled code for the custom kernels used. YOLO11n pose used the same custom kernels and event count. Its event names differed on the first check and matched on a second replay. YOLO12s and YOLOE 11s segmentation used new depthwise kernels. The compiled code comparison uses SM86 text sections, and the event check does not compare runtime arguments.

### Individual steps

Every active step that was flat or slower on the first replay test received another comparison. These tests isolate two adjacent stages. Each pair uses two warmup blocks and 24 measured blocks of eight graph replays. The retest compares the medians across four independent capture pairs. The original results remain in the table for rounds 44–50.

| Model | Round | First step | Retest | Faster pairs | Final call gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO11n-pose | 46 | -0.072% | -0.033% | 2/4 | +2.14% |
| YOLO26n-pose | 46 | -0.016% | +0.016% | 3/4 | +1.16% |
| YOLO26n-obb | 46 | -0.007% | +0.067% | 3/4 | +1.56% |
| YOLO11n-grayscale | 46 | +0.000% | +0.182% | 3/4 | +2.92% |
| YOLOv13x | 46 | -0.063% | +0.011% | 3/4 | +16.50% |

All 520 step comparisons matched. The final column compares the complete v1.11 call against v1.10.

## Setup and memory

After compilation and warmup the median capture time changed from 150.9 ms to 169.4 ms. The median paired difference was +20.2 ms. For the 87 models with a faster repeat, the median estimated break-even point was 98 calls. The estimate divides additional setup time by repeat savings per call, rounding up. It excludes weight loading and cold compilation and is sensitive to small timing differences.

The median change in live allocations was +1 KiB, ranging from -2.28 MiB on YOLOv8m to +2.00 MiB on YOLO12m. The measurement excludes the preloaded input and model, peak workspace and driver reservations. It depends on allocator state. Release the captured callable to free the graph and its private buffers.

## Validation

- Across 11,136 model and image pairs, both versions agreed with eager PyTorch on nested structure, dtype, shape and all 56,526,801,920 finite values in 81,024 tensors. Repeat calls matched on 6,960 pairs. Another 640 checks restored upstream YOLOv6 strides and World or YOLOE prompts. Each of the seven stages matched v1.10 after every GPU timing block, totaling 57,603 tensor comparisons.
- On 5,000 COCO val2017 images, raw YOLO11s and YOLO26s matched both references across 85,000 tensors with 41,664,000,000 values. This includes the first 128 images.
- On the separate bundled YOLO11s image path, all 533,745 detections matched between v1.10 single calls and v1.11 single calls and groups of eight. COCO mAP50–95 was **45.922%**, AP50 was 62.581% and AP75 was 49.555%. Inference used confidence 0.001, IoU 0.7 and at most 300 detections. The evaluator used 100. The overflow path ran on 3,484 images.
- Visual inspection covered YOLO11s, YOLO26s, YOLO12s and YOLOv9e on four animal images using a shared external decoder at confidence 0.25 and IoU 0.45. All 33 boxes matched. With square resizing, YOLO11s and YOLO12s missed the second zebra in all three implementations.
- The Linux CPU suite passed 1,135 tests with 174 skips. The targeted suite passed 193 with 7 skips on CUDA and 43 with 157 skips on an Apple M2. Isolated smoke tests passed on CPU, CUDA and Core ML. The Mac exercised the Metal input path. These checks establish portability of the image API. The speed measurements here apply to CUDA.

## Remaining headroom

A separate profile measured four replays after three warmups. Pure layout conversion counts standalone transposes and cuDNN conversion kernels. Combined operations are counted separately. The categories rely on kernel names and may miss operations. Device times can include profiler overhead and omit gaps.

| Profile median | v1.10 | v1.11 |
| --- | ---: | ---: |
| CUDA events per replay | 427.00 | 369.00 |
| Standalone layout conversions (µs) | 369.82 | 207.60 |
| Standalone layout share (%) | 10.42 | 5.04 |
| Combined layout and normalization (µs) | 0.00 | 170.59 |
| Convolution and matrix multiply share (%) | 61.21 | 64.36 |

Eliminating every remaining standalone layout conversion at zero cost while holding all other profile durations fixed would yield a median 5.30% throughput gain. Larger improvements require other changes too.

Across 85 FP16 models, median effective throughput moved from 9.38 to 9.93 TFLOP/s. The [optimistic reference](YOLOVFAST_BENCHMARKS.md#remaining-headroom) is 61.50 TFLOP/s with FP16 accumulation at the maximum reported clock. It counts two operations per direct convolution or matrix multiply-add. The idealized time omits transfers, activation functions, pooling, dependencies and scheduling. Algorithms and accumulation precision can change the work and the achievable rate. These measurements do not establish a theoretical limit.

| Model | Counted GFLOPs | Ideal FP16 ms | v1.10 graph ms | v1.11 graph ms | Effective TFLOP/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv1 Tiny | 3.22 | 0.052 | 0.563 | 0.520 | 6.18 |
| YOLOv5n | 4.47 | 0.073 | 1.203 | 1.167 | 3.83 |
| YOLOv9t | 8.31 | 0.135 | 3.113 | 3.056 | 2.72 |
| YOLO11s | 21.59 | 0.351 | 2.582 | 2.415 | 8.94 |
| YOLO11x | 195.27 | 3.175 | 14.200 | 13.498 | 14.47 |
| YOLO26s | 22.78 | 0.370 | 3.023 | 2.859 | 7.97 |
| YOLO26m | 75.01 | 1.220 | 6.454 | 6.099 | 12.30 |
| YOLOv13x | 200.22 | 3.255 | 29.533 | 25.337 | 7.90 |

## Reproduction

Measurements used Linux, a Ryzen 5 5600, an RTX 3060 12 GB, PyTorch 2.11.0+cu130 and Ultralytics 8.4.230. The suite takes the first 128 COCO val2017 JPEGs in filename order, resizes to a square and converts to RGB in [0, 1]. Grayscale takes the first channel. YOLOE uses FP32 for finite default zero-prompt results. Other models use FP16. No weights or thresholds were changed.

The first pass timed eager PyTorch and both extracted packages for 12 blocks of eight calls after two warmup blocks. Repeat used eight measured blocks after two warmups, reversing capture and image order. Each arm synchronized before and after its block. All eight outputs stayed live through the block. CUDA events timed 12 blocks of four graph replays after one warmup block. Both experiments rotated and reversed arm order. Gains are 100 × (old median time / new median time − 1). The maximum relative interquartile range, 100 × (Q3 / Q1 − 1), on the main captured wall timings was 0.68%.

The `yolovfast-v1.11-benchmarks.zip` archive includes samples, profiles, exploratory results, scripts, hashes and `REPRODUCE.md`. With NumPy installed, run `python -I summarize.py` in the extracted directory to check the records and regenerate both CSVs. Its SHA-256 is `50b543f9b42a783dbd14dc0055ad4884de4e6c74fe65251f47ba6cedcbb9094b`.

The `yolovfast-v1.11.zip` package grew by 3,818 bytes to 35,246,920 bytes. All eight bundled model files match v1.10 byte for byte. The package ships without custom native libraries. Its SHA-256 is `815971cffca3615e0e1f6ef304ba9ec0ed3cbf5f9c4b3a347268ecea42827fcf`.
