# yolovfast 1.12 benchmark

See the [v1.13 benchmark](YOLOVFAST_V1_13.md) for rounds 57–62 and the repeat comparisons across all 87 models.

Across 87 pretrained YOLO models, `capture_cuda` on an RTX 3060 delivered **3.98% higher median throughput** over [v1.11](YOLOVFAST_V1_11.md). Fresh captures with reversed image order gave **+4.04%**. Throughput increased for 87/87 on the first pass and 86/87 on repeat. Median speed was **2.24× eager PyTorch**.

All checked outputs matched, including YOLO11s and YOLO26s on all 5,000 COCO val2017 images. The [87-model CSV](yolovfast_v112_measurements.csv) includes every step, setup cost and profile. The [supplemental CSV](yolovfast_v112_supplemental.csv) covers 36 additional cases.

These six rounds target [raw PyTorch on CUDA](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/USAGE.md#raw-pytorch-detectors-on-cuda). Throughput includes the GPU input copy, forward pass and independent copies of output tensors. Host preprocessing, upload, external decoding and NMS are outside the timer. The same package supports the [image API](YOLOVFAST_V1_8.md#end-to-end-throughput) on Apple Silicon, CPU and CUDA.

```python
from yolovfast import capture_cuda

fast = capture_cuda(model.eval(), example)
predictions = fast(frame)
```

Capture once with fixed weights, shape, dtype and CUDA stream. CUDA bindings and NVRTC enable optional kernels compiled in memory. The new Tensor Core path requires compute capability 8.0 or newer.

## Throughput by model

| Model | Eager FPS | v1.11 FPS | v1.12 FPS | Gain | Repeat | GPU replay | Extra MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | 130.5 | 402.5 | 436.3 | +8.39% | +8.31% | +8.63% | -0.22 |
| YOLO11x | 53.4 | 73.6 | 78.2 | +6.29% | +6.29% | +6.31% | +0.22 |
| YOLO26s | 94.4 | 338.1 | 368.4 | +8.94% | +9.14% | +9.25% | +0.00 |
| YOLO26m | 86.5 | 160.7 | 175.0 | +8.87% | +8.79% | +9.08% | -2.15 |
| YOLOv5n | 190.7 | 798.6 | 834.2 | +4.46% | +4.39% | +4.77% | +0.00 |
| YOLOv6n | 97.8 | 403.1 | 421.7 | +4.62% | +4.60% | +4.70% | +0.00 |
| YOLOv1 Tiny | 1274.0 | 1869.7 | 2153.4 | +15.17% | +15.10% | +15.53% | +0.48 |
| YOLOv2 Tiny | 1392.9 | 2041.6 | 2324.5 | +13.86% | +13.89% | +14.37% | +0.00 |
| YOLOv3 Tiny | 1271.6 | 1871.9 | 2100.4 | +12.21% | +11.85% | +12.67% | +0.00 |
| YOLOv4 Tiny | 816.3 | 1622.1 | 1626.0 | +0.24% | +0.04% | +0.30% | +0.00 |
| YOLOv7 Tiny | 326.0 | 1257.6 | 1263.5 | +0.46% | +0.46% | +0.49% | +0.00 |
| YOLOv3-tinyu | 359.0 | 597.2 | 597.8 | +0.11% | -0.01% | +0.10% | +0.00 |
| YOLOv5nu | 160.1 | 679.8 | 705.5 | +3.78% | +3.86% | +3.92% | +0.00 |
| YOLOv8n | 180.3 | 700.4 | 728.3 | +3.98% | +4.04% | +4.22% | +0.00 |
| YOLOv9t | 51.1 | 321.9 | 327.1 | +1.61% | +1.91% | +1.76% | +0.00 |
| YOLOv10n | 115.0 | 575.3 | 597.9 | +3.91% | +3.91% | +4.18% | +0.00 |
| YOLO12s | 89.3 | 278.9 | 300.8 | +7.83% | +7.92% | +8.01% | -0.22 |
| YOLOv13n | 63.7 | 361.7 | 378.8 | +4.71% | +4.76% | +4.82% | +0.00 |
| YOLOv13s | 63.6 | 192.5 | 205.7 | +6.84% | +6.79% | +6.84% | +0.00 |
| YOLOv13l | 37.0 | 66.9 | 70.7 | +5.70% | +5.79% | +5.73% | +0.00 |
| YOLOv13x | 27.5 | 39.4 | 41.3 | +4.73% | +4.70% | +4.77% | +0.00 |
| YOLO11n classification | 289.6 | 2578.2 | 2584.8 | +0.25% | +0.08% | +0.34% | +0.00 |
| YOLOE 11s segmentation | 118.5 | 144.3 | 145.5 | +0.81% | +0.90% | +0.89% | +0.00 |
| YOLOE 26n segmentation | 87.5 | 211.6 | 212.9 | +0.60% | +0.48% | +0.59% | +0.00 |

Each call handles one image. GPU replay excludes input and output copies. Extra MiB is the change in live PyTorch allocations at repeat capture. Classification inputs are 224×224, YOLOv1 Tiny uses 448×448, the four other Darknet Tiny models use 416×416 and the remaining models use 640×640.

The suite covers representatives of YOLOv1 through v13 and YOLO26. Five Darknet Tiny ports return pre-decoding PyTorch tensors, with the same normalization folding in FP32 on both sides. YOLOv5n, YOLOv6n and iMoonLab YOLOv13 use their upstream implementations. Other checkpoints, forks and hardware may behave differently.

## Throughput by group

| Cohort | Models | Call gain | Repeat | GPU replay | Call range |
| --- | ---: | ---: | ---: | ---: | ---: |
| All pretrained | 87 | +3.98% | +4.04% | +4.18% | +0.02% to +15.17% |
| Legacy models | 7 | +4.62% | +4.60% | +4.77% | +0.24% to +15.17% |
| Ultralytics detectors | 59 | +4.17% | +4.29% | +4.41% | +0.02% to +9.34% |
| iMoonLab YOLOv13 | 4 | +5.21% | +5.27% | +5.27% | +4.71% to +6.84% |
| Other heads and inputs | 17 | +3.54% | +3.61% | +3.70% | +0.20% to +5.24% |

Each model contributes one value to each median. The following breakdown covers Ultralytics detectors and additional tasks. The seven legacy and four YOLOv13 models appear individually above.

| Family or task | Models | Call gain | Repeat | GPU replay | Call range |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv3u | 3 | +0.05% | +0.09% | +0.08% | +0.02% to +0.11% |
| YOLOv5u | 10 | +3.41% | +3.33% | +3.51% | +1.60% to +5.69% |
| YOLOv8 | 10 | +2.78% | +2.75% | +2.96% | +0.23% to +4.86% |
| YOLOv9 | 5 | +4.56% | +4.53% | +4.66% | +1.61% to +8.05% |
| YOLOv10 | 6 | +4.46% | +4.44% | +4.64% | +2.28% to +7.29% |
| YOLO11 | 5 | +8.39% | +8.31% | +8.63% | +3.84% to +9.34% |
| YOLO12 | 5 | +6.66% | +6.73% | +6.75% | +3.79% to +8.08% |
| YOLO26 | 15 | +7.96% | +7.88% | +8.30% | +3.20% to +8.96% |
| Pose | 3 | +3.65% | +3.64% | +3.77% | +3.38% to +3.83% |
| Segmentation | 3 | +3.65% | +3.61% | +3.79% | +3.49% to +3.67% |
| Oriented boxes | 3 | +4.54% | +4.46% | +4.65% | +3.91% to +5.24% |
| Classification | 3 | +0.25% | +0.08% | +0.28% | +0.20% to +0.31% |
| World | 2 | +3.41% | +3.42% | +3.54% | +3.28% to +3.54% |
| YOLOE segmentation | 2 | +0.70% | +0.69% | +0.74% | +0.60% to +0.81% |
| Grayscale | 1 | +4.18% | +4.17% | +4.18% | — |

## Rounds 51–56

| Round and change | Active models | Faster | Median step | Step range | Cumulative |
| --- | ---: | ---: | ---: | ---: | ---: |
| 51 · Fuse NCHW 1×1 convolutions with normalization and activation on Tensor Cores | 79 | 77 | +3.44% | -0.10% to +6.76% | +3.40% |
| 52 · Write private projections directly in the next convolution’s packed layout | 44 | 44 | +1.05% | +0.11% to +2.86% | +3.48% |
| 53 · Read channels-last projections, including aligned channel splits | 4 | 4 | +0.23% | +0.09% to +0.24% | +3.48% |
| 54 · Load eight FP16 channels at once for stride-two max pooling | 5 | 5 | +0.12% | +0.11% to +0.35% | +3.56% |
| 55 · Write 2× nearest-neighbor upsampling directly into concatenation | 77 | 76 | +0.51% | -0.05% to +1.15% | +4.02% |
| 56 · Fuse private bias, LeakyReLU and stride-two max pooling | 4 | 4 | +12.96% | +0.22% to +15.02% | +4.18% |

Step gains compare adjacent GPU graphs for models that used that optimization. Active counts come from kernel events, with the final fused pooling calls included in round 54. Cumulative gains compare all 87 graphs against v1.11 each time. Small changes in inactive graphs reflect timing variation. Median percentages do not add.

Round 53 also had a dedicated pilot on 12 canonical channels-last inputs. Its median step gain was +3.56%. The main RGB inputs have a singleton batch stride of three. In the main sweep, all four YOLOv13 models used channels-last projections. Although both formats can represent the same pixels, PyTorch may choose different internal layouts.

The tile search tried 14 configurations across three input and output layouts. Of 815 shape and tile trials, 54 differed from the reference on at least one probe. The runtime checks the convolution result before normalization and activation on the real example and two generated inputs, falling back on any bit difference. It preserves the FP16 rounding boundaries and accumulates products in FP32. Intermediate layouts and skipped writes require private storage. Additional consumers keep the original values.

## Additional layouts and configurations

| Test | Cases | Faster | Call gain | Repeat | Call range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initialized configurations | 12 | 9 | +2.69% | +2.60% | -0.06% to +4.14% |
| Contiguous NCHW | 12 | 12 | +3.99% | +4.15% | +0.07% to +9.12% |
| Canonical channels-last | 12 | 12 | +3.90% | +3.94% | +0.42% to +9.96% |

These cases are separate from the 87-model suite. The 12 initialized architectures cover YOLOv6 sizes, P2, P6 and Ghost variants using random weights. The other 24 cases use 12 trained models, each checked against its own eager output with the same layout.

## Longer comparisons

Any case with a wall or endpoint graph gain below 0.5%, or a relative interquartile range above 5% on a captured endpoint, received a longer wall comparison. Each of the 18 retests used four fresh capture pairs and 96 timed blocks per version with 832 output comparisons. The original numbers stay in the tables above. Longer runs were faster on 17 of 18 cases.

| Model | Input | First | Repeat | Longer run |
| --- | ---: | ---: | ---: | ---: |
| YOLOv4 Tiny | main | +0.236% | +0.044% | +0.219% |
| YOLOv7 Tiny | main | +0.463% | +0.460% | +0.401% |
| YOLOv8n classification | main | +0.310% | +0.135% | +0.246% |
| YOLO11n classification | main | +0.253% | +0.075% | +0.247% |
| YOLO26n classification | main | +0.202% | +0.058% | +0.306% |
| YOLOE 26n segmentation | main | +0.596% | +0.479% | +0.519% |
| YOLOv3-tinyu | main | +0.111% | -0.013% | +0.049% |
| YOLOv3-sppu | main | +0.018% | +0.086% | +0.079% |
| YOLOv3u | main | +0.046% | +0.089% | +0.076% |
| YOLOv8x | main | +0.230% | +0.216% | +0.252% |
| YOLOv8x-oiv7 | main | +0.241% | +0.220% | +0.205% |
| YOLOv6n | initialized | +0.157% | -0.026% | -0.008% |
| YOLOv6s | initialized | -0.035% | +0.065% | +0.038% |
| YOLOv6l | initialized | +0.000% | +0.026% | +0.021% |
| YOLOv6m | initialized | -0.057% | +0.092% | +0.009% |
| YOLOv6x | initialized | -0.004% | +0.024% | +0.002% |
| YOLOv3-tinyu | nchw | +0.070% | +0.017% | +0.061% |
| YOLOv3-tinyu | channels_last | +0.420% | +0.184% | +0.321% |

The 11 pretrained main cases all measured faster in the longer run. YOLOv3-tinyu changed sign between passes and was effectively flat. The only negative longer result was −0.008% on a randomly initialized YOLOv6n. It used one new pointwise kernel and dropped from 255 to 254 GPU events. The initialized YOLOv6x kept the same ordered event names and custom kernel machine code. These small timing differences leave uncertainty about the direction of the change.

Every active step with a nonpositive first measurement also received a separate comparison of the adjacent graphs. Each retest used four fresh capture pairs and 96 timed blocks of eight replays per graph. A negative value means that step measured slower.

| Model | Round | First step | Longer step | Final vs v1.11 |
| --- | ---: | ---: | ---: | ---: |
| YOLO26n segmentation | 55 | -0.05% | +0.28% | +3.37% |
| YOLOv8x | 51 | -0.10% | -0.13% | +0.25% |
| YOLOv8x-oiv7 | 51 | -0.06% | -0.10% | +0.26% |

Round 51 alone remained slower on both YOLOv8x variants in the longer comparison. The complete package improved their wall throughput by 0.25% and 0.21% in the longer runs. The measurements support only a small gain on these two models.

## Setup and memory

For YOLO11s, median first capture in four fresh processes per package took 895 ms on v1.11 and 953 ms on v1.12. The first capture includes in-process kernel compilation after three eager calls. The second capture in the same processes took 113 and 119 ms. System caches stayed in place.

With CUDA kernels already compiled, median capture time changed from 151.0 ms to 176.3 ms. The median paired change was +26.7 ms. For the 86 models with faster repeat calls, the median estimated break-even point was 186 calls. This estimate divides extra setup by the measured savings per call and rounds up. It excludes weight loading and first-use compilation.

Live PyTorch allocations changed by a median of +1.0 KiB, ranging from -2.15 MiB on YOLO26m to +3.22 MiB on YOLO12l. The estimate excludes the preloaded input and model, workspace peaks and driver reservations. Allocator state can affect these measurements.

## Validation

- The main sweep checked 11,136 model and image pairs against eager PyTorch and v1.11. Nested structure, dtype, shape and all 56,526,801,920 finite values in 81,024 tensors matched. Repeat calls matched on 6,960 pairs. Another 640 checks restored upstream YOLOv6 strides or World and YOLOE prompts. All six stages matched v1.11 after each timing block, totaling 49,374 tensor comparisons.
- The 36 supplemental cases matched across 4,608 eager comparisons and 2,880 repeat calls. These checks use fixed prompts and preprocessed inputs. They do not establish equality for arbitrary models or inputs.
- On all 5,000 COCO val2017 images, raw YOLO11s and YOLO26s matched both references across 85,000 tensors with 41,664,000,000 values. This includes the first 128 images.
- On the separate bundled YOLO11s image path, all 533,745 detections matched between v1.11 single calls and v1.12 single calls and groups of eight. COCO mAP50–95 was **45.922%**, AP50 was 62.581% and AP75 was 49.555%. Inference used confidence 0.001, IoU 0.7 and up to 300 detections. Evaluation used 100. The overflow path ran on 3,484 images.
- Visual inspection covered YOLO11s, YOLO26s, YOLO12s and YOLOv9e on four animal images. With the same external decoder at confidence 0.25 and IoU 0.45, all 33 boxes matched. With square resizing, YOLO11s and YOLO12s missed the second zebra in all three implementations.
- The Linux CPU suite passed 1,135 tests with 219 skips. The targeted FourSpeed and yolovfast suite passed 238 with 7 skips on CUDA and 43 with 202 skips on the Mac. The extracted ZIP passed isolated smoke tests on CPU, CUDA and Core ML with Metal preprocessing. Offline NVRTC compilation passed for 12 targets including 11 with Tensor Core kernels. Only the RTX 3060 was timed here.

## Remaining headroom

Separate profiler runs recorded four graph replays per version after three warmups. Event names group kernel work approximately. Fused kernels can include several operations, and profiling can change durations.

| Profile median | v1.11 | v1.12 |
| --- | ---: | ---: |
| GPU events per replay | 369.00 | 345.00 |
| Standalone layout conversions (µs) | 208.87 | 207.23 |
| Standalone layout share (%) | 5.04 | 5.41 |
| Combined layout and normalization (µs) | 170.40 | 133.11 |
| Convolution and matrix multiply share (%) | 64.30 | 68.97 |

Removing every remaining standalone layout conversion for free, holding other durations fixed, would improve median throughput by 5.72%. The larger remaining costs include convolutions and matrix multiplications.

Across 85 FP16 models, median effective throughput moved from 9.99 to 10.32 TFLOP/s. The [optimistic reference](YOLOVFAST_BENCHMARKS.md#remaining-headroom) uses 61.50 TFLOP/s for FP16 accumulation at maximum reported clock. The new pointwise kernels use FP32 accumulation. The estimate counts two operations per direct convolution or matrix multiply-add and excludes memory traffic, pooling, activations, dependencies and scheduling. This idealized calculation cannot establish the theoretical latency limit of a model.

| Model | Counted GFLOPs | Ideal FP16 ms | v1.11 graph ms | v1.12 graph ms | Effective TFLOP/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv1 Tiny | 3.22 | 0.052 | 0.520 | 0.450 | 7.15 |
| YOLOv5n | 4.47 | 0.073 | 1.166 | 1.113 | 4.01 |
| YOLOv9t | 8.31 | 0.135 | 3.046 | 2.994 | 2.78 |
| YOLO11s | 21.59 | 0.351 | 2.414 | 2.222 | 9.72 |
| YOLO11x | 195.27 | 3.175 | 13.528 | 12.725 | 15.35 |
| YOLO26s | 22.78 | 0.370 | 2.858 | 2.616 | 8.71 |
| YOLO26m | 75.01 | 1.220 | 6.090 | 5.583 | 13.44 |
| YOLOv13x | 200.22 | 3.255 | 25.381 | 24.225 | 8.26 |

## Reproduction

Measurements used Linux, a Ryzen 5 5600, an RTX 3060 12 GB, PyTorch 2.11.0+cu130 and Ultralytics 8.4.230. The suite takes the first 128 COCO val2017 JPEGs in filename order, resizes to a square and converts to RGB in [0, 1]. Grayscale takes the first channel. YOLOE uses FP32 for finite default zero-prompt results. Other models use FP16. Weights and detection thresholds stayed fixed.

The first pass timed eager PyTorch and both extracted packages for 12 blocks of eight calls after two warmup blocks. Repeat used eight measured blocks after two warmups, reversing capture and image order. Each arm synchronized before and after its block. All eight outputs stayed live through the block. CUDA events timed 12 blocks of four graph replays after one warmup block. Both experiments rotated and reversed arm order. Gains equal 100 × (old median time / new median time − 1). The maximum relative interquartile range, 100 × (Q3 / Q1 − 1), on the main captured wall timings was 0.75%.

The `yolovfast-v1.12-benchmarks.zip` archive includes samples, profiles, exploratory results, scripts, hashes and `REPRODUCE.md`. With NumPy installed, run `python -I summarize.py` in the extracted directory to validate records and regenerate both CSVs. Its SHA-256 is `956445a705831245ef42f8ca8f0369ca528e4be256345a0b8fbe75efba411204`.

The `yolovfast-v1.12.zip` package grew by 6,948 bytes to 35,253,868 bytes. All eight bundled model files match v1.11 byte for byte. The package ships without custom native libraries. Its SHA-256 is `ece210795f4d51d7bcdc82c69519f27a8027bef36b67cb45513c485f67a6e042`.
