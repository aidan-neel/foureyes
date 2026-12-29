# yolovfast 1.14 benchmark

See the [v1.15 benchmark](YOLOVFAST_V1_15.md) for rounds 69–74 and measured FP16 and TF32 throughput on this GPU.

Six more CUDA optimization rounds raised median throughput by **1.05%** over [v1.13](YOLOVFAST_V1_13.md) across 87 pretrained models on an RTX 3060. A second run with fresh captures and reversed image order measured **0.92%**. Throughput increased on 82 of 87 models on the first pass and 86 on repeat. The median speedup over eager PyTorch was **2.45×**.

YOLOv3-tinyu gained **16.37%**. YOLO11s went from **481.6 to 493.1 FPS**. Every checked output matched. The [longer tests](#slower-and-uncertain-results) cover small or negative gains. The [main CSV](yolovfast_v114_measurements.csv) includes every checkpoint, round, retest, profile and capture cost. The [supplemental CSV](yolovfast_v114_supplemental.csv) covers 36 additional configurations and layouts.

These measurements use the [raw CUDA API](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/USAGE.md#raw-pytorch-detectors-on-cuda) with batch size one. Timed calls include a device-to-device input copy, inference and independent output copies. They exclude host preprocessing, upload, external decoding and NMS. The [image API](YOLOVFAST_V1_8.md#end-to-end-throughput) still supports Apple Silicon, CPU and CUDA. This round makes no speed claim for those image pipelines.

```python
from yolovfast import capture_cuda

fast = capture_cuda(model.eval(), example)
predictions = fast(frame)
```

Capture once for a fixed model, shape, dtype, device and stream. The optional kernels compile in memory with CUDA bindings and NVRTC. Tensor Core projections require SM80 or newer.

## Throughput by model

| Model | Eager FPS | v1.13 FPS | v1.14 FPS | Gain | Repeat | GPU replay | Extra MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | 130.4 | 481.6 | 493.1 | +2.38% | +2.22% | +2.36% | +0.00 |
| YOLO11x | 53.2 | 82.9 | 84.7 | +2.08% | +2.10% | +2.12% | +0.00 |
| YOLO26s | 96.2 | 406.1 | 415.3 | +2.26% | +2.12% | +2.45% | +0.00 |
| YOLO26m | 87.7 | 190.0 | 195.3 | +2.80% | +2.87% | +2.84% | -0.66 |
| YOLOv1 Tiny | 1272.7 | 2151.1 | 2380.1 | +10.65% | +10.21% | +10.69% | +0.48 |
| YOLOv2 Tiny | 1383.1 | 2306.5 | 2530.5 | +9.71% | +9.43% | +9.97% | +0.00 |
| YOLOv3 Tiny | 1269.3 | 2081.3 | 2256.2 | +8.40% | +8.35% | +8.84% | +0.00 |
| YOLOv4 Tiny | 831.4 | 1613.7 | 1674.9 | +3.79% | +3.59% | +4.10% | +0.00 |
| YOLOv7 Tiny | 328.3 | 1262.1 | 1298.7 | +2.90% | +3.07% | +3.07% | +0.00 |
| YOLOv3-tinyu | 358.2 | 596.7 | 694.4 | +16.37% | +16.40% | +16.95% | +0.00 |
| YOLOv5n | 190.3 | 844.0 | 845.9 | +0.22% | +0.20% | +0.13% | +0.00 |
| YOLOv6n | 94.4 | 430.5 | 431.2 | +0.15% | +0.17% | +0.08% | +0.00 |
| YOLOv5nu | 162.7 | 718.9 | 718.4 | -0.06% | +0.05% | -0.05% | +0.00 |
| YOLOv8n | 183.7 | 787.2 | 787.8 | +0.08% | +0.15% | +0.09% | +0.00 |
| YOLOv9t | 51.6 | 338.5 | 340.7 | +0.67% | +0.75% | +0.69% | +0.00 |
| YOLOv10n | 116.0 | 656.9 | 661.9 | +0.77% | +0.86% | +0.89% | +0.00 |
| YOLO12s | 88.4 | 318.3 | 322.4 | +1.29% | +1.35% | +1.29% | +0.00 |
| YOLOv13n | 64.7 | 393.5 | 399.4 | +1.50% | +1.49% | +1.46% | +0.00 |
| YOLO11n-seg | 114.9 | 571.3 | 575.7 | +0.76% | +0.82% | +0.81% | +0.00 |
| YOLO11n-cls | 292.6 | 2643.9 | 2642.7 | -0.05% | +0.06% | +0.07% | +0.00 |
| YOLO11n-pose | 120.3 | 626.6 | 633.6 | +1.12% | +0.79% | +1.11% | +0.00 |
| YOLO26n-obb | 85.3 | 613.8 | 620.2 | +1.05% | +0.95% | +1.15% | +0.00 |
| YOLO11n-grayscale | 133.1 | 763.3 | 772.2 | +1.17% | +1.12% | +1.22% | +0.00 |
| YOLOE-11s-seg | 118.6 | 145.3 | 146.6 | +0.83% | +0.74% | +0.84% | +0.29 |
| YOLOE-26n-seg | 86.7 | 213.2 | 214.5 | +0.63% | +0.58% | +0.62% | +0.00 |

FPS is the reciprocal of median call latency in seconds. The repeat column compares the two recaptured packages. GPU replay excludes the input copy and output clones. Extra MiB measures the change in live PyTorch allocations during repeat capture.

## Throughput by group

The first two rows after the overall result split the 87 models by kernel use. All 80 models using new kernels improved on repeat. The other rows group results by source, family or task.

| Group | Faster | Call gain | Repeat | GPU replay | Call range |
| --- | ---: | ---: | ---: | ---: | ---: |
| All pretrained | 82/87 | +1.05% | +0.92% | +1.11% | -0.06% to +16.37% |
| At least one new kernel | 79/80 | +1.15% | +1.03% | +1.18% | -0.06% to +16.37% |
| No new kernels | 3/7 | -0.03% | +0.04% | -0.00% | -0.05% to +0.24% |
| Legacy models | 7/7 | +3.79% | +3.59% | +4.10% | +0.15% to +10.65% |
| Ultralytics detectors | 55/59 | +1.07% | +0.92% | +1.11% | -0.06% to +16.37% |
| iMoonLab YOLOv13 | 4/4 | +1.37% | +1.39% | +1.37% | +0.94% to +1.50% |
| Other heads and inputs | 16/17 | +0.77% | +0.72% | +0.81% | -0.05% to +2.21% |

| Family or task | Faster | Call gain | Repeat | GPU replay | Call range |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv3u | 1/3 | -0.03% | +0.03% | -0.00% | -0.03% to +16.37% |
| YOLOv5u | 8/10 | +0.42% | +0.43% | +0.41% | -0.06% to +0.88% |
| YOLOv8 | 10/10 | +0.41% | +0.49% | +0.47% | +0.08% to +1.84% |
| YOLOv9 | 5/5 | +0.67% | +0.75% | +0.69% | +0.20% to +1.92% |
| YOLOv10 | 6/6 | +0.94% | +0.95% | +1.00% | +0.49% to +2.25% |
| YOLO11 | 5/5 | +2.36% | +2.22% | +2.36% | +1.27% to +3.09% |
| YOLO12 | 5/5 | +1.29% | +1.20% | +1.29% | +0.63% to +1.35% |
| YOLO26 | 15/15 | +1.99% | +2.09% | +2.15% | +0.67% to +2.85% |
| Segmentation | 3/3 | +0.76% | +0.63% | +0.80% | +0.31% to +0.77% |
| Classification | 2/3 | +0.08% | +0.06% | +0.07% | -0.05% to +0.24% |
| Pose | 3/3 | +0.87% | +0.72% | +0.87% | +0.58% to +1.12% |
| Oriented boxes | 3/3 | +1.05% | +0.95% | +1.15% | +0.47% to +1.19% |
| Grayscale | 1/1 | +1.17% | +1.12% | +1.22% | — |
| YOLOE segmentation | 2/2 | +0.73% | +0.66% | +0.73% | +0.63% to +0.83% |
| World | 2/2 | +2.14% | +2.07% | +2.21% | +2.08% to +2.21% |

## Rounds 63–68

| Round | Change | Faster / active | Step median | Step range | Cumulative |
| --- | --- | ---: | ---: | ---: | ---: |
| 63 | Fuse bias, LeakyReLU and eligible pooling in Tiny RGB layers | 5/5 | +8.91% | +3.25% to +10.58% | +0.02% |
| 64 | Compute normalized RGB features and pool directly from shared tiles | 1/1 | +16.72% | — | +0.01% |
| 65 | Combine FP32 normalization, activation and residual addition | 2/2 | +0.74% | +0.71% to +0.78% | +0.02% |
| 66 | Use smaller Tensor Core tiles for 1×1 projections on compact feature maps | 64/67 | +0.74% | -0.22% to +2.39% | +0.67% |
| 67 | Use four warps for wide 40×40 projections and their joined inputs | 41/41 | +0.81% | +0.24% to +2.15% | +1.05% |
| 68 | Fuse normalization and activation in channels-last RGB stems | 9/9 channels-last | +1.71% | +1.14% to +2.27% | +1.11% |

Each step compares adjacent CUDA graphs on models with the corresponding kernel in the final profile. Cumulative gains use v1.13 as the baseline and take the median across all 87 models at each step. The medians do not add. The main RGB input has a singleton batch stride of three. Round 68 ran on separate canonical channels-last inputs. The small change in the main cumulative median for that round reflects timing variation.

Across the 87 profiles, the GPU executed 1,289 fewer events for one replay of each model. No model required more events. Round 66 handled 662 projections across 67 models. Round 67 handled 180 across 41. YOLO11x dropped from 392 events to 362, YOLO26m from 303 to 276, YOLO11s from 209 to 194 and YOLO26s from 288 to 270.

### Decisions from the kernel trials

- The 416×416 Tiny stem with 16 output channels dropped from 57.04 to 18.83 µs in isolation. It computes the 27 RGB products in two Tensor Core groups, then applies bias and LeakyReLU. Pooling can be fused when all intermediate storage is private.
- For planar RGB, the 64-position tile won all six trials against 16, 32 and 128 positions. At 640×640 on the main layout, convolution through pooling fell from 355.84 to 113.34 µs. These layer timings exclude the rest of the model.
- The 1×1 trials tested tile sizes with both repeated and distinct weights and inputs. Three of the 45 explored shapes produced rounding differences with cuDNN. The implementation compares preactivation bits on the example and two generated probes before using a projection. An incompatible layer keeps its native operation. The small-grid kernels mask partial tiles separately so that full tiles keep the original load path.
- Some channels-last stems with 48 or 96 outputs matched sequential FP32 fused multiply-adds in height, width, channel order. Other sizes matched grouped Tensor Core accumulation. Autotuning can change the selected cuDNN algorithm. The dispatch tests isolate this setting, and the runtime still checks the actual layer. The probes cannot guarantee equality on every future input or GPU.

## Additional configurations and layouts

| Input | Faster | Call gain | Repeat | Call range |
| --- | ---: | ---: | ---: | ---: |
| Initialized architectures | 11/12 | +0.11% | +0.17% | -0.01% to +0.36% |
| Contiguous NCHW | 11/12 | +1.02% | +1.28% | -0.05% to +14.38% |
| Canonical channels-last | 10/12 | +1.53% | +1.42% | -0.13% to +2.18% |

| Channels-last model | Round 68 calls per replay | Round 68 alone | Full package | Repeat |
| --- | ---: | ---: | ---: | ---: |
| YOLOv3-tinyu | 0 | — | -0.13% | -0.07% |
| YOLOv5nu | 0 | — | -0.03% | -0.02% |
| YOLOv8n | 1 | +2.12% | +1.95% | +2.16% |
| YOLOv9t | 1 | +1.14% | +1.01% | +1.18% |
| YOLOv10n | 1 | +1.71% | +1.79% | +1.51% |
| YOLO11s | 1 | +2.27% | +2.18% | +2.22% |
| YOLO11x | 1 | +1.29% | +1.28% | +1.32% |
| YOLO12s | 1 | +1.49% | +1.66% | +1.69% |
| YOLO26s | 1 | +1.97% | +1.89% | +1.94% |
| YOLO26m | 1 | +1.46% | +1.41% | +1.32% |
| YOLO11n-pose | 1 | +1.79% | +1.66% | +1.70% |
| YOLOE-11s-seg | 0 | — | +0.09% | -0.06% |

The 12 randomly initialized models cover YOLOv6 sizes and P2, P6 and Ghost architectures. The other 24 cases compare the same 12 pretrained models in two layouts, each against its own eager reference. Round 68 improved all nine cases that ran the new kernel. The round 68 column comes from four pairs of independent captures comparing round 67 with the final package.

## Slower and uncertain results

| Model | Input | First | Repeat | Longer test |
| --- | --- | ---: | ---: | ---: |
| YOLOv8n-cls | Standard | +0.24% | +0.08% | -0.0359% |
| YOLO11n-cls | Standard | -0.05% | +0.06% | -0.0492% |
| YOLO26n-cls | Standard | +0.08% | -0.13% | -0.0164% |
| YOLOv5nu | Standard | -0.06% | +0.05% | +0.0021% |
| YOLOv3-sppu | Standard | -0.03% | +0.00% | -0.0073% |
| YOLOv3u | Standard | -0.03% | +0.03% | -0.0051% |
| YOLOv5m6u | Standard | -0.04% | +0.07% | +0.0107% |
| YOLOv6n | Initialized | +0.05% | -0.01% | +0.0483% |
| YOLOv6m | Initialized | -0.01% | -0.04% | -0.0129% |
| YOLOv6x | Initialized | +0.01% | -0.02% | +0.0094% |
| YOLOv5nu | NCHW | -0.05% | -0.07% | -0.0036% |
| YOLOv3-tinyu | Channels-last | -0.13% | -0.07% | -0.0017% |
| YOLOv5nu | Channels-last | -0.03% | -0.02% | +0.0442% |
| YOLOE-11s-seg | Channels-last | +0.09% | -0.06% | +0.0090% |

| Model | Round | First step gain | Longer test |
| --- | ---: | ---: | ---: |
| YOLOv6n | 66 | -0.22% | +0.07% |
| YOLOv5nu | 66 | -0.08% | +0.06% |
| YOLOv10m | 66 | -0.04% | +0.03% |

Longer call comparisons covered all 24 main and 17 supplemental cases where either call pass or either graph endpoint had relative interquartile spread above 5%, or the gain fell below 0.5%. Each used four independent capture pairs in old-first, new-first, new-first and old-first order and 96 timed blocks of eight calls per version. The table retains every case with a nonpositive first, repeat or longer call estimate. Values close to zero can round to ±0.00%. The CSVs retain more precision.

All 17 retested main models with new kernels had positive median gains, ranging from +0.002% to +0.511%. The seven remaining main models had the same ordered GPU event names and identical compiled SM86 text for every custom kernel they used. These were the three classification models, YOLOv3-sppu, YOLOv3u, YOLOv5m6u and YOLOv9m. Five showed small negative estimates on the longer call test, with the largest at −0.049% for YOLO11n-cls. Matching code does not prove identical timing.

Three supplemental estimates stayed negative after the longer tests. Initialized YOLOv6m (−0.0129%) and channels-last YOLOv3-tinyu (−0.0017%) also had identical event names and custom kernel code. Contiguous NCHW YOLOv5nu (−0.0036%) did use a new projection. Its four pairwise median changes ranged from −0.103% to +0.038%. The data do not establish a speedup for that layout.

Separate step retests covered all three active graph steps with nonpositive initial gains. Each timed eight replays per block across 96 blocks and four independent pairs. The gains were +0.071%, +0.063% and +0.027% for YOLOv6n, YOLOv5nu and YOLOv10m, respectively. They are small enough that these models should be treated as effectively unchanged for that step.

## Setup and memory

| Model | v1.13 warm ms | v1.14 warm ms | Warm capture Δ ms | Estimated calls to recover extra warm setup | Additional MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | 125.59 | 136.71 | +11.12 | 247 | +0.00 |
| YOLO11x | 303.25 | 366.80 | +63.56 | 257 | +0.00 |
| YOLO26s | 162.27 | 186.51 | +24.24 | 474 | +0.00 |
| YOLO26m | 194.95 | 228.26 | +33.32 | 227 | -0.66 |

The table uses the second pass, after both packages have run. First-pass setup in the CSV is sensitive to load order and cache warmup. A positive setup delta means v1.14 took longer. To estimate how many calls recover that cost, divide extra warm setup time by the per-call saving on repeat and round up. This estimate can be unstable when gains are small. Among the 86 models that improved on repeat, the median was 523.5 calls. Median warm capture changed from 165.5 to 186.9 ms. The median change in live memory was +1 KiB. Changes ranged from −2.78 to +2.91 MiB. Allocator state can affect these measurements.

In four fresh processes per package, the first YOLO11s capture after three eager forwards took a median 972.2 ms on v1.13 and 1030.9 ms on v1.14. Second capture took 126.8 and 128.3 ms respectively. These measurements include in-process compilation with system caches left in place.

## Output checks

- The main pass compared 81,024 output tensors containing 56,526,801,920 values over 11,136 model and image pairs. Both packages matched eager PyTorch in shape, dtype, structure and values. The repeat checked another 80 calls per model. All intermediate graph comparisons passed.
- The supplemental pass compared 19,067,750,400 values over 4,608 cases. The five Darknet Tiny networks use PyTorch ports with normalization folded before casting. YOLOv6 and open-vocabulary models also ran against their original unstaged inputs where applicable.
- On the full 5,000-image COCO val2017 set, YOLO11s and YOLO26s matched eager PyTorch and v1.13 on 41,664,000,000 raw values. These tests include the first 128 images. The bundled YOLO11s image API returned identical single and batched results across 533,745 detections. COCO mAP50–95 was 45.922%, mAP50 was 62.581% and mAP75 was 49.555%.
- Visual inspection of four scenes across YOLO11s, YOLO26s, YOLO12s and YOLOv9e confirmed identical decoded boxes at confidence 0.25 and IoU 0.45. YOLO11s and YOLO12s still missed the second zebra. Output parity preserves existing mistakes.
- The CPU suite passed 1,135 tests, the focused Linux suite with CUDA passed 403 and the Apple Silicon suite passed 43. The extracted package passed standalone CPU, CUDA and Core ML smoke tests. Both committed CSVs were rebuilt from the saved records. NVRTC compiled for 12 targets including SM86, with the optional Tensor Core module compiled on SM80 and above. Actual CUDA inference was measured on SM86 only.

## Remaining headroom

| Model | GFLOPs counted | Replay ms | Effective TFLOP/s | Idealized ms | Convolution and GEMM share |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | 21.59 | 1.9617 | 11.01 | 0.3510 | 79.4% |
| YOLO11x | 195.27 | 11.7043 | 16.68 | 3.1751 | 89.6% |
| YOLO26s | 22.78 | 2.3119 | 9.85 | 0.3703 | 80.4% |
| YOLO26m | 75.01 | 4.9898 | 15.03 | 1.2197 | 87.3% |
| YOLOv3-tinyu | 19.00 | 1.4012 | 13.56 | 0.3090 | 79.6% |
| YOLOv4 Tiny | 6.91 | 0.5770 | 11.97 | 0.1123 | 82.3% |
| YOLOv8n | 8.74 | 1.2055 | 7.25 | 0.1422 | 72.9% |
| YOLOv13n | 7.25 | 2.4394 | 2.97 | 0.1179 | 57.8% |

Across 85 FP16 models, median effective throughput changed from 10.84 to 11.07 TFLOP/s. The [idealized comparison](YOLOVFAST_BENCHMARKS.md#remaining-headroom) divides direct convolution and matrix multiply FLOPs by 61.50 TFLOP/s, assuming FP16 accumulation at maximum reported clock. The pointwise kernels accumulate in FP32. The comparison omits memory traffic, pooling, activation, dependencies and scheduling. It cannot establish a theoretical latency limit.

Convolution and matrix products occupied a median 75.02% of profiled device time. Removing all remaining standalone layout conversion at fixed cost for everything else would raise median throughput by 5.97%. These estimates use separate profiles, whose event durations can include instrumentation overhead.

## Reproduction

The host ran Linux on a Ryzen 5 5600 with an RTX 3060 12 GB, PyTorch 2.11.0+cu130 and Ultralytics 8.4.230. Inputs were the first 128 COCO val2017 JPEGs in filename order, resized to a square and converted to RGB in [0, 1]. Grayscale used the first channel. YOLOE used FP32 for finite zero-prompt outputs. The other models used FP16. Weights and detection thresholds stayed fixed.

The first pass used 12 timed blocks of eight calls per arm after two warmups. The repeat reversed capture and image order and timed eight blocks after two warmups. All eight outputs stayed live through each block. Synchronization surrounded each arm. CUDA events timed 12 blocks of four replays after one warmup block. Arm order rotated and reversed. Gain equals 100 × (old median time / new median time − 1). Group medians give each model equal weight. The maximum relative interquartile range, 100 × (Q3 / Q1 − 1), across captured main call timings was 0.81%.

The `yolovfast-v1.14-benchmarks.zip` archive contains timing samples, profiles, scripts, hashes, exploratory trials and `REPRODUCE.md`. Run `python -I summarize.py` with NumPy installed in the extracted directory to validate internal consistency and rebuild both CSVs. Its SHA-256 is `8e950289a5efec07e4fe6d9c79957f3745e636c6fd8b4e50ae06ac56b19f8ed2`.

The `yolovfast-v1.14.zip` package grew by 4,227 bytes to 35,263,955 bytes. Its eight bundled model files match v1.13 byte for byte. It ships without custom native libraries. Its SHA-256 is `ca60ce9a78be045b63628724dcdd5a0bc90e6b112b91db883ac7aa20d8bc89f0`.
