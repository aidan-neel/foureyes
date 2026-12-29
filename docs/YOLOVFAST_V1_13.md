# yolovfast 1.13 benchmark

[See rounds 63–68 and the v1.14 comparison](YOLOVFAST_V1_14.md).

Six rounds of CUDA optimization increased median throughput by **5.48%** over [v1.12](YOLOVFAST_V1_12.md) across 87 pretrained YOLO models on an RTX 3060. Fresh captures with the images in reverse order gave a **5.57%** gain. Throughput increased for 84 of 87 models on the first pass and 81 on repeat. Median throughput relative to eager PyTorch was **2.45×**.

The new package matched eager PyTorch and v1.12 on every checked raw output. The [full CSV](yolovfast_v113_measurements.csv) lists every model, stage timing, profile, setup cost and retest. The [supplemental CSV](yolovfast_v113_supplemental.csv) covers 36 more configurations and input layouts.

The speedups apply to [raw PyTorch models on CUDA](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/USAGE.md#raw-pytorch-detectors-on-cuda). Timed calls include copying a preprocessed tensor already on the GPU, inference and independent output copies. Host preprocessing, upload, external decoding and NMS are outside the timer. The [image API](YOLOVFAST_V1_8.md#end-to-end-throughput) continues to work on Apple Silicon, CPU and CUDA.

```python
from yolovfast import capture_cuda

fast = capture_cuda(model.eval(), example)
predictions = fast(frame)
```

Capture once per fixed model, input shape, dtype, device and stream. CUDA bindings and NVRTC enable optional kernels compiled in memory. The Tensor Core projections require compute capability 8.0 or newer.

## Throughput by model

| Model | Eager FPS | v1.12 FPS | v1.13 FPS | Gain | Repeat | GPU replay | Extra MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | 130.8 | 436.3 | 482.1 | +10.48% | +10.46% | +10.89% | +0.00 |
| YOLO11x | 53.3 | 78.2 | 83.1 | +6.26% | +6.34% | +6.29% | +0.49 |
| YOLO26s | 93.0 | 369.1 | 406.6 | +10.17% | +10.15% | +10.69% | +0.00 |
| YOLO26m | 86.7 | 174.9 | 190.1 | +8.67% | +8.63% | +8.97% | -1.16 |
| YOLOv5n | 194.1 | 830.0 | 845.6 | +1.88% | +1.85% | +1.91% | +0.00 |
| YOLOv6n | 99.7 | 419.4 | 430.5 | +2.64% | +2.73% | +2.77% | +0.00 |
| YOLOv1 Tiny | 1272.4 | 2144.3 | 2144.8 | +0.02% | -0.36% | +0.06% | +0.48 |
| YOLOv2 Tiny | 1380.9 | 2307.5 | 2305.9 | -0.07% | -0.19% | +0.15% | +0.00 |
| YOLOv3 Tiny | 1265.9 | 2078.8 | 2079.6 | +0.04% | -0.21% | +0.03% | +0.00 |
| YOLOv4 Tiny | 825.2 | 1611.0 | 1610.7 | -0.02% | -0.02% | +0.08% | +0.00 |
| YOLOv7 Tiny | 328.1 | 1251.8 | 1251.8 | +0.00% | +0.08% | -0.12% | +0.00 |
| YOLOv3-tinyu | 358.9 | 598.3 | 597.6 | -0.11% | -0.07% | +0.02% | +0.00 |
| YOLOv5nu | 157.5 | 706.0 | 716.9 | +1.54% | +1.95% | +1.70% | +0.00 |
| YOLOv8n | 179.9 | 724.1 | 786.7 | +8.64% | +8.67% | +9.16% | +0.00 |
| YOLOv9t | 51.5 | 327.8 | 339.5 | +3.56% | +3.72% | +3.75% | +0.00 |
| YOLOv10n | 109.4 | 597.8 | 655.6 | +9.67% | +9.59% | +10.46% | +0.00 |
| YOLO12s | 89.8 | 300.8 | 317.9 | +5.70% | +5.77% | +5.78% | +1.32 |
| YOLOv13n | 65.3 | 378.7 | 396.4 | +4.67% | +4.81% | +5.02% | +0.00 |
| YOLOv13s | 63.5 | 205.3 | 214.1 | +4.31% | +4.30% | +4.37% | -0.84 |
| YOLOv13l | 37.8 | 70.8 | 73.4 | +3.68% | +3.66% | +3.69% | +0.25 |
| YOLOv13x | 27.4 | 41.2 | 42.4 | +3.01% | +2.95% | +3.01% | +0.00 |
| YOLO11n classification | 290.8 | 2583.5 | 2622.4 | +1.51% | +1.50% | +1.56% | +0.00 |
| YOLOE 11s segmentation | 118.9 | 145.6 | 145.6 | +0.03% | +0.04% | +0.04% | +0.00 |
| YOLOE 26n segmentation | 87.2 | 212.8 | 212.9 | +0.09% | -0.03% | +0.05% | +0.00 |

One call handles one image. GPU replay excludes the input copy and output clones. Extra MiB measures the change in live PyTorch allocations during repeat capture. Inputs are 640×640, except for 224×224 classification, 448×448 YOLOv1 Tiny and 416×416 for the four other Darknet Tiny models.

These tests cover representatives of YOLOv1 through v13 and YOLO26. Five Darknet Tiny ports use matching FP32 normalization folding and return tensors before decoding. YOLOv5n, YOLOv6n and iMoonLab YOLOv13 use upstream implementations. Other checkpoints, forks and devices may behave differently.

## Throughput by group

Each model has equal weight in its group median. All gains compare the same model and inputs with the two extracted packages.

| Cohort | Faster | Call gain | Repeat | GPU replay | Call range |
| --- | ---: | ---: | ---: | ---: | ---: |
| All pretrained | 84/87 | +5.48% | +5.57% | +5.65% | -0.11% to +10.48% |
| Legacy models | 5/7 | +0.02% | -0.02% | +0.08% | -0.07% to +2.64% |
| Ultralytics detectors | 58/59 | +5.70% | +5.77% | +6.11% | -0.11% to +10.48% |
| iMoonLab YOLOv13 | 4/4 | +3.99% | +3.98% | +4.03% | +3.01% to +4.67% |
| Other heads and inputs | 17/17 | +6.32% | +6.23% | +6.75% | +0.03% to +9.52% |

| Family or task | Faster | Call gain | Repeat | GPU replay | Call range |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv3u | 2/3 | +2.05% | +2.16% | +2.08% | -0.11% to +2.14% |
| YOLOv5u | 10/10 | +1.77% | +1.81% | +1.80% | +1.22% to +2.79% |
| YOLOv8 | 10/10 | +2.29% | +2.36% | +2.39% | +0.90% to +8.64% |
| YOLOv9 | 5/5 | +4.90% | +4.89% | +4.96% | +2.45% to +6.35% |
| YOLOv10 | 6/6 | +5.87% | +5.86% | +6.04% | +3.48% to +9.67% |
| YOLO11 | 5/5 | +8.67% | +8.64% | +8.86% | +6.26% to +10.48% |
| YOLO12 | 5/5 | +5.57% | +5.64% | +5.78% | +3.75% to +6.58% |
| YOLO26 | 15/15 | +8.67% | +8.63% | +8.93% | +6.14% to +10.17% |
| Segmentation | 3/3 | +6.87% | +6.92% | +7.55% | +6.32% to +7.47% |
| Classification | 3/3 | +1.61% | +1.50% | +1.56% | +1.51% to +2.49% |
| Pose | 3/3 | +7.25% | +6.99% | +7.61% | +6.61% to +8.04% |
| Oriented boxes | 3/3 | +8.84% | +8.80% | +9.26% | +8.21% to +9.52% |
| Grayscale | 1/1 | +5.62% | +5.62% | +5.76% | — |
| YOLOE segmentation | 2/2 | +0.06% | +0.01% | +0.05% | +0.03% to +0.09% |
| World | 2/2 | +5.81% | +5.81% | +5.94% | +5.48% to +6.14% |

Of 87 models, 79 used at least one new kernel. Median call gains on those models were +5.70% on the first pass and +5.77% on repeat.

## Rounds 57–62

| Round | Change | Faster / active | Step median | Step range | Cumulative |
| --- | --- | ---: | ---: | ---: | ---: |
| 57 | Read private NCHW concatenations directly inside 1×1 convolutions | 68/68 | +1.84% | +0.17% to +3.97% | +1.47% |
| 58 | Share RGB input tiles across stride-two filters and fuse normalization | 65/65 | +1.86% | +0.31% to +4.62% | +3.48% |
| 59 | Normalize and activate FP16 depthwise 3×3 results in registers | 42/42 | +1.43% | +0.35% to +2.80% | +4.11% |
| 60 | Add skip connections while restoring the output layout | 71/71 | +0.86% | +0.17% to +2.17% | +4.99% |
| 61 | Read nearest-neighbor expansions directly in 1×1 convolutions | 53/53 | +0.92% | +0.24% to +1.98% | +5.62% |
| 62 | Gather channels-last splits with independent strides | 10/10 alternate inputs | +1.42% | +0.66% to +3.64% | +5.65% |

Step gains compare adjacent GPU graphs on models using the corresponding kernels in the final profile. An expansion handled by round 61 counts toward that round. The cumulative column compares all 87 models with v1.12 at each step. Individual medians do not add. Small changes on graphs with no active kernels can reflect timing variation.

The main RGB tensors have a singleton batch stride of three. PyTorch can choose different convolution layouts for conventional channels-last tensors containing the same pixels. Round 62 was inactive in the main test. Its step statistics above come from a separate comparison of 12 channels-last inputs. All 10 models using the kernel improved. The small movement in the main cumulative median reflects timing variation.

No model had more GPU events per replay than in v1.12. The five Darknet Tiny ports, YOLOv3-tinyu and both FP32 YOLOE segmentation models used none of the new kernels. The longer comparisons below measure timing variation on these eight workloads.

A separate experiment varied the channel copy width between 4, 8 and 16 bytes. Median replay gains were −0.20%, −0.04% and +0.02% across 11 models. Avoiding the intermediate copy produced larger gains. The RGB experiments also found that the same accumulation order can match one input layout and differ on another. The optimized paths compare preactivation bits with PyTorch on the example and generated probes. A mismatch keeps the original operation. An observable intermediate, including a returned alias, disqualifies a skipped write.

## Additional configurations and layouts

| Input | Faster | Call gain | Repeat | Call range |
| --- | ---: | ---: | ---: | ---: |
| Initialized architectures | 12/12 | +3.75% | +3.78% | +0.21% to +7.99% |
| Contiguous NCHW | 10/12 | +5.99% | +5.96% | -0.01% to +9.02% |
| Canonical channels-last | 11/12 | +1.19% | +1.36% | -0.01% to +3.69% |

The 12 random-weight configurations cover YOLOv6 sizes and P2, P6 and Ghost variants. Each other layout uses the same 12 pretrained models with its own matching eager reference. These results stay outside the 87-model aggregates.

| Channels-last model | Round 62 kernel calls per replay | Round 62 alone | Full package | Repeat |
| --- | ---: | ---: | ---: | ---: |
| YOLOv3-tinyu | 0 | — | -0.01% | -0.28% |
| YOLOv5nu | 6 | +1.39% | +1.16% | +1.33% |
| YOLOv8n | 4 | +0.86% | +0.75% | +0.96% |
| YOLOv9t | 8 | +1.45% | +1.18% | +1.39% |
| YOLOv10n | 4 | +0.66% | +0.82% | +0.75% |
| YOLO11s | 7 | +2.23% | +2.10% | +2.25% |
| YOLO11x | 15 | +2.88% | +2.88% | +2.90% |
| YOLO12s | 9 | +1.32% | +1.34% | +1.48% |
| YOLO26s | 10 | +2.17% | +2.25% | +2.18% |
| YOLO26m | 12 | +3.64% | +3.69% | +3.64% |
| YOLO11n-pose | 6 | +1.14% | +1.20% | +1.31% |
| YOLOE 11s segmentation | 0 | — | +0.04% | +0.03% |

Round 62 alone compares the previous graph with the final one using four fresh pairs and 96 timed blocks of eight replays per version. The other columns time complete calls against v1.12.

## Slower and uncertain results

A gain below 0.5% on either call pass or the endpoint graph comparison, or a relative interquartile range above 5% on a captured endpoint, triggered a longer call comparison. Each used four fresh capture pairs and 96 measured blocks per version with 832 output comparisons. Seven of 14 retests were faster. The main medians keep the original measurements.

| Model | Input | First | Repeat | Longer run |
| --- | --- | ---: | ---: | ---: |
| YOLOv1 Tiny | main | +0.023% | -0.358% | -0.034% |
| YOLOv2 Tiny | main | -0.071% | -0.188% | +0.035% |
| YOLOv3 Tiny | main | +0.040% | -0.215% | +0.016% |
| YOLOv4 Tiny | main | -0.018% | -0.021% | -0.034% |
| YOLOv7 Tiny | main | +0.000% | +0.081% | -0.005% |
| YOLOE 11s segmentation | main | +0.034% | +0.042% | +0.019% |
| YOLOE 26n segmentation | main | +0.086% | -0.029% | -0.003% |
| YOLOv3-tinyu | main | -0.109% | -0.068% | +0.012% |
| YOLOv6l | initialized | +0.501% | +0.480% | +0.472% |
| YOLOv6x | initialized | +0.208% | +0.216% | +0.220% |
| YOLOv3-tinyu | nchw | ≈0.000% | -0.044% | -0.047% |
| YOLOE 11s segmentation | nchw | -0.007% | +0.141% | -0.025% |
| YOLOv3-tinyu | channels_last | -0.014% | -0.280% | +0.003% |
| YOLOE 11s segmentation | channels_last | +0.040% | +0.025% | -0.014% |

All 79 models using new kernels ran faster on both passes. The eight remaining models measured between −0.034% and +0.035% in the longer run. Independent profiles showed identical ordered GPU event names and unchanged machine code for the custom kernels they used. A separate channels-last check also found matching event names and custom kernel code for YOLOv3-tinyu and YOLOE 11s segmentation. These small negative and positive timings do not establish a consistent change in speed.

Every active step in the main GPU replay sweep measured faster on its first comparison. No adjacent pair met the criterion for an additional retest.

## Setup and memory

For YOLO11s, median first capture across four fresh processes per package took **920 ms on v1.12 and 963 ms on v1.13**. This includes in-process compilation after three eager calls, with system caches in place. Second captures took 120 and 125 ms respectively.

With kernels already compiled, the suite median capture time went from 162.9 to 182.1 ms. The median paired change was +21.1 ms. For the 81 models with faster repeat calls, the median estimated break-even point was 117 calls. Each estimate divides positive extra setup cost by measured savings per call, rounded up. Weight loading and first-use compilation are excluded.

The median change in live PyTorch allocations at repeat capture was +0.00 MiB, ranging from -2.16 to +3.27 MiB. This measure depends on allocator state and excludes weights already resident before capture. Peak process memory can differ.

## Output checks

- The main sweep matched eager PyTorch and v1.12 on 11,136 model and image pairs, covering 56,526,801,920 finite values in 81,024 tensors. Checks included nested structure, dtype and shape. The repeat matched on 6,960 pairs. Another 640 checks restored upstream YOLOv6 strides or World and YOLOE prompts. The six rounds matched v1.12 after every timing block across 49,374 tensor comparisons.
- The 36 extra tests matched on 4,608 eager comparisons and 2,880 repeat calls. This evidence covers the tested models, prompts and inputs. The checks cannot prove equality on arbitrary frames.
- Raw YOLO11s and YOLO26s matched both references on all 5,000 COCO val2017 images. This included the first 128 images and covered 41,664,000,000 values in 85,000 output tensors.
- On the separate bundled YOLO11s image API, all 533,745 detections matched for v1.12 single calls and v1.13 single calls and groups of eight. COCO mAP50–95 was **45.922%**, AP50 was 62.581% and AP75 was 49.555%. Inference used confidence 0.001, IoU 0.7 and up to 300 detections. Evaluation used 100. The overflow path ran on 3,484 images.
- Visual inspection covered predictions from YOLO11s, YOLO26s, YOLO12s and YOLOv9e on four animal images. All 33 boxes matched with a common decoder at confidence 0.25 and IoU 0.45. YOLO11s and YOLO12s missed the second zebra in all three implementations.
- The full CPU test suite passed 1,135 tests with 300 skips. Targeted FourSpeed and yolovfast tests passed 319 with 7 skips on CUDA and 43 with 283 skips on Apple Silicon. The extracted ZIP passed isolated CPU, CUDA and Core ML smoke tests, including Metal preprocessing. Offline NVRTC compilation passed for 12 targets, 11 with Tensor Core kernels. This run measured performance only on the RTX 3060.

## Remaining headroom

The profiles below use four GPU replays after three warmups in a separate process. Kernel names group work approximately. Fused kernels perform multiple operations, and the profiler can affect timing.

| Profile median | v1.12 | v1.13 |
| --- | ---: | ---: |
| GPU events per replay | 345.00 | 303.00 |
| Standalone layout conversions (µs) | 207.60 | 207.62 |
| Standalone layout share (%) | 5.42 | 5.60 |
| Layout plus normalization, including fused additions (µs) | 132.31 | 113.71 |
| Convolution and matrix multiply share (%) | 68.92 | 72.93 |

If standalone layout conversion took zero time and all other work stayed fixed, median throughput would rise by 5.93%. Convolution and matrix multiplication account for most remaining GPU time in the median profile.

Across 85 FP16 models, median effective throughput went from 10.30 to 10.87 TFLOP/s. The [optimistic reference](YOLOVFAST_BENCHMARKS.md#remaining-headroom) uses 61.50 TFLOP/s with FP16 accumulation at maximum reported clock. The pointwise kernels accumulate in FP32. Counting two operations per direct convolution or matrix multiply-add omits memory traffic, activations, pooling, dependencies and scheduling. This comparison cannot establish a theoretical latency limit.

| Model | Counted GFLOPs | Ideal FP16 ms | v1.12 graph ms | v1.13 graph ms | Effective TFLOP/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv1 Tiny | 3.22 | 0.052 | 0.452 | 0.451 | 7.13 |
| YOLOv5n | 4.47 | 0.073 | 1.115 | 1.094 | 4.08 |
| YOLOv9t | 8.31 | 0.135 | 2.990 | 2.882 | 2.88 |
| YOLO11s | 21.59 | 0.351 | 2.220 | 2.002 | 10.78 |
| YOLO11x | 195.27 | 3.175 | 12.724 | 11.971 | 16.31 |
| YOLO26s | 22.78 | 0.370 | 2.616 | 2.364 | 9.64 |
| YOLO26m | 75.01 | 1.220 | 5.585 | 5.126 | 14.63 |
| YOLOv13x | 200.22 | 3.255 | 24.207 | 23.500 | 8.52 |

## Reproduction

The machine ran Linux on a Ryzen 5 5600 with an RTX 3060 12 GB, PyTorch 2.11.0+cu130 and Ultralytics 8.4.230. The main suite took the first 128 COCO val2017 JPEGs in filename order, resized them to a square and converted them to RGB in [0, 1]. Grayscale used the first channel. YOLOE ran in FP32 for finite default zero-prompt results. All other models used FP16. Weights and detection thresholds stayed fixed.

The first pass timed eager PyTorch and both extracted packages in 12 blocks of eight calls after two warmup blocks. The repeat used eight measured blocks after two warmups and reversed the image and capture order. Synchronization surrounded each arm. All eight outputs stayed live through each block. CUDA events timed 12 blocks of four graph replays after one warmup block. Arm order rotated and reversed. Gains equal 100 × (old median latency / new median latency − 1). The maximum relative interquartile range, 100 × (Q3 / Q1 − 1), on captured main call timings was 0.71%.

The `yolovfast-v1.13-benchmarks.zip` archive includes samples, profiler records, experiments, scripts, hashes and `REPRODUCE.md`. Run `python -I summarize.py` in the extracted folder with NumPy installed to validate the records and regenerate both CSVs. Its SHA-256 is `0c7c9a169f60421a3ca8e27314091fdacaa30313513a8d782451ba65103036ca`.

The `yolovfast-v1.13.zip` package grew by 5,860 bytes to 35,259,728 bytes. All eight bundled model files match v1.12 byte for byte. It ships without custom native libraries. Its SHA-256 is `769c1aece1c04b0f99c8a2eaecc5e0b8a80955c7aabdc89be665ebce98e3fb93`.
