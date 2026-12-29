# yolovfast 1.15 benchmark

Six CUDA optimization rounds raised median throughput by **0.84%** over [v1.14](YOLOVFAST_V1_14.md) on 87 pretrained models. A repeat with fresh captures and reversed image order measured **0.89%**. Median throughput was **2.50×** eager PyTorch on the RTX 3060. [YOLO26n-distill](#throughput-by-model) gained the most, moving from 659.9 to 707.7 FPS (+7.24%). YOLO11s reached 499.1 FPS.

Throughput increased on 84 of 87 models on the first pass and 81 on repeat. All 80 models using new kernels improved on the first pass and 79 did on repeat. The exception, YOLOv8n-cls, measured -0.14% on repeat and +0.43% on a longer run. The other seven models used the same kernels as before. Their timings moved slightly in both directions. Warm capture took a median **22.4 ms** longer. Among models that improved on repeat, recovering the additional setup time took an estimated median of 602 calls.

Every tested model matched its eager reference on the benchmark inputs. The [retests](#slower-and-uncertain-results) retain negative timings and the [output checks](#output-checks) describe the limits of the comparison. Coverage includes examples from YOLOv1 through YOLOv13 and YOLO26. It does not cover every fork, input shape or device.

- [All 87 model measurements](yolovfast_v115_measurements.csv) include timings, per-round changes, memory use, kernel counts and retests.
- [Additional configurations](yolovfast_v115_supplemental.csv) cover 12 initialized models and 24 layout checks.
- [Arithmetic comparisons](yolovfast_v115_capacity.csv) relate each measured replay to the card's matrix throughput.

The [raw CUDA API](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/USAGE.md#raw-pytorch-detectors-on-cuda) takes an evaluation-mode PyTorch module and a representative CUDA tensor. Capture once per model, shape, dtype, device and stream. Keep parameters fixed. The optional Tensor Core kernels require SM80 or newer and compile in memory with NVRTC.

```python
from yolovfast import capture_cuda

fast = capture_cuda(model.eval(), example)
predictions = fast(frame)
```

Timing uses batch one and GPU-resident inputs. Calls include the input copy, model forward pass and independent output copies. GPU replay excludes both copies. Neither measurement includes host preprocessing, upload, external decoding or NMS. The separate [image API](YOLOVFAST_V1_8.md#end-to-end-throughput) supports CPU, CUDA and Apple Silicon. This benchmark makes no speed claim for those pipelines.

## Throughput by model

| Model | Eager FPS | v1.14 FPS | v1.15 FPS | Gain | Repeat | GPU replay | Extra MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | 129.7 | 492.5 | 499.1 | +1.33% | +1.30% | +1.40% | +0.07 |
| YOLO11x | 53.3 | 84.8 | 85.4 | +0.64% | +0.72% | +0.67% | +0.26 |
| YOLO26s | 91.2 | 415.4 | 422.2 | +1.66% | +1.86% | +1.77% | +0.15 |
| YOLO26m | 84.8 | 195.2 | 197.5 | +1.16% | +1.05% | +1.23% | -0.54 |
| YOLOv1 Tiny | 1280.0 | 2387.4 | 2391.4 | +0.17% | -0.30% | +0.03% | +0.48 |
| YOLOv2 Tiny | 1394.7 | 2553.8 | 2553.2 | -0.02% | -0.16% | +0.03% | +0.00 |
| YOLOv3 Tiny | 1271.2 | 2280.5 | 2281.6 | +0.05% | -0.13% | +0.03% | +0.00 |
| YOLOv4 Tiny | 827.8 | 1689.2 | 1691.6 | +0.15% | -0.08% | +0.24% | +0.00 |
| YOLOv7 Tiny | 269.9 | 1297.1 | 1296.7 | -0.03% | +0.23% | +0.21% | +0.00 |
| YOLOv3-tinyu | 358.7 | 695.1 | 701.6 | +0.93% | +1.05% | +0.94% | +0.09 |
| YOLOv3u | 44.9 | 62.7 | 63.0 | +0.41% | +0.46% | +0.42% | +0.95 |
| YOLOv5n | 190.3 | 848.8 | 855.5 | +0.79% | +0.67% | +0.82% | +0.00 |
| YOLOv6n | 97.6 | 434.4 | 437.7 | +0.77% | +0.89% | +0.85% | +0.06 |
| YOLOv5nu | 156.4 | 719.9 | 736.9 | +2.36% | +2.28% | +2.54% | +0.05 |
| YOLOv8n | 177.0 | 790.6 | 807.4 | +2.12% | +2.22% | +2.14% | +0.05 |
| YOLOv9t | 50.5 | 342.0 | 354.5 | +3.67% | +3.70% | +3.73% | +0.13 |
| YOLOv9m | 69.6 | 129.0 | 130.3 | +0.98% | +1.02% | +0.95% | +0.89 |
| YOLOv10n | 112.8 | 660.4 | 696.1 | +5.41% | +5.55% | +5.82% | +0.40 |
| YOLO11n | 126.9 | 774.3 | 819.4 | +5.83% | +5.99% | +6.21% | +0.21 |
| YOLO26n | 88.9 | 657.0 | 704.5 | +7.22% | +7.06% | +7.62% | +0.42 |
| YOLO26n-distill | 93.4 | 659.9 | 707.7 | +7.24% | +7.19% | +7.73% | +0.42 |
| YOLO12s | 86.8 | 322.2 | 325.0 | +0.86% | +0.74% | +0.84% | +0.07 |
| YOLOv13n | 65.4 | 403.1 | 414.7 | +2.90% | +2.97% | +3.03% | +0.21 |
| YOLO11n-seg | 118.0 | 578.2 | 603.8 | +4.42% | +4.78% | +4.73% | +0.21 |
| YOLOv8n-cls | 426.2 | 3534.4 | 3548.4 | +0.40% | -0.14% | +0.39% | +0.00 |
| YOLO11n-cls | 289.4 | 2642.9 | 2691.7 | +1.85% | +1.50% | +1.73% | +0.00 |
| YOLO26n-cls | 286.3 | 2633.7 | 2677.0 | +1.64% | +1.77% | +1.69% | +0.00 |
| YOLO11n-pose | 117.8 | 630.0 | 648.6 | +2.95% | +3.33% | +3.10% | +0.02 |
| YOLO26n-obb | 83.6 | 619.0 | 640.1 | +3.41% | +3.47% | +3.65% | +0.04 |
| YOLO11n-grayscale | 129.5 | 769.0 | 813.5 | +5.79% | +5.96% | +6.02% | +0.21 |
| YOLOE-11s-seg | 119.2 | 146.6 | 146.5 | -0.03% | +0.06% | -0.03% | +0.00 |
| YOLOE-26n-seg | 86.1 | 214.1 | 214.2 | +0.05% | -0.03% | +0.05% | +0.00 |

## Throughput by group

| Group | Faster | Call gain | Repeat | GPU replay | Call range |
| --- | ---: | ---: | ---: | ---: | ---: |
| All pretrained | 84/87 | +0.84% | +0.89% | +0.85% | -0.03% to +7.24% |
| At least one new kernel | 80/80 | +0.93% | +0.97% | +0.95% | +0.12% to +7.24% |
| No new kernels | 4/7 | +0.05% | -0.08% | +0.03% | -0.03% to +0.17% |
| Legacy models | 5/7 | +0.15% | -0.08% | +0.21% | -0.03% to +0.79% |
| Ultralytics detectors | 59/59 | +0.86% | +0.93% | +0.85% | +0.18% to +7.24% |
| iMoonLab YOLOv13 | 4/4 | +0.33% | +0.43% | +0.37% | +0.12% to +2.90% |
| Other heads and inputs | 16/17 | +1.85% | +1.77% | +1.73% | -0.03% to +5.79% |

| Family or task | Faster | Call gain | Repeat | GPU replay | Call range |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLOv3u | 3/3 | +0.41% | +0.46% | +0.42% | +0.36% to +0.93% |
| YOLOv5u | 10/10 | +0.87% | +0.93% | +0.90% | +0.20% to +2.36% |
| YOLOv8 | 10/10 | +0.62% | +0.64% | +0.68% | +0.21% to +2.12% |
| YOLOv9 | 5/5 | +0.98% | +1.02% | +0.95% | +0.18% to +3.67% |
| YOLOv10 | 6/6 | +1.15% | +1.15% | +1.17% | +0.41% to +5.41% |
| YOLO11 | 5/5 | +0.90% | +0.88% | +0.86% | +0.64% to +5.83% |
| YOLO12 | 5/5 | +0.69% | +0.70% | +0.73% | +0.44% to +4.28% |
| YOLO26 | 15/15 | +1.05% | +1.07% | +1.10% | +0.52% to +7.24% |
| Segmentation | 3/3 | +4.42% | +4.78% | +4.73% | +1.97% to +5.36% |
| Classification | 3/3 | +1.64% | +1.50% | +1.69% | +0.40% to +1.85% |
| Pose | 3/3 | +1.90% | +2.02% | +2.10% | +1.21% to +2.95% |
| Oriented boxes | 3/3 | +3.41% | +3.47% | +3.65% | +1.40% to +3.61% |
| Grayscale | 1/1 | +5.79% | +5.96% | +6.02% | — |
| YOLOE segmentation | 1/2 | +0.01% | +0.01% | +0.01% | -0.03% to +0.05% |
| World | 2/2 | +0.67% | +0.58% | +0.73% | +0.64% to +0.71% |

Each model has equal weight. Positive changes mean higher throughput. The first pass includes eager PyTorch as a third arm. The repeat compares just the two packages. Each group reports the median change and the first-pass range. The pretrained legacy group includes five Tiny ports plus YOLOv5n and YOLOv6n.

## Rounds 69–74

| Round | Change | Faster / active | Step median | Step range | Cumulative |
| --- | --- | ---: | ---: | ---: | ---: |
| 69 | Combine 1×1 prediction and bias after rounding the product to FP16 | 76/76 | +0.59% | +0.00% to +2.27% | +0.49% |
| 70 | Mask incomplete input and output tiles in normalized 1×1 projections | 24/27 | +0.59% | -0.15% to +2.60% | +0.62% |
| 71 | Read two to four joined inputs directly in partial channel tiles | 14/14 | +2.15% | +0.16% to +2.92% | +0.69% |
| 72 | Tile 7×7, 14×14 and 28×28 classification maps, including joins | 3/3 | +1.70% | +0.38% to +1.73% | +0.74% |
| 73 | Accumulate the incomplete tile first for compatible class predictors | 19/19 | +0.55% | +0.03% to +1.50% | +0.72% |
| 74 | Reuse normalization parameters across four packed pixel positions | 56/69 | +0.11% | -0.30% to +0.53% | +0.85% |

Step medians compare successive GPU graphs on the models that ran the corresponding kernel in the final profile. The cumulative column uses all 87 models and v1.14 as its baseline. Medians across different sets do not add. Timing variation affects unchanged graphs too, including the small drop in the cumulative median in round 73.

Across one replay per model, the GPU ran 843 fewer events. No event count increased. The counts were 194 → 188 for YOLO11s, 362 → 352 for YOLO11x, 270 → 258 for YOLO26s and 276 → 264 for YOLO26m. The six rounds accounted for 522, 220, 14, 37, 24 and 478 kernel calls respectively.

### What determined the kernel choices

- Nine tile configurations were compared on 60 shapes. For a prediction layer with 128 inputs and 80 outputs on an 80×80 map, the 32×128 tile cut median time from 20.39 to 14.51 µs. Thirteen shapes showed rounding differences with the initial multiplication order. The runtime compares convolution bits against native PyTorch on the example and two generated inputs. For prediction layers it checks the result both before and after bias.
- A separate experiment with 80 input and 80 output channels found 67 differences in 81,920 values with padding at the end. Moving the last 32-channel tile to the front matched all 81,920. Rounds 70 and 73 try this order when appropriate. If neither order matches, the layer keeps the original convolution.
- Round 71 reads up to four source tensors directly when the join has no other consumer. Round 72 uses 128 threads and handles the last partial tile on small maps. In 18 isolated trials on 7×7 and 14×14 maps all tested candidates matched the reference.
- The final round tested nine combinations of vector width and spatial reuse on 26 shapes. Two channels per vector and four positions per thread reduced normalization time from 12.21 to 9.72 µs on a 160×160 map with 32 channels. The selected kernel requires a packed feature map with at least 327,680 elements and a spatial size divisible by four.
- An early YOLO26n-obb pilot caught two frames with different angle predictions in 16 checks. A one-channel convolution passed the initial probes but rounded differently on later inputs. Outputs narrower than four channels now stay on PyTorch. After that change, all 69 pilot cases across the six rounds passed on 16 inputs each. These probes cannot prove equality for all possible inputs.

## Additional configurations and layouts

| Input | Faster | Call gain | Repeat | Call range |
| --- | ---: | ---: | ---: | ---: |
| Initialized architectures | 12/12 | +2.49% | +2.49% | +0.09% to +8.97% |
| Contiguous NCHW | 11/12 | +1.49% | +1.44% | -0.06% to +5.13% |
| Canonical channels-last | 12/12 | +0.84% | +0.80% | +0.01% to +1.23% |

| Channels-last model | Round 74 calls per replay | Round 74 alone | Full package | Repeat |
| --- | ---: | ---: | ---: | ---: |
| YOLOv3-tinyu | 9 | +0.97% | +0.94% | +0.89% |
| YOLOv5nu | 11 | +0.81% | +0.64% | +0.76% |
| YOLOv8n | 12 | +1.22% | +0.95% | +1.18% |
| YOLOv9t | 11 | +0.48% | +0.39% | +0.44% |
| YOLOv10n | 20 | +1.29% | +1.23% | +1.35% |
| YOLO11s | 14 | +1.02% | +0.94% | +0.83% |
| YOLO11x | 44 | +0.46% | +0.46% | +0.51% |
| YOLO12s | 13 | +0.66% | +0.75% | +0.47% |
| YOLO26s | 14 | +1.18% | +1.18% | +1.25% |
| YOLO26m | 35 | +0.97% | +1.02% | +0.85% |
| YOLO11n-pose | 9 | +0.75% | +0.42% | +0.58% |
| YOLOE-11s-seg | 0 | — | +0.01% | +0.00% |

The initialized architectures cover YOLOv6 sizes and P2, P6 and Ghost variants. They check execution only. The other comparisons use the same 12 pretrained models with two explicit input layouts. Each has its own eager reference. Round 74 alone compares round 73 with the extracted package on four independent capture pairs. All 11 channels-last cases that ran the new kernel gained throughput in that comparison.

## Slower and uncertain results

| Model | Input | First | Repeat | Longer test |
| --- | --- | ---: | ---: | ---: |
| YOLOv1 Tiny | Standard | +0.17% | -0.30% | -0.0579% |
| YOLOv2 Tiny | Standard | -0.02% | -0.16% | -0.0070% |
| YOLOv3 Tiny | Standard | +0.05% | -0.13% | +0.0274% |
| YOLOv4 Tiny | Standard | +0.15% | -0.08% | -0.0233% |
| YOLOv7 Tiny | Standard | -0.03% | +0.23% | -0.0046% |
| YOLOv8n-cls | Standard | +0.40% | -0.14% | +0.4314% |
| YOLOE-11s-seg | Standard | -0.03% | +0.06% | +0.0337% |
| YOLOE-26n-seg | Standard | +0.05% | -0.03% | -0.0075% |
| YOLOE-11s-seg | NCHW | -0.06% | +0.08% | +0.0268% |

| Model | Round | First step gain | Longer test |
| --- | ---: | ---: | ---: |
| YOLO11n-pose | 74 | -0.30% | +0.0565% |
| YOLO11n-seg | 74 | -0.12% | +0.0329% |
| YOLO11n-obb | 74 | -0.03% | +0.0661% |
| YOLO26n-pose | 70 | -0.15% | +0.0030% |
| YOLO26n-obb | 70 | -0.04% | +0.0797% |
| YOLOv13l | 74 | -0.02% | +0.0110% |
| YOLOv10n | 74 | +0.00% | +0.1338% |
| YOLO12n | 74 | -0.11% | +0.0967% |
| YOLO11n | 74 | +0.00% | +0.1317% |
| YOLO12s | 74 | -0.01% | +0.0661% |
| YOLOv5m6u | 74 | -0.02% | +0.0449% |
| YOLOv5x6u | 74 | -0.00% | +0.0065% |
| YOLOv5xu | 70 | -0.04% | +0.0105% |
| YOLOv9e | 74 | -0.04% | +0.0008% |
| YOLOv9m | 74 | -0.11% | +0.0454% |
| YOLO26s-distill | 74 | -0.07% | +0.0559% |

Every case with less than 0.5% gain or more than 5% relative interquartile spread on either call pass or on the graph endpoints received a longer call test. This covered 29 main and 9 supplemental cases. Each used four independent capture pairs in old-first, new-first, new-first and old-first order, with 96 timed blocks of eight calls per version. The first table keeps every nonpositive first, repeat or longer estimate. Values very close to zero may round to ±0.00%.

All 22 retested main models using new kernels improved in the longer comparison (+0.153% to +0.550%). Five Darknet Tiny models and the two FP32 YOLOE models had matching ordered GPU event names and unchanged compiled SM86 code for every custom kernel they used. Their longer estimates ranged from -0.0579% to +0.0337%. Five estimates were negative. The largest drop was 0.058% for YOLOv1 Tiny. This spread gives no evidence for a speedup on those seven models.

All nine additional retests finished positive (+0.018% to +0.706%). Contiguous NCHW YOLOE-11s-seg measured −0.056% on the first pass, +0.078% on repeat and +0.027% on the longer run. This is too small to establish an improvement.

The second table shows all 16 active steps with a nonpositive initial estimate. Each retest used four capture pairs and 96 blocks of eight GPU replays per version. All 16 estimates turned positive. The longer estimates ranged from +0.0008% to +0.1338%. Some fall below 0.01%, too small to distinguish from run-to-run variation.

## Setup and memory

| Model | v1.14 warm ms | v1.15 warm ms | Warm capture Δ ms | Estimated calls to recover extra warm setup | Additional MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | 127.06 | 141.96 | +14.90 | 570 | +0.07 |
| YOLO11x | 322.05 | 369.04 | +46.99 | 557 | +0.26 |
| YOLO26s | 174.99 | 192.12 | +17.13 | 388 | +0.15 |
| YOLO26m | 216.29 | 260.51 | +44.21 | 834 | -0.54 |

The second pass measures capture after both packages have run and NVRTC has compiled the kernels. Median capture rose from 175.6 to 194.5 ms. The median of paired changes was +22.4 ms. Among 81 models faster on repeat, recovering extra warm setup required an estimated median of 602 calls. This divides extra capture time by per-call savings and rounds up. Near-zero changes make this estimate unstable. Live PyTorch allocations changed by a median of +133 KiB, ranging from -3.67 to +3.08 MiB. Allocation sizes can vary with allocator state.

In four fresh processes per version, median first capture after three eager YOLO11s forwards took 1030.4 ms on v1.14 and 1088.6 ms on v1.15. Second captures took 127.6 and 130.8 ms respectively. This includes in-process compilation with system caches left in place.

## Output checks

- The main pass compared 81,024 tensors containing 56,526,801,920 values across 11,136 model and input pairs. Both packages matched eager PyTorch in output structure, shape, dtype and values. The repeat checked another 80 calls per model. All six intermediate comparisons to v1.14 matched over 13 inputs per model.
- The supplemental checks covered 19,067,750,400 values across 4,608 model and input pairs. YOLOv6, World and YOLOE also passed 640 comparisons against eager execution with the original stride or prompt attributes restored.
- The synthetic head test tried 1,008 shapes, of which 845 selected a new kernel. All 20,280 additional random inputs matched PyTorch before and after bias, including the FP16 bit patterns. The example was zero and the extra inputs used four scales.
- On all 5,000 COCO val2017 images, YOLO11s, YOLO26s, YOLO11n-obb and YOLO26n-obb matched eager and v1.14 across 59,136,000,000 raw values. This includes the first 128 images. The OBB runs check equality only. The bundled YOLO11s image API matched on 533,745 detections in both single and batched use. Its COCO mAP50–95 was 45.922%, mAP50 was 62.581% and mAP75 was 49.555%.
- Visual inspection of four COCO scenes confirmed matching decoded boxes for YOLO11s, YOLO26s, YOLO12s and YOLOv9e at confidence 0.25 and IoU 0.45. YOLO11s and YOLO12s still missed the second zebra.
- Both versions copy the example into an aligned tensor. In a separate convolution with 64 input channels and 80 output channels, both matched eager on the aligned clone. Eager on an intentionally misaligned view differed by 20 to 28 values per frame in four trials. cuDNN can choose different reductions for different alignments. Compare with an aligned input when testing the graph.
- The CPU suite passed 1,135 tests, the focused CUDA suite passed 490 and the Apple Silicon suite passed 43. The extracted package passed standalone CPU, CUDA and Core ML checks. NVRTC compiled for 12 targets, including the optional matrix module for SM80 and above. CUDA execution was measured on SM86 only.

## Remaining headroom

| Model | Reference | GFLOPs counted | Replay ms | Effective TFLOP/s | Arithmetic estimate ms | At measured rate ms | Convolution and GEMM share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | FP16 | 21.59 | 1.9364 | 11.15 | 0.7021 | 0.7714 | 80.5% |
| YOLO11x | FP16 | 195.27 | 11.6584 | 16.75 | 6.3502 | 6.9768 | 90.3% |
| YOLO26s | FP16 | 22.78 | 2.2762 | 10.01 | 0.7406 | 0.8137 | 81.7% |
| YOLO26m | FP16 | 75.01 | 4.9300 | 15.22 | 2.4393 | 2.6801 | 88.1% |
| YOLO11n-cls | FP16 | 0.39 | 0.3612 | 1.08 | 0.0127 | 0.0140 | 66.6% |
| YOLOv3u | FP16 | 282.55 | 15.7824 | 17.90 | 9.1884 | 10.0951 | 84.1% |
| YOLOv8n | FP16 | 8.74 | 1.1750 | 7.44 | 0.2844 | 0.3124 | 74.5% |
| YOLOv13n | FP16 | 7.25 | 2.3624 | 3.07 | 0.2357 | 0.2590 | 59.6% |
| YOLOE-11s-seg | TF32 | 34.69 | 6.6488 | 5.22 | 2.2562 | 2.4789 | 60.3% |
| YOLOE-26n-seg | TF32 | 12.97 | 4.4301 | 2.93 | 0.8438 | 0.9271 | 57.3% |

The convolution and matrix counts use two operations per direct multiply-add. Across 85 FP16-input models, median effective throughput moved from 11.05 to **11.15 TFLOP/s**. The isolated FP16 matrix instruction reached **27.99 TFLOP/s** with FP32 accumulation. The median model reached 39.8% of that rate under the direct-operation count. Both YOLOE profiles contained TF32 convolutions. Their arithmetic comparison uses the separate TF32 measurement of 13.99 TFLOP/s. Those models still take FP32 inputs.

The isolated test timed six variants per precision with one to 16 independent accumulators and 40 samples each after warmup. Each warp repeated 2,048 iterations. The kernel uses the package's own FP16 product instruction or the corresponding [TF32 instruction](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma). Both use FP32 accumulators. The comparison uses the fastest median for each precision. The test checks every result and the unused output region.

The arithmetic estimates use 28 SMs and the maximum reported clock of 2,145 MHz. NVIDIA lists 512 dense FP16 fused multiply-adds per SM per cycle for GA10x with FP16 accumulation in [Table 6](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf#page=25). Applying the [GeForce ratios for FP16, FP32 accumulation and TF32](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf#page=14) gives an estimated 256 or 128 fused multiply-adds per cycle per SM for FP16 or TF32 with FP32 accumulation. That gives 30.75 and 15.38 TFLOP/s respectively. The main CSV retains the older 61.50 TFLOP/s FP16-accumulation estimate for comparison to earlier reports.

**The theoretical latency limit remains unknown.** Actual convolution algorithms can perform different amounts of work. The arithmetic estimates omit memory traffic, padding, non-matrix operations, dependency stalls, launch gaps and clock changes. The percentages are ratios of operation rates and cannot predict a realizable speedup.

Convolutions and matrix products occupied a median 75.54% of profiled GPU time. On YOLO11x they occupied 90.29%. Removing all standalone layout conversion at fixed cost for every other event would improve median throughput by 6.06%. The profiles were taken separately and event durations can include instrumentation overhead.

## Reproduction

The Linux host used a Ryzen 5 5600, RTX 3060 12 GB, PyTorch 2.11.0+cu130 and Ultralytics 8.4.230. The main inputs were the first 128 COCO val2017 images in filename order. OpenCV resized each to a square. RGB values were normalized to [0, 1] and grayscale used the first channel. The main RGB tensor has a singleton batch stride of three. Five Darknet Tiny ports used normalization folded in FP32 before casting. Weights, detection thresholds and input precision stayed fixed between packages.

Each arm was synchronized around blocks of eight calls with all outputs retained through the block. After two warmups the first pass timed 12 blocks and the repeat timed eight. The repeat reversed both capture and image order. CUDA events timed 12 blocks of four graph replays after one warmup block. Arm order rotated and reversed. Gain equals 100 × (old median time / new median time − 1). The maximum relative interquartile spread across captured main call timings, 100 × (Q3 / Q1 − 1), was 0.85%.

The `yolovfast-v1.15-benchmarks.zip` archive contains raw samples, traces summarized by kernel, hashes, trials, scripts and `REPRODUCE.md`. Running `python -I summarize.py` inside the extracted directory with NumPy installed validated the saved checks and regenerated all three committed CSVs byte for byte. The archive SHA-256 is `7e2a37307eb07fb596c81e6b8d0230c99f1cc6d16fe0b73a589db6834c90efa2`.

The `yolovfast-v1.15.zip` package grew by 3,536 bytes to 35,267,491 bytes. All eight bundled model files match v1.14 byte for byte. It ships without custom native libraries. Its SHA-256 is `fac3933b2d05d853b8d29c9a7ee8a3343968f977e207a38577a5085c9b8bca13`.
