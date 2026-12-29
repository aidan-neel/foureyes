# yolovfast 1.17 benchmark

Six rounds improved median throughput by **3.00%** over [v1.16](YOLOVFAST_V1_16.md) across **87 pretrained models** on an RTX 3060. In the longer comparison 84 ran faster, including all 83 that used a new path. Of those 83, 82 improved in all four capture pairs. The three small declines are [reported below](#slower-and-uncertain-results). The first pass measured a median **2.54×** the throughput of eager PyTorch.

The [release](https://github.com/aidan-neel/foureyes/releases/tag/yolovfast-v1.17) includes one inference ZIP for Apple Silicon Core ML and NVIDIA CUDA with CPU fallback. We verified automatic backend selection on Apple M2, RTX 3060 and Linux with CUDA hidden. A YOLO11s folder exported on the M2 with both formats also ran on CUDA without conversion. See the [package guide](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/USAGE.md) for portable export and the bundled `speedup()` image detector.

The throughput results apply to **batch-one raw PyTorch inference on CUDA** using `capture_cuda`. Each call copies a GPU-resident input, replays a static graph and clones its outputs. Timing excludes image preparation on the host, host-to-device upload, external decoding and NMS. The image API and Mac backend have separate functional checks. Results vary with the device, weights, input format and software versions.

- [All 87 models](yolovfast_v117_measurements.csv) with gains by round, pair results, allocation and timing data
- [36 additional cases](yolovfast_v117_supplemental.csv) with initialized networks and alternate layouts
- [Arithmetic comparisons](yolovfast_v117_capacity.csv) with operation counts and isolated matrix rates

## Throughput by model

The longer run uses 96 timed blocks per version. Each pair starts with fresh captures of both versions. The pair count shows how often v1.17 had lower median latency. The first and repeat passes are independent shorter runs. The GPU replay column excludes both the input copy and output clones.

| Model | v1.16 FPS | v1.17 FPS | Longer run | Faster pairs | First | Repeat | GPU replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | 497.72 | 510.80 | +2.63% | 4/4 | +2.49% | +2.61% | +2.53% |
| YOLO11x | 84.99 | 85.38 | +0.45% | 4/4 | +0.54% | +0.51% | +0.51% |
| YOLO26s | 419.63 | 438.27 | +4.44% | 4/4 | +4.46% | +4.39% | +4.65% |
| YOLO26m | 197.42 | 200.40 | +1.51% | 4/4 | +1.44% | +1.43% | +1.51% |
| YOLOv1 Tiny | 2386.20 | 2392.66 | +0.27% | 4/4 | +0.27% | -0.18% | +0.31% |
| YOLOv2 Tiny | 2538.84 | 2536.87 | -0.08% | 2/4 | +0.13% | -0.18% | +0.21% |
| YOLOv3 Tiny | 2275.49 | 2273.51 | -0.09% | 2/4 | +0.27% | -0.07% | +0.39% |
| YOLOv4 Tiny | 1680.89 | 1701.11 | +1.20% | 4/4 | +1.36% | +1.04% | +1.25% |
| YOLOv7 Tiny | 1294.46 | 1306.57 | +0.94% | 4/4 | +0.88% | +0.97% | +0.92% |
| YOLOv3-tinyu | 699.35 | 703.53 | +0.60% | 4/4 | +0.53% | +0.86% | +0.63% |
| YOLOv3u | 62.95 | 63.46 | +0.80% | 4/4 | +0.78% | +0.77% | +0.79% |
| YOLOv5n | 857.62 | 902.38 | +5.22% | 4/4 | +5.26% | +5.17% | +5.57% |
| YOLOv6n | 437.12 | 449.96 | +2.94% | 4/4 | +2.97% | +2.97% | +3.09% |
| YOLOv5nu | 736.66 | 772.13 | +4.81% | 4/4 | +5.05% | +4.80% | +5.26% |
| YOLOv8n | 806.33 | 872.12 | +8.16% | 4/4 | +7.91% | +8.30% | +8.47% |
| YOLOv9t | 354.68 | 382.98 | +7.98% | 4/4 | +7.94% | +7.96% | +8.22% |
| YOLOv9m | 130.40 | 132.91 | +1.93% | 4/4 | +1.96% | +1.99% | +2.02% |
| YOLOv10n | 697.85 | 744.38 | +6.67% | 4/4 | +6.63% | +6.76% | +7.32% |
| YOLOv10x | 70.59 | 74.66 | +5.77% | 4/4 | +5.76% | +5.82% | +5.81% |
| YOLOv8n-oiv7 | 550.12 | 578.32 | +5.13% | 4/4 | +5.07% | +5.12% | +5.82% |
| YOLO11n | 822.27 | 879.27 | +6.93% | 4/4 | +7.20% | +6.86% | +7.58% |
| YOLO26n | 708.56 | 745.52 | +5.22% | 4/4 | +5.36% | +5.18% | +5.72% |
| YOLO12s | 323.75 | 332.92 | +2.83% | 4/4 | +2.91% | +2.70% | +2.94% |
| YOLOv13n | 414.20 | 414.29 | +0.02% | 2/4 | -0.08% | -0.08% | -0.08% |
| YOLO11n-seg | 600.39 | 638.89 | +6.41% | 4/4 | +6.29% | +6.72% | +6.78% |
| YOLOv8n-cls | 3540.87 | 3970.38 | +12.13% | 4/4 | +12.40% | +12.48% | +12.84% |
| YOLO11n-cls | 2683.90 | 2854.27 | +6.35% | 4/4 | +6.26% | +6.35% | +6.43% |
| YOLO26n-cls | 2690.39 | 2856.26 | +6.17% | 4/4 | +6.34% | +6.32% | +6.46% |
| YOLO11n-pose | 652.82 | 689.57 | +5.63% | 4/4 | +5.28% | +5.54% | +5.48% |
| YOLO26n-obb | 643.46 | 680.04 | +5.68% | 4/4 | +5.64% | +5.45% | +5.91% |
| YOLO11n-grayscale | 818.38 | 870.54 | +6.37% | 4/4 | +6.54% | +6.80% | +6.87% |
| YOLOE-11s-seg | 153.53 | 153.48 | -0.03% | 1/4 | +0.07% | +0.03% | +0.03% |
| YOLOE-26n-seg | 223.13 | 223.14 | +0.01% | 2/4 | -0.08% | +0.05% | -0.07% |

## Throughput by group

Each model has equal weight in the median. The family rows cover the Ultralytics detector cohort. Task rows cover the other heads and inputs. Legacy ports and iMoonLab models have separate totals.

| Group | Faster on longer run | First | Repeat | Longer run | GPU replay | Longer run range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All pretrained | 84/87 | +3.02% | +3.03% | +3.00% | +3.09% | -0.09% to +12.13% |
| At least one change active | 83/83 | +3.13% | +3.21% | +3.22% | +3.20% | +0.02% to +12.13% |
| No change active | 1/4 | +0.10% | -0.02% | -0.06% | +0.12% | -0.09% to +0.01% |
| Legacy models | 5/7 | +0.88% | +0.97% | +0.94% | +0.92% | -0.09% to +5.22% |
| Ultralytics detectors | 59/59 | +3.02% | +3.03% | +3.00% | +3.07% | +0.07% to +8.16% |
| iMoonLab YOLOv13 | 4/4 | +0.09% | +0.14% | +0.15% | +0.12% | +0.02% to +0.21% |
| Other heads and inputs | 16/17 | +6.26% | +6.32% | +6.17% | +6.43% | -0.03% to +12.13% |

| Family or task | Faster on longer run | First | Repeat | Longer run | GPU replay | Longer run range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv3u | 3/3 | +0.78% | +0.78% | +0.79% | +0.79% | +0.60% to +0.80% |
| YOLOv5u | 10/10 | +3.40% | +3.39% | +3.41% | +3.53% | +0.86% to +4.81% |
| YOLOv8 | 10/10 | +4.31% | +4.30% | +4.28% | +4.40% | +0.98% to +8.16% |
| YOLOv9 | 5/5 | +2.12% | +2.12% | +2.11% | +2.20% | +1.56% to +7.98% |
| YOLOv10 | 6/6 | +4.22% | +4.29% | +4.26% | +4.32% | +0.07% to +6.67% |
| YOLO11 | 5/5 | +1.44% | +1.40% | +1.37% | +1.44% | +0.45% to +6.93% |
| YOLO12 | 5/5 | +1.08% | +1.07% | +1.02% | +1.06% | +0.34% to +3.69% |
| YOLO26 | 15/15 | +1.44% | +1.30% | +1.39% | +1.51% | +0.42% to +5.38% |
| Segmentation | 3/3 | +6.29% | +6.72% | +6.41% | +6.78% | +5.55% to +7.39% |
| Classification | 3/3 | +6.34% | +6.35% | +6.35% | +6.46% | +6.17% to +12.13% |
| Pose | 3/3 | +5.28% | +5.54% | +5.63% | +5.48% | +3.30% to +6.41% |
| Oriented boxes | 3/3 | +6.90% | +7.40% | +6.93% | +7.05% | +5.68% to +8.38% |
| Grayscale | 1/1 | +6.54% | +6.80% | +6.37% | +6.87% | — |
| YOLOE segmentation | 1/2 | 0.00% | +0.04% | -0.01% | -0.02% | -0.03% to +0.01% |
| World | 2/2 | +0.82% | +0.87% | +0.83% | +0.83% | +0.78% to +0.88% |

## Rounds 81–86

The new path reshapes eligible 3×3 convolutions by inserting a dimension of length one. This lets cuDNN select other kernels without resampling the image. The code checks the output strides and FP16 bits before activation using the actual filters, the example input and two generated probes. Failed candidates fall back to the previous 2D path. Selection depends on layer shape and layout.

These six rounds require FP16, compute capability 8.6, cuDNN 9.19.0 and cuDNN benchmarking disabled. Other configurations retain the earlier implementation. We counted 849 selected convolutions across 83 pretrained models.

Each step compares the replay of two adjacent builds on the models where that step ran. Cumulative results compare each build with v1.16 on all 87. Differences between medians include timing variation. They cannot be added to obtain the overall gain.

| Round | Change | Faster / active | Step median | Step range | Cumulative |
| --- | --- | ---: | ---: | ---: | ---: |
| 81 | Pack narrow 3×3 filters with a singleton spatial axis | 65/69 | +0.52% | -0.03% to +7.48% | +0.33% |
| 82 | Use wider 3×3 kernels on backbone feature maps | 25/25 | +0.79% | +0.13% to +3.66% | +1.07% |
| 83 | Select exact stride-two downsampling kernels | 68/69 | +1.05% | -0.06% to +5.74% | +1.61% |
| 84 | Keep 160-channel layers in native plane order | 5/5 | +4.14% | +2.76% to +5.54% | +3.13% |
| 85 | Tune singleton stride and pixel-order dispatch | 10/11 | +0.30% | -0.01% to +1.24% | +3.12% |
| 86 | Keep bias, LeakyReLU and pooling fused in Tiny networks | 3/3 | +0.87% | +0.29% to +1.28% | +3.09% |

## Additional configurations and layouts

These 36 cases are separate from the pretrained results. We measured 12 initialized networks and 12 trained models with each of two explicit tensor layouts. The standard RGB inputs and explicit channels-last tensors have different batch strides. Every layout uses its own eager reference. The isolated round 85 column comes from four additional pairs per model.

| Input | Faster on longer run | First | Repeat | Longer run | Longer run range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initialized architectures | 12/12 | +1.63% | +1.67% | +1.69% | +0.65% to +6.58% |
| Contiguous NCHW | 11/12 | +3.57% | +3.54% | +3.64% | -0.05% to +8.14% |
| Canonical channels-last | 11/12 | +1.79% | +1.81% | +1.70% | -0.01% to +3.11% |

| Channels-last model | Round 85 alone | First | Repeat | Longer run |
| --- | ---: | ---: | ---: | ---: |
| YOLOv3-tinyu | -0.04% | +0.66% | +0.76% | +0.64% |
| YOLOv5nu | +0.36% | +2.56% | +2.51% | +2.66% |
| YOLOv8n | +0.42% | +3.46% | +2.95% | +3.11% |
| YOLOv9t | +0.17% | +2.07% | +2.09% | +2.13% |
| YOLOv10n | +0.02% | +2.20% | +2.15% | +2.28% |
| YOLO11s | +0.07% | +1.50% | +1.64% | +1.42% |
| YOLO11x | +0.03% | +0.44% | +0.44% | +0.45% |
| YOLO12s | +0.02% | +2.11% | +1.97% | +1.98% |
| YOLO26s | +0.02% | +2.93% | +2.98% | +2.90% |
| YOLO26m | -0.04% | +1.04% | +0.79% | +0.95% |
| YOLO11n-pose | +0.26% | +1.09% | +1.17% | +1.14% |
| YOLOE-11s-seg | +0.01% | +0.09% | +0.01% | -0.01% |

## Slower and uncertain results

The table lists every nonpositive wall-time comparison. The longer run measured three declines on the standard inputs. All three occurred on unchanged paths. Independent profiling found identical ordered event names for both versions on all four unchanged paths. Small differences here are comparable to run-to-run variation. YOLOv13n improved in just two of four pairs.

| Model | Input | First | Repeat | Longer test |
| --- | --- | ---: | ---: | ---: |
| YOLOv1 Tiny | Standard | +0.27% | -0.18% | +0.2707% |
| YOLOv2 Tiny | Standard | +0.13% | -0.18% | -0.0778% |
| YOLOv3 Tiny | Standard | +0.27% | -0.07% | -0.0868% |
| YOLOE-11s-seg | Standard | +0.07% | +0.03% | -0.0340% |
| YOLOE-26n-seg | Standard | -0.08% | +0.05% | +0.0065% |
| YOLOv13n | Standard | -0.08% | -0.08% | +0.0224% |
| YOLOv10m | Standard | -0.05% | +0.10% | +0.0696% |
| YOLOE-11s-seg | NCHW | -0.06% | +0.07% | -0.0468% |
| YOLOE-11s-seg | Channels-last | +0.09% | +0.01% | -0.0064% |

We retested every active step that tied or lost in the initial replay comparison. Four pairs of captures and 96 timed blocks per version gave the results below. The first measurements remain in the round statistics.

| Model | Round | First step gain | Longer test |
| --- | ---: | ---: | ---: |
| YOLOv13n | 81 | +0.00% | +0.0543% |
| YOLOv5m6u | 81 | -0.03% | +0.0866% |
| YOLOv5mu | 81 | -0.02% | +0.0402% |
| YOLOv8m | 81 | -0.01% | +0.0431% |
| YOLOv8s | 83 | -0.06% | +0.1825% |
| YOLOv8x-oiv7 | 85 | -0.01% | +0.0344% |

## Setup and memory

Reuse the captured model across frames. Warm capture took a median 4.19 ms longer across the 87 models. The median increase in live PyTorch allocations was 0.046 MiB. The estimated number of calls to recover setup cost divides positive setup overhead by the per-call time saved. Small measured differences make these estimates unstable. An empty estimate means there was no measured saving.

Across four fresh processes per build, first capture on YOLO11s took 1,173 ms with v1.16 and 1,230 ms with v1.17. This includes first-use compilation with system caches intact. Warm captures in the table exclude first-use compilation.

| Model | v1.16 warm ms | v1.17 warm ms | Warm capture Δ ms | Estimated calls to recover extra warm setup | Additional MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | 135.55 | 139.10 | +3.55 | 69 | +1.12 |
| YOLO11x | 340.15 | 346.07 | +5.92 | 112 | +0.00 |
| YOLO26s | 200.50 | 203.44 | +2.94 | 30 | +1.81 |
| YOLO26m | 226.88 | 227.10 | +0.22 | 3 | +1.31 |
| YOLOE-11s-seg | 139.40 | 143.11 | +3.71 | — | +0.00 |
| YOLOE-26n-seg | 183.08 | 189.76 | +6.69 | 23057 | +0.00 |
| YOLOv8n-oiv7 | 107.90 | 111.07 | +3.17 | 36 | +0.01 |
| YOLOv10x | 317.73 | 336.09 | +18.36 | 24 | +0.30 |

## Remaining headroom

Convolution and matrix multiplication took a median 77.01% of profiled GPU time. Removing all standalone layout conversions while holding every other cost fixed would improve median throughput by about 4.88%. Actual kernels may still have to do that work. These measurements do not establish a theoretical minimum latency.

| Model | Reference | GFLOPs counted | Replay ms | Effective TFLOP/s | Arithmetic estimate ms | At measured rate ms | Convolution and GEMM share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | FP16 | 21.59 | 1.8787 | 11.49 | 0.7021 | 0.7706 | 81.4% |
| YOLO11x | FP16 | 195.27 | 11.5935 | 16.84 | 6.3502 | 6.9702 | 90.3% |
| YOLO26s | FP16 | 22.78 | 2.1652 | 10.52 | 0.7406 | 0.8130 | 82.5% |
| YOLO26m | FP16 | 75.01 | 4.8495 | 15.47 | 2.4393 | 2.6775 | 88.6% |
| YOLO11n-cls | FP16 | 0.39 | 0.3402 | 1.15 | 0.0127 | 0.0140 | 71.7% |
| YOLOv3u | FP16 | 282.55 | 15.7011 | 18.00 | 9.1884 | 10.0855 | 84.3% |
| YOLOv8n | FP16 | 8.74 | 1.0776 | 8.11 | 0.2844 | 0.3121 | 76.0% |
| YOLOv13n | FP16 | 7.25 | 2.3642 | 3.07 | 0.2357 | 0.2587 | 59.6% |
| YOLOE-11s-seg | TF32 | 34.69 | 6.3194 | 5.49 | 2.2562 | 2.4773 | 64.6% |
| YOLOE-26n-seg | TF32 | 12.97 | 4.2422 | 3.06 | 0.8438 | 0.9265 | 60.4% |

The arithmetic estimates use 28 SMs and the maximum reported clock of 2,145 MHz. NVIDIA lists 512 dense FP16 fused multiply-adds per SM per cycle for GA10x with FP16 accumulation in [Table 6](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf#page=25). Applying the [GeForce ratios for FP16, FP32 accumulation and TF32](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf#page=14) gives an estimated 256 or 128 fused multiply-adds per cycle per SM for FP16 or TF32 with FP32 accumulation. That gives 30.75 and 15.38 TFLOP/s respectively. The main CSV retains the older 61.50 TFLOP/s FP16-accumulation estimate for comparison to earlier reports.

The isolated matrix benchmark reached 28.02 TFLOP/s for FP16 and 14.00 TFLOP/s for TF32 with FP32 accumulation. The two estimates in milliseconds divide the direct operation counts by the theoretical rate and the measured rate respectively. Convolution algorithms can perform different amounts of work. Full models also include memory traffic, dependencies, launch overhead and other operations.

## Output checks

We compared v1.16, v1.17 and eager PyTorch on 128 COCO val2017 inputs per pretrained model. All 81,024 output tensors matched in structure, shape, dtype and value across 56,526,801,920 elements. Repeats and longer paired checks found no differences. The 36 extra cases added 19,067,750,400 elements in their first pass.

Across 81 synthetic convolution cases, 63 selected a new path. The 2,016 extra probes checked 1,065,025,536 values and found no changes in FP16 bits or output strides. Real inputs can select different cuDNN algorithms when alignment changes. In a separate test a deliberately misaligned eager view changed 20 to 28 values per frame. Both versions agreed with the aligned eager clone. Finite comparisons cannot guarantee equality on every possible input.

On all 5,000 COCO val2017 images, the raw outputs of YOLO11s, YOLO26s, YOLO11n-obb, YOLO26n-obb, YOLOE-11s-seg and YOLOE-26n-seg matched eager PyTorch and v1.16. These checks covered 120,832,000,000 values, including the original 128 images per model. Four detection models also agreed after a separate CPU postprocessor on four example images.

The bundled YOLO11s image detector returned identical arrays for v1.16, v1.17 and v1.17 sequence inference on all 5,000 images on CUDA. At confidence 0.001, NMS IoU 0.7 and at most 300 detections, it returned 533,745 predictions. COCO evaluation at 100 detections per image gave **45.92% mAP50–95** and **62.58% mAP50**.

At default settings we compared the same 128 images on each backend against both the last published v1.2 ZIP and the v1.16 benchmark build. Each backend kept identical output arrays across all three versions. Apple M2 Core ML returned 780 boxes and Linux CUDA and CPU each returned 774. Different backends can produce different scores and detections. Windows was not tested.

## Reproduction

The test system ran Linux on a Ryzen 5 5600 with an RTX 3060 12 GB, PyTorch 2.11.0+cu130 and Ultralytics 8.4.230. The main sweep used the first 128 COCO val2017 images in filename order. We resized and normalized the images to each model's expected input. Tiny ports used 416 or 448 pixels, classifiers 224 and the other models 640. Both YOLOE segmentation models used FP32 and all others used FP16.

Each wall-time block synchronized around eight calls with outputs retained. After two warmup blocks we timed 12 blocks on the first pass and eight in reversed order on repeat. The longer run balanced capture order across four pairs with 24 measured blocks per pair and 832 output comparisons per model. Replay timing used CUDA events around four replays per block over 12 measured blocks, rotating and reversing the seven build orders. Concurrent host work can affect wall times.

Download `yolovfast-v1.17-benchmarks.zip` from the release. It contains samples, scripts, input hashes, intermediate commit IDs and `REPRODUCE.md`. Run `python -I summarize.py` in the extracted directory with NumPy to check the saved results and rebuild all three CSV files. The archive excludes weights and images. Its SHA-256 is `c24cf86cc1b99bfcc72ad25a80f71b380d8a2eb8406755ff90538e0a4744c731`.

The inference ZIP is 35,273,484 bytes. Its SHA-256 is `b6d8ff7c19033358d7c24fdd727e093595a36464d076290bbae72e766ec4f2c9`. All eight bundled model files match the measured v1.16 package. The final ZIP adds portable export, directory lookup and guide changes to the timed build. The raw capture code and kernel sources match the timed build byte for byte. We ran the 5,000-image checks with the final package.
