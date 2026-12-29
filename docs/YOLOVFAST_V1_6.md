# yolovfast 1.6 benchmark

[See the v1.7 CUDA benchmark](YOLOVFAST_V1_7.md) for rounds 23–27 and paired single-frame and grouped throughput.

On an RTX 3060, **all 59 pretrained detectors** processed eight-frame groups faster than [v1.5](YOLOVFAST_V1_5.md) at both source sizes. Median throughput rose **15.52% at 720p and 37.02% at 4K**. Single calls on CUDA gained about 2.4%. Median grouped gains were **+8.97% on the Apple M2 at 4K** and **+67.59% on the Ryzen 5 5600 at 720p**. The [359-row CSV](yolovfast_v16_measurements.csv) preserves the first measurements and all follow-ups separately.

## Using the faster path

```python
from yolovfast import speedup

with speedup("yolo26s.pt") as detector:
    results = detector.detect_many(frames, bgr=True)
```

Pass a finite iterable of OpenCV frames. Omit `bgr=True` for RGB. Each input gets its own detection array in order, even when dimensions change. The call returns after the last frame. Use short groups for video and keep `detect_rgb` or `detect_bgr` for an immediate result from one frame. The network batch size stays at one. See the [usage guide](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/USAGE.md#sequences-of-images) for backend choices.

## Throughput by platform

Each FPS change compares paired calls on the same hardware, model and images. Single and grouped gains use v1.5 single calls as the baseline. The last column isolates the effect of grouping in v1.6. The first runs used independent detector instances.

| Hardware | Source | Single FPS gain | Single wins | Grouped FPS gain | Grouped wins | Grouped vs v1.6 single |
|---|---|---:|---:|---:|---:|---:|
| RTX 3060 | 1280×720 | +2.39% | 58/59 | +15.52% | 59/59 | +12.62% |
| RTX 3060 | 3840×2160 | +2.44% | 54/59 | +37.02% | 59/59 | +33.64% |
| Apple M2 | 1280×720 | −0.25% | 28/59 | +3.34% | 55/59 | +3.43% |
| Apple M2 | 3840×2160 | −0.02% | 29/59 | +8.97% | 57/59 | +8.09% |

The Ryzen 5 5600 comparison used **four** 720p frames per group, three PyTorch threads and all 59 pretrained detectors. It measured v1.5 single calls against v1.6 groups. The median change was **+67.59%** with 59/59 faster. Individual changes ranged from +30.12% to +81.65%. YOLO11s measured 8.72 → 14.18 FPS.

### Selected detectors

Each cell gives FPS for **v1.5 single → v1.6 single → v1.6 grouped**. All models run at 640×640. Source sizes include the cost of resizing the original frame.

| Detector | RTX 3060 720p | RTX 3060 4K | M2 720p | M2 4K |
|---|---:|---:|---:|---:|
| YOLO11s | 309.7 → 319.6 → 412.2 | 213.8 → 227.8 → 381.0 | 249.3 → 251.9 → 270.3 | 216.5 → 224.6 → 270.1 |
| YOLO11x | 68.4 → 69.4 → 73.5 | 62.1 → 62.6 → 72.2 | 37.3 → 37.5 → 37.8 | 35.5 → 35.9 → 36.5 |
| YOLO26s | 280.3 → 289.2 → 383.0 | 181.5 → 171.4 → 328.4 | 247.1 → 245.5 → 267.3 | 221.6 → 221.4 → 250.5 |
| YOLO26m | 149.1 → 157.3 → 180.3 | 117.2 → 117.8 → 171.2 | 92.5 → 92.9 → 96.1 | 88.0 → 86.8 → 90.1 |

### All pretrained families

The table gives median FPS gains over v1.5 with eight 4K frames on CUDA and Core ML and four 720p frames on CPU. Each checkpoint gets equal weight, including the Open Images, distillation and Objects365 variants.

| Family | Checkpoints | RTX 3060 4K | Apple M2 4K | Ryzen 5 5600 720p |
|---|---:|---:|---:|---:|
| YOLOv3u | 3 | +16.77% | +5.02% | +71.02% |
| YOLOv5u including P6 | 10 | +49.29% | +14.95% | +72.84% |
| YOLOv8 | 10 | +37.30% | +12.36% | +73.24% |
| YOLOv9 | 5 | +27.38% | +8.03% | +72.27% |
| YOLOv10 | 6 | +35.58% | +13.25% | +64.45% |
| YOLO11 | 5 | +36.19% | +12.80% | +62.36% |
| YOLO12 | 5 | +26.60% | +9.74% | +65.27% |
| YOLO26 | 15 | +37.02% | +5.96% | +58.33% |

## Rounds 18–22

### 18 and 19. Less work inside each CUDA graph

| Cumulative graph | Median ms | Median step gain in FPS | Faster vs previous step |
|---|---:|---:|---:|
| v1.5 | 5.677 | — | — |
| 18. Compute SiLU after the packed bias add | 5.602 | +1.91% | 59/59 |
| 19. Gather selected rows directly from the head tensors | 5.559 | +0.29% | 57/59 |

The combined graph gain was **+2.19%**, ranging from +0.41% to +7.34%. Step 19 alone measured −0.87% for YOLO11s and −0.01% for YOLO26m-distill. Both finished ahead of v1.5.

- **18.** The bias sum still rounds to FP16. The kernel evaluates SiLU in FP32 and rounds the result to FP16. At setup, it compares all 65,536 half input bit patterns with PyTorch, accepting matching NaNs. A mismatch selects the previous exact table. The faster `__expf` alternative changed two results on this GPU and was discarded.
- **19.** A kernel reads boxes and class scores for the selected anchors across up to four FP16 channels-last feature levels. This avoids concatenating every level twice. The PyTorch fallback handles incompatible layouts. When more than 128 anchors qualify, the runtime gathers all qualifying rows from the original inference.

### 20–22. Overlap work across frames

- **20. CUDA** uploads the next frame while the previous graph runs and decodes the previous result during the next replay. It uses one model and copies indices before the pinned buffer is overwritten. Median gains over v1.6 single calls were **+12.62% at 720p and +33.64% at 4K**.
- **21. Core ML** prepares the next frame on a second surface while one worker runs prediction and decoding. The model and outputs are shared. The additional surface and any Metal upload storage last until close. At 4K, a second upload buffer costs 7.91 MiB. Median gains over v1.6 single calls were **+3.43% at 720p and +8.09% at 4K**.
- **22. CPU** runs two forwards with separate inputs and shared read-only weights only when there are at least four available logical CPUs per PyTorch intra-op thread. Other configurations run sequentially. An eight-frame pilot on YOLO11s gained 30.54% at three threads. Forcing concurrent execution at six threads lost 21.67% on the same 12 logical CPUs. The package leaves PyTorch thread settings alone.

**Memory on CUDA.** For YOLO11s, 11x, 26s and 26m at both resolutions, grouped and single v1.6 calls had identical live and peak PyTorch GPU allocation sizes. Live memory fell by 128 KiB from v1.5. Peaks stayed the same or fell by 128 KiB. Pinned upload sizes were unchanged, and live GPU allocations returned to baseline after release. This excludes driver and cache reservations.

We also tested replacing 1×1 convolutions with matrix multiplies. Nine of 135 tested model and shape combinations produced different values. CPU channels-last execution changed all nine YOLO11s output tensors in a trial, and TorchScript inference optimization changed one YOLO26s tensor. None of these changes shipped.

## Slowdowns and repeatability

The first CUDA and M2 runs used six blocks of eight frames per checkpoint and source size. Whenever v1.6 single calls trailed v1.5 or grouping trailed either single mode, a second run reversed load order and used 12 blocks. On the M2 this retest shared a Core ML instance and its input preparation between versions to reduce scheduling differences.

Six CUDA single-frame cases were initially slower. Two remained below v1.5 on the first retest, YOLOv5lu at 720p (−0.51%) and YOLO26l-distill at 4K (−2.58%). Repeating all six for 48 blocks gave the following FPS changes. Grouping was faster in every CUDA comparison.

| Detector | Source | First | 12 blocks | 48 blocks |
|---|---:|---:|---:|---:|
| YOLO26l-distill | 3840×2160 | −2.21% | −2.58% | +1.59% |
| YOLO26l-objv1-150 | 3840×2160 | −0.30% | +1.20% | +1.97% |
| YOLO26s | 3840×2160 | −5.56% | +2.85% | +2.90% |
| YOLOv5lu | 1280×720 | −0.0001% | −0.51% | +1.98% |
| YOLOv5m6u | 3840×2160 | −2.59% | +0.54% | +2.04% |
| YOLOv8s | 3840×2160 | −0.75% | +0.63% | +0.49% |

On the M2, 64 of 118 comparisons met the retest condition. Single calls trailed v1.5 in 61 first runs, and 30 of those were still slower in the shared retest. Only YOLOv9e at 4K trailed v1.5 in both grouped runs (−0.83% initially and −0.75% on retest). It beat the v1.6 single path both times. The table shows every grouped slowdown against either single-frame baseline in either test.

| Detector | Source | Grouped vs v1.5 | Shared retest | Grouped vs v1.6 single | Shared retest |
|---|---:|---:|---:|---:|---:|
| YOLO11n | 1280×720 | +57.31% | +13.45% | −20.57% | +15.47% |
| YOLO26n | 1280×720 | +7.55% | −0.24% | +12.01% | −3.36% |
| YOLO26n-objv1-150 | 1280×720 | −25.07% | +3.45% | −28.16% | +4.96% |
| YOLO26n-objv1-150 | 3840×2160 | −9.38% | +83.57% | +86.82% | +43.91% |
| YOLO26x | 3840×2160 | +2.20% | −9.11% | +2.53% | +5.12% |
| YOLOv3u | 1280×720 | −0.98% | +0.33% | +0.77% | −0.37% |
| YOLOv8l | 1280×720 | +2.01% | −0.28% | +3.18% | +0.14% |
| YOLOv8m-oiv7 | 3840×2160 | +28.24% | +9.34% | −23.71% | +8.82% |
| YOLOv8s-oiv7 | 1280×720 | −3.71% | +0.04% | −0.59% | +0.04% |
| YOLOv9e | 1280×720 | −0.42% | +0.03% | +0.76% | +1.24% |
| YOLOv9e | 3840×2160 | −0.83% | −0.75% | +2.36% | +0.43% |

The tables retain first-run medians. Absolute rates vary across runs, particularly when Core ML schedules separate instances. Shared machine load also affects timings. Small differences can be noise. The improvements apply to the tested groups and devices. Individual frame latency can still increase.

## Accuracy and scope

- **YOLO11s on CUDA.** Both v1.6 APIs matched all 533,745 predictions from v1.5 on the complete 5,000-image COCO val2017 set. The evaluator scored the identical predictions once, giving **45.922% mAP50–95**, 62.581% AP50 and 49.555% AP75. Confidence was 0.001, IoU 0.70, max_det 300 and evaluator max_dets 100. The overflow path ran on 3,484 frames.
- **CUDA stress tests.** Twelve checkpoints matched 35,499 boxes in 960 comparisons at confidence 0.01, including 301 overflows. All 768 input comparisons matched across RGB and BGR, accelerated and fallback resizing. The graph checks matched 6,516 trained and 1,512 initialized raw output tensors, candidate IDs and the valid gathered rows.
- **M2.** YOLO11s matched all 25,568 boxes across 1,000 images at confidence 0.01. Both APIs handled eight alternating source sizes, including 4K, odd dimensions and exact 3× sampling.
- **CPU, CUDA and Core ML.** The first comparisons matched 30,124 boxes in 5,015 pretrained model and frame pairs, counting each reference once. CPU covered five source sizes per detector. Twelve additional initialized configurations passed 540 CPU and CUDA comparisons. These included YOLOv6 YAML models, P2, P6 and Ghost variants. They emitted no boxes and are excluded from the speed summaries.
- **Raw CUDA replay.** The [capture API](YOLOVFAST_V1_5.md#round-17-raw-cuda-replay-for-other-model-families) matched eager PyTorch on 28 pretrained checkpoints across 3,584 image and model pairs. All 21,760 tensors and 8,288,107,520 values matched. This covers v1–v4 and v7 Tiny benchmark ports, upstream v5n and v6n, four iMoonLab YOLOv13 models, and 17 pose, segmentation, oriented box, classification, World, YOLOE and grayscale models. Both YOLOE checks used FP32 with the default zero prompt. These tests cover raw tensors only. `speedup` still requires a supported three-channel Ultralytics detector. The package has no Darknet loader.

## Remaining headroom

Across all 59 trained models, the ratio of independently timed CUDA graph replay to end-to-end time per frame rose from **85.6% to 96.6% at 720p** and **69.6% to 93.8% at 4K** when switching from v1.6 single calls to groups. Overlap makes these approximate ratios. They estimate how much of each frame’s processing time is spent in the graph. They cannot establish a hardware ceiling.

In separate profiles of six warmed replays per detector, kernels labeled as convolution or matrix multiplication took a median **70.18%** of summed GPU event time. Packed bias and SiLU took **13.48%**, and channel joins took **3.03%**. Direct row gathering ran on 58 graphs. YOLOv9e used the PyTorch fallback. Kernel names provide an approximate breakdown and profiling adds overhead. The graph times below use independent CUDA events.

| Detector | v1.5 graph ms | After 18 | After 19 | Idealized arithmetic ms |
|---|---:|---:|---:|---:|
| YOLO11s | 2.342 | 2.269 | 2.289 | 0.351 |
| YOLO11x | 13.596 | 13.426 | 13.398 | 3.175 |
| YOLO26s | 2.558 | 2.471 | 2.469 | 0.340 |
| YOLO26m | 5.437 | 5.355 | 5.345 | 1.113 |

Counting direct convolution and matrix multiplication at two operations per multiply-add gives a median 11.58 → 11.90 effective TFLOP/s and a maximum 18.65 TFLOP/s for v1.6. The [optimistic 61.50 TFLOP/s reference](YOLOVFAST_BENCHMARKS.md#remaining-headroom) assumes dense FP16 arithmetic at maximum clock. It ignores memory traffic, other operations, synchronization, accumulator precision and algorithm changes. The M2 uses several execution units with runtime scheduling. The achievable limits on both platforms remain open.

## Reproduction

Use the benchmark ZIP's `REPRODUCE.md` for the exact commands. Running `python summarize.py` with NumPy rebuilds the CSV from the archived samples. Source revisions are `0099cab` for v1.5, `162e45e` for round 18, `af9a489` for the CUDA sweep, `91d666c` for the M2 sweep and `3923e19` for the final package. Final package checks cover the controls, CPU runs, full COCO, input and overflow tests, mixed-size M2 runs and raw CUDA replay.

The main sweeps rotated and reversed call order. For CPU, the first ten and the remaining 49 models used the same six timed blocks of four frames, with one warmup block. Graph timings used six blocks of eight CUDA event-timed replays on matched random inputs. End-to-end timings used confidence 0.25 and IoU 0.45. The CUDA and M2 sweeps checked eight resized BGR images and 12 original images per source size. Every timed output was compared with its reference after timing. Timings include input preparation, inference, decoding, suppression when applicable and independent output arrays. They exclude JPEG decoding, creating source frames, model conversion, loading and warmup. FPS gain is 100 × (median baseline time / median candidate time − 1), summarized across checkpoints.

The Linux CPU suite passed 1,135 tests with 33 skips. Targeted tests passed 52 with 7 skips on CUDA and 43 with 16 CUDA-only skips on macOS. Package smoke tests ran without conversion dependencies on each backend.

The cross-platform package is 35,232,697 bytes, up 2,879 bytes from v1.5. All eight bundled model files are unchanged. It ships no custom native libraries. ZIP SHA-256 is `1737ad82a2ec0d1c1130b96dd34123a5627b441d784b59f50495258f92cb9e16`.
