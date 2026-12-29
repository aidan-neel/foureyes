# yolovfast 1.5 benchmark

[See the v1.6 benchmark](YOLOVFAST_V1_6.md) for rounds 18–22 and grouped frame throughput on CUDA, Core ML and CPU.

Across 59 pretrained detectors, v1.5 improved median end-to-end 4K throughput by **5.7% on an RTX 3060** and **15.3% on an Apple M2** over [v1.4](YOLOVFAST_V1_4.md). All paired detection outputs matched. The [300-row CSV](yolovfast_v15_measurements.csv) preserves the original results and the retests separately.

| Hardware | Source frame | Median FPS gain | Faster in first run | FPS change range |
|---|---|---:|---:|---:|
| RTX 3060 | 1280×720 | +2.94% | 56/59 | −0.42% to +10.06% |
| RTX 3060 | 3840×2160 | +5.71% | 59/59 | +0.05% to +49.21% |
| Apple M2 | 3840×2160 | +15.27% | 57/59 | −13.21% to +87.85% |

All models used a **640×640 network input**. The 4K numbers include processing the full source frame, resizing, letterboxing, inference, decoding, suppression when applicable and copying the results. They exclude JPEG decoding, source frame construction, model conversion, loading and warmup. YOLO26n had the largest CUDA 4K gain and YOLO11n had the largest M2 gain.

## Selected detectors

Each cell shows v1.4 → v1.5 in FPS. The last column shares a single Core ML instance to isolate the input preparation change.

| Model | RTX 3060 720p | RTX 3060 4K | M2 4K | M2 4K shared instance |
|---|---:|---:|---:|---:|
| YOLO11s | 269.1 → 286.2 | 161.7 → 204.0 | 114.9 → 170.0 | 163.7 → 223.6 |
| YOLO11x | 64.9 → 65.8 | 59.2 → 61.0 | 27.6 → 29.2 | 34.7 → 36.8 |
| YOLO26s | 242.5 → 266.9 | 132.6 → 173.3 | 35.6 → 41.2 | 160.0 → 223.2 |
| YOLO26m | 137.9 → 142.6 | 75.2 → 98.5 | 60.0 → 72.7 | 78.5 → 90.3 |

### Slower first runs

Every initial slowdown was retested for 12 blocks of 12 frames with alternating call order per frame and reversed load order. The M2 retests shared the model instance and also covered the four detectors above. All five slowdowns reversed. Differences in absolute rates between runs were substantial on the M2, especially for YOLO26s. The results support a median improvement. Small gains can be timing noise, and no per-model speed guarantee follows.

| Hardware and input | Model | First FPS change | Retest FPS change |
|---|---|---:|---:|
| RTX 3060 720p | YOLO12l | −0.20% | +1.50% |
| RTX 3060 720p | YOLOv10n | −0.42% | +7.06% |
| RTX 3060 720p | YOLOv9e | −0.10% | +0.21% |
| Apple M2 4K | YOLO12m | −13.21% | +9.01% |
| Apple M2 4K | YOLO26x-distill | −2.30% | +5.96% |

## Rounds 13–15. CUDA graph execution

The table measures successive changes on the 59 pretrained graphs. Each step gain is the median of the per-model throughput changes from the preceding step. Timing includes captured candidate selection and transfers. Image preparation and CPU decoding run outside this measurement.

| Cumulative graph | Median ms | Median step gain | Models faster than previous step |
|---|---:|---:|---:|
| v1.4 | 5.942 | — | — |
| 13. Vectorize 2× nearest-neighbor upsampling | 5.820 | +1.65% | 58/59 |
| 14. Specialize the two five-element max-pool passes | 5.739 | +1.00% | 51/59 |
| 15. Join two to four aligned channel slices directly | 5.675 | +0.91% | 58/59 |

The combined median graph gain was **3.74%**, from +0.09% to +12.76%. All 59 graphs ran faster in the combined test. The fast paths require compatible FP16 layouts and alignment. The pooling kernel also requires compute capability 8.0 or later. Unsupported operations continue through PyTorch. The runtime checks raw warmup outputs before retaining the optimizations and skips dispatch when no eligible operation ran.

| Graph time in ms | v1.4 | After 13 | After 14 | After 15 | Total FPS gain |
|---|---:|---:|---:|---:|---:|
| YOLO11s | 2.559 | 2.483 | 2.412 | 2.347 | +9.03% |
| YOLO11x | 13.986 | 13.797 | 13.718 | 13.629 | +2.62% |
| YOLO26s | 2.731 | 2.658 | 2.586 | 2.527 | +8.10% |
| YOLO26m | 5.718 | 5.601 | 5.521 | 5.457 | +4.78% |

Each model ran eight blocks of 12 CUDA event-timed replays per version. The order rotated and reversed. All versions used the same new random input for each block. All 13,032 trained and 3,024 initialized raw tensor comparisons matched v1.4 exactly.

## Round 16. Large source images on CUDA and Metal

For 3840×2160 → 640×360, interpolation needs just two source rows per output row. The runtime stages 720 rows, preserving both rounding steps. CUDA can use this when the source height exceeds three times the resized height and the compact buffer fits the nine-canvas limit. Metal uploads small frames directly and packs large frames if the selected rows fit eight canvases. Native size and exact 3× sampling keep their existing shortcuts. Oversized cases retain the portable fallback.

Median reported 4K preparation time fell from 2.17 to 0.71 ms on CUDA and 2.77 to 1.02 ms on the M2. These stage times overlap later work on CUDA. In a separate M2 input-only test with five synthetic frames and nine rotating blocks, 2560×1440 took 2.935 → 0.634 ms and 3840×2160 took 3.526 → 0.915 ms.

**Memory cost.** At 4K the upload occupies 7.91 MiB on each device. CUDA also keeps a pinned host buffer of that size. On the four selected models, live PyTorch GPU allocations increased by 7.30 MiB at 4K and stayed unchanged at 720p. Peak allocated bytes stayed unchanged at both resolutions. The allocator counters exclude driver and cache reservations. Live device allocations returned to baseline after release.

## Round 17. Raw CUDA replay for other model families

`capture_cuda` takes a static, eval-mode PyTorch module and a representative CUDA tensor. Use it with your own input preparation and decoder. It preserves the native tensor structure and returns independent outputs by default. The [usage guide](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/USAGE.md#raw-pytorch-detectors-on-cuda) covers stream, shape and lifetime constraints.

```python
from yolovfast import capture_cuda

fast = capture_cuda(model.eval(), example)
predictions = fast(frame)
```

These results compare **eager PyTorch → captured forward calls** on the RTX 3060. They use a different baseline and exclude external preprocessing, decoding and NMS. Across 28 checkpoints, the median throughput ratio was **2.79×**. All 28 improved. All 21,760 returned tensors matched exactly on 3,584 image-model pairs.

| Models | Count | Median speedup | Range |
|---|---:|---:|---:|
| v1, v2, v3, v4 and v7 Tiny, v5n and v6n | 7 | 1.57× | 1.05–2.96× |
| [iMoonLab YOLOv13](https://github.com/iMoonLab/yolov13) n, s, l and x | 4 | 1.79× | 1.05–3.86× |
| Pose, segmentation, oriented boxes, classification, World, YOLOE and grayscale | 17 | 3.62× | 1.19–6.66× |

The Tiny runs used benchmark-only PyTorch ports loaded from pretrained Darknet weights, with normalization folded before both paths. They compare raw prediction layers against those same eager ports. The package does not load Darknet files. The v5, v6 and v13 runs used upstream implementations. YOLOv6 used fixed scalar strides during capture. World and YOLOE used device-resident prompt embeddings. The equality checks restored the original stride and prompt behavior for the reference.

The reference and replay both used FP16 except for the two YOLOE models. Their default zero prompt produced non-finite values in eager FP16, so both sides used FP32. The prompt and grayscale tests establish execution parity only. For each model, 128 resized COCO images were compared. Timings used 16 alternating blocks of 20 device-resident inputs and synchronized after every call.

## Accuracy and coverage

- For the bundled YOLO11s on CUDA, all 533,745 predictions on the 5,000 COCO val2017 images were identical. Both packages scored **45.922% mAP50–95**, 62.581% AP50 and 49.555% AP75. The comparison used confidence 0.001, IoU 0.70, max_det 300 and evaluator max_dets 100. The uncapped candidate path ran on 3,484 images.
- A separate 12-model CUDA run at confidence 0.01 matched 35,499 boxes in 960 calls, including 301 calls above the 128-candidate threshold. All 768 CUDA input comparisons matched across RGB, BGR, accelerated and fallback paths.
- On the M2, YOLO11s matched all 25,568 boxes on 1,000 images at confidence 0.01 while cycling through eight resolutions, including 4K, odd dimensions, native size and 3× sampling.
- The 59 pretrained detectors cover Ultralytics v3u, v5u including P6, v8, v9, v10, 11, 12 and 26. They include 15 distillation, Objects365 and Open Images variants. The first runs on CUDA, Core ML and CPU matched 22,999 boxes in 3,835 paired calls. Retests matched another 628 boxes in 108 calls. CPU checks covered five source sizes per model, without a speed claim.
- Twelve initialized configurations from v1.4 passed another 540 paired CPU and CUDA comparisons. They emitted no boxes and are excluded from the trained medians. The image API still requires three-channel Ultralytics detection heads. Raw replay is CUDA-only and requires graph-compatible PyTorch operations. Untested models, inputs and devices may differ.

## Remaining headroom

For the 44 standard models with [operation counts from the original study](YOLOVFAST_BENCHMARKS.md#remaining-headroom), median effective throughput rose from 10.91 to 11.28 TFLOP/s. The highest was 18.52 TFLOP/s. The optimistic dense arithmetic reference of 61.50 TFLOP/s ignores memory traffic, data dependencies, precision, synchronization and non-convolution work. YOLO11s took 2.347 ms per graph against a 0.35 ms arithmetic estimate. These are different quantities. The achievable limit remains open on both devices.

Across 59 detectors, graph execution accounted for roughly 85% of CUDA time at 720p and 69% at 4K, based on separately measured medians. Profiling convolution and attention would help locate the remaining cost within the graph. The M2 runs combine Core ML scheduling, GPU input preparation and host work, so a single theoretical compute rate would be misleading.

## Reproduction

Use v1.4 at `255b6a3` and v1.5 at `0099cab` with the [paired benchmark](../scripts/bench_yolovfast.py). The main sweep used the paths from `4f44131` and `d8f3200`. Later changes added raw replay, disabled unused dispatch when no eligible kernel ran and accepted frozen and grayscale raw models. All 71 timed CUDA graphs used at least one specialized operation. The final ZIP repeated the full COCO comparison, low-confidence tests, CPU checks, mixed-resolution M2 comparison and raw model trials.

Both packages used the same compiled bundle per detector. Each end-to-end measurement used six blocks of eight frames, alternating the order, at confidence 0.25 and IoU 0.45. Equality checks also covered the 12 original images before resizing. Each FPS change is 100 × (median baseline time / median candidate time − 1). The tables give each checkpoint equal weight. The benchmark ZIP includes the scripts, sample times, model hashes and instructions to rebuild the CSV with `python summarize.py`.

The package grew by 3,523 bytes over v1.4. All eight bundled model files are unchanged and there are no custom native libraries. The v1.5 ZIP has SHA-256 `f46de822ba22cdbd7bb31f0b7f857b1defa219efc91166fac5cff6f366564e65`.
