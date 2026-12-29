# yolovfast 1.8 benchmark

[See the v1.9 CUDA benchmark](YOLOVFAST_V1_9.md) for rounds 34–38 on 87 pretrained models using raw PyTorch capture.

On an RTX 3060, the median gain over [v1.7](YOLOVFAST_V1_7.md) was **+2.09% for CUDA graph replay** across 59 pretrained detectors. At 4K, the median end-to-end gain was **+12.35% for single calls** and **+4.53% for groups of eight**. All 533,745 YOLO11s predictions on COCO val2017 matched v1.7 at the tested thresholds.

The [347-row CSV](yolovfast_v18_measurements.csv) covers 71 detector configurations and 28 additional raw PyTorch models. The first measurements and the longer retests have separate columns. The [raw model results](#raw-pytorch-models) include YOLOv1 through YOLOv7 and YOLOv13. Each test uses the same interface for both versions.

## Using v1.8

Replace the vendored `yolovfast` directory. The [public API](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/USAGE.md), bundled YOLO11s weights and cache format are unchanged. These rounds accelerate CUDA. The CPU and Core ML paths retain the [previous optimizations](YOLOVFAST_V1_6.md#throughput-by-platform). No custom native libraries ship with the package.

```python
from yolovfast import speedup

with speedup("yolo26s.pt") as detector:
    one = detector.detect_bgr(frame)
    ordered = detector.detect_many(frames, bgr=True)
```

Use a single call when the first result matters. A group returns independent detections in input order after all frames complete. All image API timings use a **640×640 network input** with batch size one. Source resolution changes the cost of preparing the input.

## End-to-end throughput

The table shows the median across checkpoints, giving each model equal weight. The first row times the graph alone. The other rows cover the full pipeline. Both slower readings appear here and in the [retests](#variability-and-regressions) below.

| Source | Mode | Median FPS change | Faster | Range |
|---|---|---:|---:|---:|
| Graph | Replay | +2.09% | 58/59 | −0.07% to +17.45% |
| 720p | Single | +1.70% | 58/59 | −0.09% to +11.36% |
| 720p | Group of eight | +2.04% | 59/59 | +0.02% to +14.85% |
| 1080p | Single | +3.92% | 59/59 | +0.77% to +20.13% |
| 1080p | Group of eight | +2.87% | 59/59 | +0.22% to +18.56% |
| 4K | Single | +12.35% | 59/59 | +3.77% to +35.53% |
| 4K | Group of eight | +4.53% | 59/59 | +0.70% to +53.21% |

### Selected detectors

Cells show paired v1.7 → v1.8 FPS. These are wall-clock rates for BGR input through final detections.

| Detector | 720p single | 720p grouped | 1080p single | 1080p grouped | 4K single | 4K grouped |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11s | 330.2 → 335.8 | 423.6 → 432.9 | 344.8 → 363.5 | 427.3 → 441.3 | 231.4 → 282.4 | 383.8 → 421.3 |
| YOLO11x | 70.5 → 71.4 | 74.4 → 75.3 | 70.8 → 72.5 | 74.3 → 75.4 | 63.5 → 68.3 | 73.1 → 74.7 |
| YOLO26s | 328.1 → 334.7 | 398.8 → 408.8 | 334.8 → 357.7 | 401.1 → 415.0 | 228.5 → 275.9 | 371.6 → 396.4 |
| YOLO26m | 168.1 → 170.6 | 185.5 → 189.4 | 170.3 → 177.4 | 185.7 → 190.4 | 137.1 → 154.5 | 178.7 → 186.7 |
| YOLOv9e | 42.2 → 42.2 | 43.7 → 43.7 | 42.3 → 42.6 | 43.6 → 43.7 | 39.8 → 41.3 | 43.1 → 43.4 |
| YOLO12s | 229.9 → 237.9 | 272.0 → 283.4 | 235.0 → 249.2 | 271.9 → 284.5 | 175.7 → 207.9 | 257.2 → 277.0 |

### Pretrained families

YOLOv5u includes P6. YOLOv8 includes Open Images variants. YOLO26 includes distillation and `objv1-150` variants. Each of the five `objv1-150` checkpoints has 365 classes. The 12 initialized configurations are excluded from these medians.

| Family | Models | Graph | 720p single | 720p grouped | 1080p single | 1080p grouped | 4K single | 4K grouped |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLOv3u | 3 | +2.95% | +3.00% | +2.93% | +3.47% | +3.14% | +7.55% | +3.82% |
| YOLOv5u | 10 | +1.07% | +0.83% | +1.00% | +3.17% | +1.60% | +11.28% | +3.42% |
| YOLOv8 | 10 | +0.78% | +0.70% | +0.74% | +1.96% | +1.19% | +11.41% | +2.86% |
| YOLOv9 | 5 | +2.77% | +2.43% | +2.84% | +4.14% | +3.09% | +14.44% | +4.72% |
| YOLOv10 | 6 | +2.74% | +2.49% | +2.74% | +4.12% | +2.96% | +12.85% | +4.69% |
| YOLO11 | 5 | +2.08% | +1.70% | +1.99% | +3.69% | +2.40% | +13.56% | +4.61% |
| YOLO12 | 5 | +3.52% | +3.20% | +3.49% | +4.64% | +3.79% | +12.24% | +5.43% |
| YOLO26 | 15 | +2.13% | +1.73% | +2.09% | +3.84% | +2.46% | +12.80% | +4.51% |

## Rounds 28–33

Each step uses the immediately preceding implementation as its baseline. Rounds 28–30 cover the full trained set. Rounds 32 and 33 cover only detectors that ran the new operations. Round 31 changes preprocessing, so its isolated timings are separate. Step medians do not add up to the final median.

| Round | Graph change | Models | Median step gain | Faster | Range |
|---|---|---:|---:|---:|---:|
| 28 | FP16 SiLU | 59 | +0.79% | 59/59 | +0.15% to +2.12% |
| 29 | Bias indexing | 59 | +0.22% | 58/59 | −0.06% to +1.06% |
| 30 | Channel joins | 59 | +0.02% | 43/59 | −0.25% to +0.49% |
| 32 | Max pooling | 6 | +3.13% | 6/6 | +1.57% to +16.83% |
| 33 | Depthwise convolution | 31 | +1.10% | 31/31 | +0.67% to +3.15% |

- **28.** Evaluate SiLU using fast FP32 division and exponential instructions. Two FP16 inputs needed rounding corrections on this GPU. The runtime verifies all 65,536 input encodings for each vector width, accepting paired NaNs. If the check fails, it uses the exact lookup table.
- **29–30.** Compute a reciprocal for each known channel width. A high-word integer multiply and correction recover the exact quotient for both bias selection and joins. All 1,050,244 indexing checks passed, including boundaries near the signed 32-bit limit.
- **31.** Pack only the center pixel or the central four pixels for exact integer reductions of 3× or larger. Both original rounding steps remain. In two preprocessing trials, 1080p changed from 0.3835 to 0.2824 ms and 0.3877 to 0.2845 ms. At 4K it changed from 1.8873 to 1.1243 ms and 1.8792 to 1.1301 ms. That is **+35.8% to +36.3%** at 1080p and **+66.3% to +67.9%** at 4K for preprocessing alone. The 720p path stayed within 0.04%.
- **32.** Read two channels at a time for 2×2 stride-two max pooling. Padded 5×5, 9×9 and 13×13 pools scan each axis separately, preserving the first maximum on ties and the last NaN in scan order. These operations also run in compatible raw models.
- **33.** Share filter reads across four neighboring pixels in 3×3 and 7×7 depthwise convolution. Accumulate in FP32, round to FP16, add the half-precision bias and apply SiLU where eligible. Across the trained set, this ran on 351 layers with 3×3 filters and 59 layers with 7×7 filters.

In isolated fused depthwise tests on nine shapes, computing one pixel per thread cost 38.36% throughput. Two pixels gained 30.74% and four gained **40.43%** over the existing convolution and activation. Each version matched 43,008,000 output values per mode. Replacing a 1×1 convolution with `torch.mm` changed outputs on 16 of 192 model and shape combinations, so that change was rejected.

The [CUDA backend](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/_cuda.py) compiles the [kernels](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/_kernels.py) in memory when CUDA bindings and NVRTC are available. Depthwise kernels are limited to single-use private weights. Each layer must match PyTorch on both a varied probe and its warmup activations. The full graph checks every raw head before enabling the changes. Unsupported operations retain their PyTorch paths.

## Raw PyTorch models

Models with their own heads or decoders can use `capture_cuda(model.eval(), example)` on fixed-shape CUDA tensors. This separate test begins after preprocessing and ends before external decoding. Times include independent output copies. The repeat uses fresh captures made in the opposite order and reads the inputs backwards. Each comparison uses 12 measured blocks of eight frames.

The image API needs a supported Ultralytics detection head. The five Tiny models use benchmark-only PyTorch ports of the specific Darknet configurations. The package does not import Darknet files. YOLOv5n and YOLOv6n use their upstream implementations. YOLOv13 uses four iMoonLab checkpoints. The image API’s YOLOv5u and initialized YOLOv6 configurations are different tests.

| Raw model | Side | Eager ms | v1.7 ms | v1.8 ms | FPS change | Repeat | v1.8 vs eager |
|---|---:|---:|---:|---:|---:|---:|---:|
| yolov1-tiny | 448 | 0.785 | 0.764 | 0.626 | +21.92% | +21.44% | 1.25× |
| yolov2-tiny | 416 | 0.719 | 0.696 | 0.576 | +20.77% | +20.63% | 1.25× |
| yolov3-tiny | 416 | 0.788 | 0.748 | 0.629 | +18.90% | +19.04% | 1.25× |
| yolov4-tiny | 416 | 1.199 | 0.770 | 0.715 | +7.74% | +8.33% | 1.68× |
| yolov5n | 640 | 5.257 | 1.782 | 1.781 | +0.07% | −0.01% | 2.95× |
| yolov6n | 640 | 10.188 | 3.446 | 3.455 | −0.26% | +0.04% | 2.95× |
| yolov7-tiny | 416 | 3.017 | 1.369 | 0.959 | +42.80% | +42.40% | 3.15× |
| yolov13n | 640 | 15.064 | 3.872 | 3.870 | +0.04% | +0.03% | 3.89× |
| yolov13s | 640 | 15.597 | 6.890 | 6.889 | +0.02% | −0.01% | 2.26× |
| yolov13l | 640 | 26.305 | 20.458 | 20.459 | −0.01% | +0.03% | 1.29× |
| yolov13x | 640 | 36.480 | 33.877 | 33.863 | +0.04% | −0.03% | 1.08× |

The clearest gains came from pooling in the five Tiny models. All five were faster in every paired timing block in both runs. Rates for v5n, v6n and v13 were within 0.3% of v1.7 in both runs. The 17 additional variants cover pose, segmentation, oriented boxes, classification, World, YOLOE and grayscale. Their median change was **−0.03%** on the first pass (−0.18% to +0.07%) and **−0.01%** on repeat (−0.33% to +0.24%). Across all 28 models the first v1.8 pass ran at 1.06× to 6.15× eager PyTorch throughput.

Eight raw models were slower than v1.7 in both short trials. We tested all eight again with 64 blocks of eight images in each capture order. The CSV includes the original measurements for every model.

A separate single-frame trace found the new pooling kernels on 5 of the 28 raw models. In 22 models, the ordered CUDA event names matched v1.7. Identical kernel names alone do not prove identical code or timing.

| Raw model | First | Repeat | 64 blocks, v1.7 first | 64 blocks, v1.8 first |
|---|---:|---:|---:|---:|
| yolo11n-cls | −0.18% | −0.01% | −0.01% | −0.04% |
| yolo26n-cls | −0.05% | −0.08% | +0.0022% | +0.02% |
| yolov8n-cls | −0.17% | −0.33% | −0.38% | −0.04% |
| yolo11n-grayscale | −0.03% | −0.10% | −0.06% | −0.15% |
| yolo26n-pose | −0.03% | −0.0013% | −0.03% | −0.04% |
| yoloe-11s-seg | −0.03% | −0.0024% | +0.05% | −0.02% |
| yolov8n-pose | −0.02% | −0.10% | −0.03% | +0.03% |
| yolov8s-world | −0.02% | −0.03% | +0.03% | −0.17% |

All eight showed the same CUDA event names in the same order across packages. None called a kernel modified in v1.8 on the traced input. Four measured slower in both longer runs. To estimate variability, we repeated those four comparisons using v1.7 for both captures. Even with identical software, the observed differences ranged from −0.17% to +0.14%. These controls provide context for timing noise. Small regressions remain possible.

| Raw model | v1.7 vs v1.7 forward | v1.7 vs v1.7 reverse |
|---|---:|---:|
| yolo11n-cls | −0.08% | −0.11% |
| yolov8n-cls | −0.17% | +0.14% |
| yolo11n-grayscale | +0.04% | +0.10% |
| yolo26n-pose | +0.04% | +0.02% |

## Variability and regressions

The first pass had one slower trained graph and one slower single-frame reading. We reran each of those comparisons with v1.8 loaded first, using 24 blocks per graph or 16 per frame mode. Both slower readings turned positive on retest. No frame mode required a third trial.

| Graph | First | Reversed load order |
|---|---:|---:|
| yolov9e | −0.07% | +0.23% |

| Model | Source | Mode | First | Retest |
|---|---|---|---:|---:|
| yolov8n | 720p | single | −0.09% | +1.08% |

No comparison crossed the variability threshold of an interquartile range above 10% of the first quartile for any graph or 20% for any frame mode.

Small changes may reflect scheduling and clock variation. Equality checks verify the recorded outputs. They cannot establish a speed gain on every input or device.

## Output checks

- **COCO val2017.** The bundled YOLO11s matched v1.7 on all 5,000 images in both single and grouped calls. The 533,745 predictions scored **45.922% mAP50–95**, **62.581% AP50** and **49.555% AP75**. Confidence was 0.001, IoU 0.70, max_det 300 and evaluator max_dets 100. The overflow path ran on 3,484 frames. These scores apply only to YOLO11s.
- **CUDA graphs.** All 43,485 raw tensor comparisons matched across 59 pretrained and 12 initialized configurations in the first sweep, as did candidate indices and valid rows. The 12 initialized tests, including YOLOv6, P2, P6 and Ghost, ranged from −0.27% to +0.08% in graph throughput. Nine had small negative readings. They were excluded from the trained model retests. An extra depthwise check matched 576 input pairs across nine detectors against round 32.
- **Native images.** On 128 separate images per pretrained model, all 7,552 model and image pairs matched for 69,504 raw tensors and 45,329 final boxes. A visual check of four animal scenes on YOLO11s, YOLO26s, YOLOv9e and YOLO12s showed boxes aligned to the original images. Predictions still varied by model. For instance, YOLO12s missed a second zebra in both versions.
- **Frame timings.** The first pass matched 21,322 boxes in 3,540 checks, counting a reference once per model, source test and image. Twelve original images recur in each source test. Every timed output was checked after the clock stopped.
- **Stress tests.** Twelve detectors matched 35,499 boxes in 960 low-confidence checks, including 301 overflows. All 768 accelerated and fallback resize comparisons matched, covering both RGB and BGR, changing dimensions and unusual aspect ratios.
- **CPU.** All 71 configurations matched v1.7 on five input sizes each. Both single and grouped results agreed on 1,643 boxes in 355 checks. The final revision changed only CUDA code, tests and the guide.
- **Raw capture.** Eager PyTorch and both captures returned matching finite outputs for all 21,760 tensors (8,288,107,520 values) across 3,584 model and image pairs. Raw inputs ranged from 224×224 to 640×640. Two YOLOE cases used FP32 with the default zero prompt. The other 26 used FP16.

## GPU memory

Measurements include startup and warmup on YOLO11s, YOLO11x, YOLO26s, YOLO26m and YOLOv9e. Peak PyTorch GPU allocations changed by 0 to +32.5 KiB. Live allocations returned to baseline after closing each detector in all 15 pairs. These counters exclude driver and caching allocator reservations. The packed filters add a small allocation. The aligned upload uses more space at 1080p and saves space at 4K.

| Source | Change in pinned upload | Change in live GPU memory |
|---|---:|---:|
| 720p | 0 | 0 to +69 KiB |
| 1080p | +225 KiB | +225 to +294 KiB |
| 4K | −4,500 KiB | −5.09 to −3.41 MiB |

## Remaining headroom

| Detector | v1.7 graph ms | v1.8 graph ms | Idealized arithmetic ms | Graph FPS change | Conv and matrix share |
|---|---:|---:|---:|---:|---:|
| YOLO11s | 2.193 | 2.143 | 0.351 | +2.35% | 71.4% |
| YOLO11x | 13.260 | 13.095 | 3.175 | +1.26% | 77.6% |
| YOLO26s | 2.370 | 2.308 | 0.340 | +2.69% | 69.8% |
| YOLO26m | 5.240 | 5.134 | 1.113 | +2.07% | 74.1% |
| YOLOv9e | 22.642 | 22.657 | 3.081 | −0.07% | 44.6% |
| YOLO12s | 3.509 | 3.366 | 0.380 | +4.24% | 66.0% |

Median effective throughput changed from 12.19 to 12.54 TFLOP/s, peaking at 18.79 TFLOP/s. The [61.50 TFLOP/s reference](YOLOVFAST_BENCHMARKS.md#remaining-headroom) assumes dense FP16 peak at maximum clock, counting two operations per multiply-add for direct convolutions and matrix multiplies. Real graphs also incur memory traffic, synchronization, dependencies, activation and other costs. Accumulator precision and algorithm selection affect attainable speed. This arithmetic estimate cannot establish the theoretical limit of a detector.

In separate profiles, convolution and matrix kernels accounted for a median **74.1%** of CUDA event time, up from **72.2%**. Median time for the standalone fused bias and SiLU kernels fell from 769.7 to 685.7 µs. The new depthwise kernels include their own bias and optional activation, so some time moved between categories. Profiling adds overhead. The CSV gives each model’s breakdown.

## Method and verification

The machine used a Ryzen 5 5600 and an RTX 3060 with 12 GB of VRAM, running PyTorch 2.11.0+cu130 and Ultralytics 8.4.230. The package endpoints loaded independently. Intermediate captures shared the final model weights with separate output buffers. The graph test timed 12 blocks of eight warmed replays with CUDA events, including candidate filtering and transfer. Each variant received the same random input per block.

Wall-clock frame tests used eight blocks of eight BGR frames per mode at confidence 0.25 and IoU 0.45. Timing included input preparation, inference, decoding, suppression where applicable and returning independent results. It excluded loading, compilation, JPEG decoding, creating source frames, warmup and assertions. Both tests rotated and reversed the call order. Each FPS change is 100 × (median v1.7 time / median v1.8 time − 1).

The Linux CPU suite passed 1,135 tests with 61 skips. Targeted tests passed 80 with 7 skips on CUDA and 43 with 44 skips on an Apple M2. Isolated package smoke tests passed on all three backends. The `yolovfast-v1.8-benchmarks.zip` archive includes raw samples, scripts, rerun commands and checkpoint hashes. Run `python -I summarize.py` with NumPy to verify the recorded results and rebuild the CSV.

The `yolovfast-v1.8.zip` package grew by 3,060 bytes to 35,236,952 bytes. Its SHA-256 is `bd15354e18c47ddb7d7c2ec294d22159d0d43febdb4f8baa6163f4123cfb374d`.
