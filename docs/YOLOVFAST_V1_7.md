# yolovfast 1.7 benchmark

[See the v1.8 CUDA benchmark](YOLOVFAST_V1_8.md) for rounds 28–33, three source resolutions and raw model timings.

On the RTX 3060, CUDA graph throughput improved by a median **1.92%** over [v1.6](YOLOVFAST_V1_6.md). The final graph was faster in **59 of 59** pretrained detectors. At 4K, median end-to-end FPS changed by **+1.00% for single frames** and **+1.30% for groups of eight**. Each comparison uses the same API in both packages.

The [217-row CSV](yolovfast_v17_measurements.csv) includes graph results for 71 configurations, end-to-end results at two source sizes for 59 trained detectors, and raw tensor checks for 28 more checkpoints. The first measurements and follow-ups have separate columns.

## Using v1.7

Replace the vendored `yolovfast` directory. The package keeps the [same API](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/USAGE.md), bundled weights and cache format. The CUDA backend selects eligible operations at load time when the environment already has CUDA bindings and NVRTC. It compiles in memory. Unsupported operations keep their PyTorch paths. There are no custom native libraries.

```python
from yolovfast import speedup

with speedup("yolo26s.pt") as detector:
    one = detector.detect_bgr(frame)
    ordered = detector.detect_many(frames, bgr=True)
```

Use a single call to get one result immediately. A group returns independent detection arrays after the last input frame. All throughput measurements use a **640×640 network input** and batch size one. The source resolutions measure the cost of handling 720p and 4K images. The CPU and Core ML implementations are unchanged. The [v1.6 measurements](YOLOVFAST_V1_6.md#throughput-by-platform) cover these backends.

## End-to-end throughput

| Source | Mode | Median FPS change | Faster | FPS change range |
|---|---|---:|---:|---:|
| 1280×720 | Single | +1.53% | 58/59 | −0.52% to +19.42% |
| 1280×720 | Group of eight | +1.85% | 59/59 | +0.63% to +25.90% |
| 3840×2160 | Single | +1.00% | 54/59 | −4.69% to +14.67% |
| 3840×2160 | Group of eight | +1.30% | 52/59 | −2.80% to +15.78% |

### Selected detectors

Cells show v1.6 → v1.7 in FPS. The hardware, images and weights were paired in this run. Absolute rates can differ from earlier reports.

| Detector | 720p single | 720p grouped | 4K single | 4K grouped |
|---|---:|---:|---:|---:|
| YOLO11s | 326.5 → 332.2 | 411.4 → 421.1 | 228.4 → 233.7 | 381.8 → 390.2 |
| YOLO11x | 69.8 → 70.7 | 73.4 → 74.4 | 63.8 → 64.6 | 72.2 → 73.1 |
| YOLO26s | 319.6 → 326.6 | 388.4 → 397.7 | 223.3 → 230.6 | 360.2 → 367.4 |
| YOLO26m | 165.3 → 167.9 | 182.4 → 185.8 | 136.6 → 138.8 | 176.0 → 179.1 |
| YOLOv9e | 36.5 → 42.1 | 37.6 → 43.5 | 34.7 → 39.8 | 37.3 → 43.2 |

### Each pretrained family

Each checkpoint contributes equally to the median. YOLOv5u includes P6, YOLOv8 includes Open Images, and YOLO26 includes distillation and `objv1-150` variants.

| Family | Models | Graph | 720p single | 720p grouped | 4K single | 4K grouped |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv3u | 3 | +0.69% | +0.57% | +0.71% | +1.07% | +0.60% |
| YOLOv5u | 10 | +1.30% | +0.91% | +1.30% | +0.82% | +1.11% |
| YOLOv8 | 10 | +1.26% | +0.97% | +1.25% | +0.80% | +1.06% |
| YOLOv9 | 5 | +9.13% | +7.33% | +8.54% | +6.51% | +8.10% |
| YOLOv10 | 6 | +2.24% | +2.31% | +2.31% | +1.96% | +1.76% |
| YOLO11 | 5 | +2.09% | +1.80% | +2.09% | +2.06% | +1.88% |
| YOLO12 | 5 | +1.30% | +1.33% | +1.25% | +0.89% | +1.16% |
| YOLO26 | 15 | +2.33% | +1.53% | +2.02% | +1.23% | +1.71% |

## Rounds 23–27

Changes are cumulative. Each step compares graph replay with the immediately preceding implementation. The table uses all trained models for rounds 23 and 24, including any with no eligible channel slices. Later rows cover only models that executed the relevant operation. One unstable YOLOv10b run accounts for the extremes in rounds 23–25. With the [two high-variation runs repeated](#variability-and-regressions), the final graph gain ranged from +0.66% to +15.95% across the 59 detectors.

| Round | Change | Models | Median step gain | Faster | Step range |
|---:|---|---:|---:|---:|---:|
| 23 | Vectorize bias and SiLU | 59 | +1.21% | 59/59 | +0.26% to +22.04% |
| 24 | Pack sliced convolution inputs | 59 | +0.23% | 48/59 | −15.24% to +0.92% |
| 25 | Reduce class scores | 48 | +0.18% | 47/48 | −1.84% to +1.00% |
| 26 | Average adjacent pixels | 5 | +6.82% | 5/5 | +2.91% to +10.47% |
| 27 | Sum stacked feature maps | 1 | +12.36% | 1/1 | +12.36% |

- **23.** Process two, four or eight FP16 values per thread, depending on layer size and alignment. Wider loads reduce address calculations but can leave too little parallel work in small layers. The runtime checks all 65,536 half patterns for each vector width against PyTorch, allowing matching NaNs. A mismatch restores the exact table for that model.
- **24.** Reuse the channel join kernel to pack a single strided slice in aligned 16-byte transfers before a fused convolution. This leaves the convolution and accumulation order unchanged.
- **25.** Use eight CUDA lanes per anchor to find the class maximum. Packed comparisons propagate NaNs and initialize inactive lanes to negative infinity. Unaligned heads and older GPUs keep PyTorch reductions. The kernel ran on 48 detectors.
- **26.** Read the four neighbors for a 2×2 average pool with stride one. Accumulate in FP32 in the same order and round once to FP16. All five YOLOv9 checkpoints used this path.
- **27.** YOLOv9e stacks channels-last feature maps. Reduce along the stack in physical storage order and transpose the smaller result once. The downstream convolution still receives the original NCHW layout. In a stress test, adding individual tensors one at a time changed some results. The selected path keeps the PyTorch reduction.

The warmup compares every raw head with the reference before accepting the optimizations. The source changes are in [the CUDA backend](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/_cuda.py). In separate profiles, median bias and SiLU time dropped from 864.6 to 769.7 microseconds per graph. For YOLOv9e, summed reduction event time dropped from 4.014 to 0.484 ms. Those profiles include measurement overhead.

## Variability and regressions

All trained graphs were faster in the first comparison. For end-to-end timings, 12 model and source combinations had a slower single or grouped result. The retest loaded v1.7 first and used 16 blocks per mode. The main tables always use the initial run.

We then measured 64 blocks of eight frames in each loading order for every model with a negative retest. All three cases involved 4K groups. The last two columns show the longer runs.

| Detector | First | Retest | 64 blocks, v1.6 loaded first | 64 blocks, v1.7 loaded first |
|---|---:|---:|---:|---:|
| YOLO11n | +1.30% | −2.37% | +0.51% | +0.66% |
| YOLO26n-objv1-150 | −1.52% | −0.49% | −0.04% | +1.44% |
| YOLOv5nu | −0.28% | −1.56% | +2.12% | +0.08% |

The longer runs gave mixed results for YOLO26n-objv1-150. Its 4K grouped throughput was effectively flat in one load order and 1.44% faster in the other. No configuration was slower in both longer runs. The data cannot rule out small regressions.

After seeing wide variation on YOLOv10b, we repeated any full model comparison where the interquartile range exceeded 10% of the lower quartile for a graph or 20% for a frame mode. This flagged two pretrained models regardless of the direction of change. Substituting those repeats gives a median graph change of **+1.92%**, single-frame changes of +1.53% at 720p and +1.00% at 4K, and grouped changes of +1.83% and +1.30%. The repeated results also bring the median step for round 24 to +0.27%, with a range of −0.17% to +0.92%. The median gains for rounds 23 and 25 remain +1.21% and +0.18%. Small differences can reflect scheduling or clock variation.

| Detector | Graph first | Graph repeat | 720p group first | 720p group repeat | 4K group first | 4K group repeat |
|---|---:|---:|---:|---:|---:|---:|
| YOLO26x | +1.82% | +1.51% | +1.88% | +1.40% | +1.22% | +1.33% |
| YOLOv10b | +31.22% | +1.92% | +25.90% | +1.87% | +2.17% | +1.85% |

## Output checks

- **COCO val2017.** On all 5,000 images, YOLO11s single and grouped output arrays matched all 533,745 reference predictions from v1.6. The shared predictions scored **45.922% mAP50–95**, 62.581% AP50 and 49.555% AP75. Confidence was 0.001, IoU 0.70, max_det 300 and evaluator max_dets 100. The fallback for more than 128 candidates ran on 3,484 frames.
- **Stress tests.** Twelve detectors matched all 35,499 boxes across 960 low-confidence image comparisons with 301 overflows. All 768 RGB and BGR input comparisons matched at changing dimensions, including accelerated and fallback resizing.
- **Model checks.** All 43,485 raw tensor comparisons in the first graph sweep passed across 59 trained and 12 initialized models. Candidate indices and all valid selected rows also matched. The first frame checks matched 14,218 boxes in 2,360 model and image comparisons, counting each reference once. The first retest added 1,172 boxes in 240 comparisons. Timed calls were checked after the clock stopped.
- **Coverage.** The 12 initialized configurations include YOLOv6 YAMLs, P2, P6 and Ghost variants. They are excluded from trained speed and accuracy claims. The image API requires a supported Ultralytics detection head. The complete COCO score applies to the bundled YOLO11s.
- **Raw CUDA replay.** The [separate API](YOLOVFAST_V1_5.md#round-17-raw-cuda-replay-for-other-model-families) matched eager PyTorch for all 21,760 tensors on 3,584 model and image pairs. It covered five benchmark-only Tiny ports for v1 through v4 and v7, upstream v5n and v6n, four iMoonLab v13 sizes and 17 other head or input variants. Both YOLOE tests used FP32 with the default zero prompt. These checks used network inputs from 224×224 to 640×640 and covered raw execution before external decoding. They make no speed claim.

**GPU memory.** We compared PyTorch allocations on YOLO11s, YOLO11x, YOLO26s, YOLO26m and YOLOv9e at 720p and 4K, including warmup. Live allocations, peak allocations and pinned upload sizes matched v1.6 in all ten cases. Live allocations returned to baseline after release. These counters exclude driver and caching allocator reservations.

## Remaining headroom

| Detector | v1.6 graph ms | v1.7 graph ms | Idealized arithmetic ms | Graph FPS change |
|---|---:|---:|---:|---:|
| YOLO11s | 2.259 | 2.203 | 0.351 | +2.56% |
| YOLO11x | 13.435 | 13.255 | 3.175 | +1.36% |
| YOLO26s | 2.444 | 2.377 | 0.340 | +2.82% |
| YOLO26m | 5.355 | 5.239 | 1.113 | +2.21% |
| YOLOv9e | 26.336 | 22.714 | 3.081 | +15.95% |

Median effective throughput rose from 11.61 to 12.16 TFLOP/s with a maximum of 18.73 TFLOP/s. Operation counts cover direct convolutions and matrix multiplication at two operations per multiply-add. The [61.50 TFLOP/s arithmetic reference](YOLOVFAST_BENCHMARKS.md#remaining-headroom) assumes peak dense FP16 utilization at maximum clock. Real graphs also pay for memory traffic, dependencies, other operations and synchronization. cuDNN algorithms and accumulator precision affect attainable speeds.

Convolution and matrix multiplication kernels now account for a median **72.2%** of the profiled GPU event time, up from 70.2% in v1.6. This suggests where to profile next. These measurements do not establish a theoretical limit.

## Method and verification

The benchmark used warmed packages on an RTX 3060 with 12 GB of VRAM. Graphs ran 12 blocks of eight CUDA event-timed replays with matched random inputs. The intermediate graphs shared the final loaded weights with independent output buffers. The package endpoints loaded independently. Both experiments rotated and reversed call order.

The wall-clock comparison used eight blocks of eight BGR frames per mode at confidence 0.25 and IoU 0.45. Each source size also had 12 original image checks. The timings include resize, inference, decoding, suppression where applicable and independent results. They exclude JPEG decoding, creating the source frames, compilation, model loading and warmup. A model’s FPS change is 100 × (median v1.6 time / median v1.7 time − 1).

The full Linux CPU suite passed 1,135 tests with 43 skips. Targeted tests passed 62 with 7 skips on CUDA and 43 with 16 skips on Apple M2. Isolated package smoke tests passed on all three backends. The `yolovfast-v1.7-benchmarks.zip` archive includes raw samples, model hashes and rerun commands. Run `python -I summarize.py` with NumPy to rebuild the CSV.

The `yolovfast-v1.7.zip` package grew by 1,195 bytes over v1.6. Its SHA-256 is `b976bf97a27f7c5c97de3ef17f3ac2d4ecb8b7f0c89f45256073623218f3f13a`.
