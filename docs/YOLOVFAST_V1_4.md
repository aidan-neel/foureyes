# yolovfast 1.4 benchmark

[Continue to rounds 13–17 in v1.5](YOLOVFAST_V1_5.md) for the 59-model 4K comparison and raw CUDA results for other YOLO architectures.

These six rounds build on [v1.3](YOLOVFAST_BENCHMARKS.md). The same 44 pretrained detectors ran at all three input sizes on each machine. Both runtimes consumed the same compiled bundles. The [measurements](yolovfast_v14_measurements.csv) include individual results, slower comparisons, retests and raw graph timings.

| Hardware | Source frame | Median FPS gain | Faster | Range of FPS changes |
|---|---|---:|---:|---:|
| RTX 3060 | 640×480 | +12.5% | 43/44 | −1.3% to +21.3% |
| RTX 3060 | 1280×720 | +19.4% | 44/44 | +5.3% to +32.9% |
| RTX 3060 | 1920×1080 | +28.2% | 44/44 | +7.6% to +65.0% |
| Apple M2 | 640×480 | +0.4% | 26/44 | −21.2% to +13.6% |
| Apple M2 | 1280×720 | +9.3% | 43/44 | −0.1% to +49.3% |
| Apple M2 | 1920×1080 | +7.3% | 40/44 | −10.2% to +36.2% |

Each model consumed a 640×640 tensor. Larger frames have more preprocessing work to remove. At 4K input on CUDA, a separate ten-model subset gained **63.4%** at the median. All ten improved, from +26.4% to +77.9%. The subset contains YOLOv3-tinyu, v5nu, v8n, v9t, v10n, 11s, 11x, 12n, 26s and 26m.

At 720p, we also ran all five sizes (n, s, m, l and x) of YOLO26-distill (80 classes), YOLO26-objv1-150 (365 classes) and YOLOv8-oiv7 (601 classes). All 15 improved on both devices. Their median FPS gains were 20.2% on CUDA and 7.5% on the M2.

Across **all 59 pretrained detectors at 720p**, median FPS increased **19.6% on the RTX 3060** (59/59 faster) and **8.1% on the M2** (58/59 faster). These figures use the original measurements, including the 0.11% drop for YOLO26m on the M2. Retests appear separately below.

## Selected detectors

Each cell shows end-to-end frames per second for v1.3 → v1.4 in the same run. The measurements exclude model startup.

| Model | RTX 3060 720p | RTX 3060 1080p | RTX 3060 4K | M2 720p | M2 1080p |
|---|---:|---:|---:|---:|---:|
| YOLO11s | 225.1 → 286.9 | 206.3 → 294.7 | 131.3 → 197.5 | 182.6 → 196.8 | 143.0 → 176.4 |
| YOLO11x | 56.8 → 66.5 | 54.9 → 66.8 | 45.8 → 57.8 | 29.7 → 30.6 | 29.6 → 30.1 |
| YOLO26s | 217.7 → 267.4 | 195.4 → 286.3 | 107.0 → 187.3 | 174.1 → 202.0 | 180.0 → 213.6 |
| YOLO26m | 121.0 → 145.4 | 113.1 → 151.5 | 81.0 → 118.4 | 61.5 → 61.4 | 63.4 → 61.1 |

## Retesting slower runs

YOLOv5nu at 640×480 was the only slower CUDA case in the standard sweep. Its initial 1.3% drop became a 10.7% gain, 2.020 → 1.825 ms, after reversing package load order and using 16 blocks of 24 frames. The table preserves the first result.

The M2 retest covered all 23 slower model and size pairs plus YOLO11s and YOLO26s at all three sizes. Both runtimes used one shared Core ML instance. They alternated order on each frame for eight blocks of eight frames. All five initial drops at 720p and 1080p became gains. YOLO26m improved by 6.9% at 720p and 6.2% at 1080p in this retest.

At 640×480, eight of the 18 slower models still measured below baseline. Those changes were YOLOv3u −0.22%, v8l −0.003%, v9e −0.002%, v10n −0.64%, v10x −1.39%, 11l −0.60%, 12x −0.79% and 26l −0.86%. YOLO11s also measured 0.96% below baseline in the retest following a gain in the first run. These differences are small relative to observed timing variation. A speedup on every device and frame size remains unproven.

## What changed in each round

### 7 and 8. Faster CUDA model execution

The comparison used three versions of the CUDA graph for each of the 44 standard checkpoints. Each block timed 16 replays with CUDA events. Twelve blocks rotated and reversed the runtime order. Each block used a new random FP16 input, with identical input tensors across the three graphs. These timings include the captured candidate filtering and host transfers. They exclude image preparation and CPU decoding.

| Graph | Median time | Median step gain in FPS | Faster models |
|---|---:|---:|---:|
| 1.3 | 6.86 ms | — | — |
| 7. Prepack weights for channels-last convolutions | 6.51 ms | +4.1% | 44/44 |
| 8. Fuse bias and SiLU after rounding to FP16 | 5.95 ms | +9.8% | 44/44 |

The combined median gain was **15.1%**, ranging from 3.4% to 22.3%. Medians of ratios and ratios of medians differ. Each model counts once.

| Graph, ms per call | 1.3 | After 7 | After 8 | FPS gain |
|---|---:|---:|---:|---:|
| YOLO11s | 2.985 | 2.874 | 2.556 | +16.8% |
| YOLO11x | 16.023 | 15.376 | 13.949 | +14.9% |
| YOLO26s | 3.182 | 3.059 | 2.731 | +16.5% |
| YOLO26m | 6.661 | 6.437 | 5.705 | +16.8% |
| YOLOv9e | 27.353 | 27.210 | 26.444 | +3.4% |

The previous attempt to change every weight layout altered scores. The new path observes the actual inputs and skips channels-first attention projections and shared weights. A first fusion experiment also changed raw outputs when it deferred biases on convolutions without an immediate SiLU. The accepted version recognizes adjacent convolution and in-place SiLU calls during warmup. It adds in half precision and indexes a table of PyTorch’s activation results for every FP16 bit pattern.

Both changes check the raw tensors against the original warmup result. Layout changes roll back on a mismatch. A failed activation check disables fusion. The two optimized variants matched all 9,792 raw tensor comparisons on the 44 trained detectors. The five initialized YOLOv6 graphs passed another 1,080 comparisons. They used packing only, with a 9.0% median gain.

### 9. Exact CUDA resize and normalization

One CUDA kernel reads the four contributing pixels per output channel, rounds each axis separately, swaps BGR if needed and writes normalized FP16 directly to the padded input. A 1280×720 image took 0.95 → 0.48 ms in a synchronized preprocessing test. A 1001×800 image took 1.07 → 0.50 ms. The existing PyTorch path remains available when NVIDIA’s Python bindings or runtime compiler are missing.

### 10. Sample only the contributing pixels

The 1920×1080 to 640×360 resize needs one pixel from each 3×3 block. The CUDA path samples into pinned host memory, reducing the upload from 6.22 MB to 0.69 MB. For larger even integer factors the portable path averages only the four central pixels per block. In the same CUDA test, 1080p preprocessing took 1.05 → 0.29 ms and 3840×2160 took 9.15 → 1.95 ms. All 314 comparisons across varying dimensions and RGB/BGR ordering matched. Each reported time is the median of 15 blocks of six calls.

On the M2, Accelerate samples directly into planar buffers at 3×. The isolated sampling step took 0.99 → 0.23 ms. Width, height and scaling corrections are cached for repeated frames. The decoder looks up level boundaries in sorted anchor indices and restores score order for one-to-one heads.

### 11. Write the Core ML input in Metal

The M2 runs the same fixed-point interpolation and rounding in an in-memory Metal shader. It writes directly into the Core ML input surface. For 1280×720 the standalone test took 1.02 → 0.58 ms. For 1001×930 it took 10.36 → 0.50 ms. At 640×480 the trial took 0.22 → 0.38 ms, so native-size inputs stay on Accelerate. The Metal upload buffer is limited to four times the model canvas area. Larger images and unsupported devices retain the previous routes. The final input planes, including padding, matched the 1.3 runtime in 200 mixed-shape comparisons.

### 12. Keep only one CUDA weight layout during startup

Saving the original weights for rollback raised peak PyTorch allocations on YOLO11x from 156.15 to 224.33 MiB. The final build can reconstruct the contiguous layout on a failed warmup check and release the unfrozen module earlier. This keeps peak usage at or below the v1.3 measurement in the four tests. Live allocations after five 720p calls rose by 0.61 MiB for the two small models.

| Model | Peak MiB, v1.3 → v1.4 | Live MiB, v1.3 → v1.4 |
|---|---:|---:|
| YOLO11s | 37.30 → 37.03 | 25.43 → 26.04 |
| YOLO11x | 156.15 → 156.15 | 118.40 → 117.94 |
| YOLO26s | 36.44 → 36.17 | 24.58 → 25.18 |
| YOLO26m | 70.23 → 70.23 | 45.96 → 45.56 |

The test used PyTorch allocator counters after a warmup detector initialized CUDA. These counters exclude driver allocations and memory held in the caching allocator. Live tensor allocations returned to the starting value after each detector was released.

The repackaged CUDA build repeated the 720p comparison with eight blocks of 12 frames and 24 original images. FPS increased by 26.9% on YOLO11s, 16.9% on YOLO11x, 25.1% on YOLO26s and 21.7% on YOLO26m. All 144 output comparisons matched. The v1.4 ZIP is 5,889 bytes larger than v1.3. The additional code ships as source, with no custom native binaries.

## How close is the limit?

For the 44 standard checkpoints, the median ratio of graph to end-to-end time on CUDA was 85.8% at 640×480, 80.9% at 720p and 84.0% at 1080p. These figures use separately timed runs. Further gains on the smaller inputs depend mostly on the model kernels.

Using the [same operation counts and optimistic RTX 3060 peak calculation](YOLOVFAST_BENCHMARKS.md#remaining-headroom), median effective throughput rose from 9.56 to 10.91 TFLOP/s. The fastest model by this measure reached 18.46 TFLOP/s. The optimistic dense arithmetic ceiling is 61.50 TFLOP/s. It ignores memory traffic, dependencies, activations, synchronization and differences in accumulation precision. The YOLO11s idealized arithmetic time is 0.35 ms compared with a 2.56 ms graph. Neither that comparison nor the measured FPS proves a theoretical limit. The M2 tests measure actual Core ML runs without assuming a peak rate for its mix of CPU, GPU and Neural Engine work.

## Accuracy and scope

All 7,317 paired output comparisons in the pretrained portion of the CSV matched exactly, covering 42,576 boxes across CUDA, Core ML and CPU. The 12 initialized configurations passed 632 more comparisons. Since those configurations emitted no boxes at the test threshold, they provide no evidence about detection accuracy.

- On the bundled YOLO11s, the two CUDA packages returned identical arrays on all 5,000 COCO val2017 images at confidence 0.001, IoU 0.70 and max_det 300. All 533,745 predictions matched. The same predictions scored **45.922% mAP50–95**, 62.581% AP50 and 49.555% AP75 in the repository evaluator with max_dets 100. The uncapped candidate path ran for 3,484 images.
- At confidence 0.01, a separate 12-model CUDA check matched 35,499 boxes in 960 paired calls. The candidate count exceeded 128 in 301 calls. Each model saw 64 original and 16 resized 1080p frames. This included detectors with 365 and 601 classes.
- On the M2, the bundled YOLO11s matched all 25,675 boxes in 1,000 paired calls at confidence 0.01. The source resolution cycled through 1280×720, 640×480, 1920×1080 and 927×611 to exercise switching between Metal and CPU input preparation.
- The CPU comparison used five frames per model at 640×480, 1280×720, 1920×1080, 1001×873 and 3840×2160. Another 1,920 synthetic decoder comparisons matched all 77,002 boxes, including ties and class counts up to 601.
- The standard models span Ultralytics YOLOv3u, v5u including P6, v8, v9, v10, 11, 12 and 26. Twelve additional configurations used initialized weights with seed 42. These were YOLOv6 n/s/m/l/x, YOLOv8n Ghost, Ghost P2, Ghost P6, P2 and P6, plus YOLO26n P2 and P6. All twelve ran on CPU and CUDA. They test execution only and do not count toward the pretrained medians.
- The package accepts RGB Ultralytics detection heads named `Detect` or `v10Detect`. Coverage excludes native YOLOv1, v2, v4 and v7, legacy anchor-based forks, pose, segmentation, classification and oriented boxes. The parity reference is v1.3 on the same backend. Results cannot guarantee zero regressions on untested inputs or devices.

## Reproduction

Use the [paired benchmark](../scripts/bench_yolovfast.py) with the original v1.3 package at `a11b42f` and v1.4 at `a16e546`. Export each trusted checkpoint once at 640 pixels with default options. The Linux and Mac runs used Ultralytics v8.4.0 release assets. Inference used PyTorch 2.11.0+cu130 on the RTX 3060 and Core ML on the M2. Both versions of the bundled model are byte-for-byte identical across the two ZIPs.

The full timing sweeps measured the warmed CUDA path from round 10 and the Core ML path from round 11, included together at `0d07b13`. Round 12 changed CUDA initialization and rollback only. The final ZIP repeated the CUDA COCO evaluation, the four memory tests and paired 720p runs on YOLO11s, YOLO11x, YOLO26s and YOLO26m.

The benchmark alternates runtime order across six blocks. Each sample includes one complete BGR call with exact resize, normalization, inference, decoding, suppression where applicable and the returned array copy. It excludes JPEG decoding, source frame construction and cold startup, including first-use kernel compilation. Default confidence was 0.25 and IoU was 0.45. FPS gain is 100 × (baseline ms / candidate ms − 1). Each model contributes its own median time per frame. Stage medians need not sum to the end-to-end median. CUDA transfers can finish during the following stage.

The first 16 sorted COCO JPEGs on CUDA and first 12 on Apple were used for equality checks, plus the corresponding resized frames from each block. A repeated source image across models, sizes or devices counts as a separate comparison. Run the commands below for the standard group. For the additional checkpoints, use their own bundle directories and a single size of `1280x720`.

```sh
python scripts/bench_yolovfast.py --packages old/yolovfast release/yolovfast \
  --images "$COCO_IMAGES" --bundles torch/*.torch --backend cuda \
  --frames 10 --check 16 --repeats 6 --sizes 640x480 1280x720 1920x1080 --out cuda.jsonl
python scripts/bench_yolovfast.py --packages old/yolovfast release/yolovfast \
  --images "$COCO_IMAGES" --bundles ml/*.mlmodelc --backend coreml \
  --frames 8 --check 12 --repeats 6 --sizes 640x480 1280x720 1920x1080 --out m2.jsonl
```
