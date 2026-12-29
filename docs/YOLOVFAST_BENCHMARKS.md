# yolovfast 1.3 benchmark

See the [v1.4 benchmark](YOLOVFAST_V1_4.md) for rounds 7–12, including CUDA graph changes, Metal resizing, additional checkpoints and 1080p results.

The comparison covers 44 pretrained RGB object detectors across YOLOv3u, v5u (including P6), v8, v9, v10, 11, 12 and 26. Each pair ran the same compiled weights on the same machine. A positive change means higher FPS. Each checkpoint contributes one value to its group median. The [measurements](yolovfast_measurements.csv) include every model, slower runs, forward times and per-stage timings.

| Hardware | Input | Median FPS change | Faster models | Range |
|---|---|---:|---:|---:|
| RTX 3060 | 640×480 | +9.5% | 44/44 | +2.9% to +36.1% |
| RTX 3060 | 1280×720 | +42.5% | 44/44 | +13.5% to +130.0% |
| Apple M2 | 640×480 | −0.6% | 16/44 | −4.6% to +6.0% |
| Apple M2 | 1280×720 | +29.4% | 44/44 | +3.1% to +109.8% |

The M2 at 640×480 had little to gain from resizing because the image already fits the 640-pixel canvas. The initial median was slightly slower. We retested all eight slowdowns over 2%, plus YOLO11s and YOLO26s, reversing package load order and timing 12 blocks of 16 frames. Of the eight, 2 remained more than 2% slower in the second run. The median across the eight changed from −3.8% to +0.4%. The table keeps the first measurements. The CSV also includes the retest in `confirm_fps_change_pct`.

In that retest YOLO11m lost 2.1% and YOLOv10b lost 6.5%. A third test alternated runtimes on each frame with a single shared Core ML instance for 20 blocks of 16 frames. The losses narrowed to 0.38% and 0.56% respectively. Median preprocessing plus decoding took 0.702 → 0.721 ms on YOLO11m and 0.636 → 0.639 ms on YOLOv10b. These runs leave a small speed regression possible at 640×480.

## Selected models

Each cell gives baseline and optimized milliseconds per frame. Lower is faster.

| Model | RTX 3060 640×480 | RTX 3060 1280×720 | M2 640×480 | M2 1280×720 |
|---|---:|---:|---:|---:|
| YOLO11s | 4.08 → 3.49 | 7.61 → 4.35 | 4.14 → 4.19 | 8.81 → 5.17 |
| YOLO11x | 17.75 → 16.92 | 21.83 → 17.91 | 32.87 → 33.08 | 34.20 → 31.16 |
| YOLO26s | 4.32 → 3.53 | 7.67 → 4.41 | 4.16 → 4.15 | 8.30 → 5.00 |
| YOLO26m | 7.77 → 7.04 | 11.35 → 7.94 | 11.90 → 11.86 | 16.05 → 12.51 |
| YOLOv5nu | 2.64 → 2.01 | 6.71 → 2.92 | 2.46 → 2.43 | 7.51 → 4.15 |
| YOLOv8n | 2.81 → 2.21 | 6.47 → 3.06 | 2.27 → 2.25 | 7.04 → 3.38 |
| YOLOv10n | 2.58 → 2.01 | 6.02 → 2.88 | 1.94 → 1.96 | 7.02 → 3.35 |
| YOLO12n | 3.44 → 2.80 | 6.79 → 3.64 | 4.36 → 4.42 | 8.51 → 5.15 |

## Six optimization rounds

The RTX 3060 ran all five variants of rounds 1–4 in one process for YOLOv3-tinyu, v5nu, v8n, v9t, v10n, 11s, 11x, 12n and 26s. Each row shows the median of the per-model FPS changes over the previous round, using ten blocks of 12 frames. The cumulative column compares each version directly with 1.2. Independent medians do not compound.

| Round | Change | 640×480 step | 720p step | 720p cumulative |
|---|---|---:|---:|---:|
| 1 | Gather candidates across all detection levels | +16.7% | +5.7% | +5.7% |
| 2 | Capture filtering and pinned transfers in the CUDA graph | +4.9% | +1.5% | +9.7% |
| 3 | Batch the overlap math in greedy NMS | +0.1% | −1.4% | +6.3% |
| 4 | Resize and normalize directly on CUDA | +0.2% | +99.4% | +128.0% |

The NMS change had a mixed effect on full detection time. In isolation, greedy suppression and score selection for 64 synthetic candidates took 1.152 → 0.188 ms on a Ryzen 5 5600. For two candidates the cost rose from 0.070 to 0.073 ms. All 1,152 synthetic comparisons matched, including tied scores, duplicate boxes, class-aware and class-agnostic suppression, and limits of 1, 13 and 300.

**Round 5** used tiled integer averaging on the CPU and M2. It preserved rounding after each axis. All 44 trained M2 models improved at 720p with a median FPS gain of 15.3% over 1.2.

**Round 6** used Accelerate to compute both rounded averages and write the selected columns to the Core ML input planes. On the M2, standalone 720p resizing took 4.82 ms in 1.2, 3.59 ms in round 5 and 1.06 ms in round 6 in the same test. All 201 tested sizes matched the previous pixels and preserved the padding. The final 720p M2 sweep measured +29.4% over 1.2.

On the Ryzen 5 5600 using one thread, 720p BGR preprocessing alone fell from 4.57 to 1.57 ms. This test used 24 alternating runs of each runtime and three random inputs. The CPU model still uses FP32.

Two experiments were rejected. Changing CUDA convolution weight layout changed the returned detections in 40/40 YOLO11s and 38/40 YOLO26s comparisons. Freezing the CPU TorchScript graph had mixed speed results, including a YOLOv10n slowdown from 31.32 to 35.75 ms.

## Remaining headroom

At 640×480 the RTX 3060 forward pass alone took a median 92.2% of optimized end-to-end latency. At 720p it took 83.7%. The median gaps were 0.58 and 1.46 ms respectively. These measurements estimate the remaining room around the current model graph. The M2 forward measurement includes a synchronous Core ML call and can exceed a paired total due to timing variability.

For a deliberately optimistic hardware reference, the tested card reported 28 SMs and a maximum SM clock of 2.145 GHz. With [NVIDIA’s GA10x dense FP16 throughput, Table 6](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf#page=25), the arithmetic peak for FP16 accumulation is 28 × 2.145 × 512 × 2 / 1,000 = 61.50 TFLOP/s. The CSV divides each graph’s counted GFLOPs by that rate. YOLO11s gives 0.35 ms of idealized arithmetic versus 2.92 ms of measured forward time. The idealized estimate assumes full utilization at the maximum clock and ignores precision constraints and all other work. Different algorithms and accumulator precision can change the operation count and rate.

The 3060 sustained 27.34 TFLOP/s on an 8192² FP16 matrix multiplication using PyTorch. The 44 models sustained a median 9.52 TFLOP/s for counted convolutions and batched matrix multiplications during the forward pass. This comparison omits activations, memory traffic and other work. The microbenchmark measures dense arithmetic. Further detector speedups depend on faster convolution and attention kernels as well as reducing memory traffic.

## Parity and scope

**Bundled YOLO11s on CUDA** returned identical arrays on all 5,000 COCO val2017 images at confidence 0.001 and IoU 0.70. Both runtimes scored 45.922% mAP50–95 and 62.581% AP50. The repository’s COCO evaluator scored all 533,745 predictions once after exact equality checks, using at most 100 detections per category per image. The 128-row buffer overflowed on 3,484 images and the fallback retained all qualifying candidates.

- Trained models had zero detection mismatches in 7,392 paired checks on CUDA and Core ML and 264 additional CPU checks. A check compares entire output arrays, including order, classes, scores and coordinates. It is one model and frame comparison, and source images repeat across models and sizes.
- An additional 2,950 CUDA comparisons across eight models matched all 20,174 returned boxes. Confidence was 0.25 for 2,750 comparisons and 0.01 for 200. The overflow path ran 118 times, preserving candidates beyond the first 128.
- Five YOLOv6 configurations (n/s/m/l/x) used initialized weights with seed 42. Their rows are marked `initialized` and excluded from the trained results. They test execution only. No native YOLOv1, v2, v4 or v7 implementation, segmentation, pose, oriented boxes or third-party model forks were benchmarked.
- The baseline is the 1.2 runtime at `6448e8c`. The new exporter also accepts `v10Detect`, so the 1.2 runtime consumed the same newly compiled YOLOv10 bundles. Runtime parity does not establish accuracy against stock Ultralytics or guarantee identical results on unseen frames, hardware or software.

## Reproduction

Use the [benchmark script](../scripts/bench_yolovfast.py) with the extracted 1.2 package first, followed by the candidate. Export trusted local detection checkpoints once per backend at 640×640 with default options. This sweep used the standard RGB detection weights from Ultralytics assets v8.4.0, Ultralytics 8.4.230, PyTorch 2.11.0+cu130 on Linux, and Core ML on macOS 15.0.1. The input directories contained COCO val2017 JPEGs sorted by filename.

```sh
python scripts/bench_yolovfast.py --packages old/yolovfast new/yolovfast \
  --images "$COCO" --backend cuda --bundles bundles/*.torch \
  --check 32 --frames 16 --repeats 6 --sizes 640x480 1280x720 --out cuda.jsonl
python scripts/bench_yolovfast.py --packages old/yolovfast new/yolovfast \
  --images "$COCO" --backend coreml --bundles bundles/*.mlmodelc \
  --check 24 --frames 12 --repeats 6 --sizes 640x480 1280x720 --out coreml.jsonl
```

Each warmed batch-one call includes BGR conversion, exact letterboxing, inference, decoding, suppression where applicable and copying the returned array. Timings exclude loading, compilation, JPEG decoding and creation of the source frames. The 640×480 and 720p dimensions refer to input frames. Both use a 640×640 model. Confidence was 0.25 and IoU was 0.45. Each resolution checks both original and resized images. The script alternates execution order and reports the median block time per frame. FPS change equals 100 × (baseline ms / optimized ms − 1).

To repeat the 5,000-image check, use the bundled YOLO11s in each ZIP with `backend="cuda"`, `conf=0.001`, `iou=0.70` and `max_det=300`. For each ID from [CocoDataset("full5000")](../src/yolo_patch_forge/fourspeed/coco_eval.py), load the original RGB image, compare both outputs with `np.array_equal` and score the predictions with `evaluate_coco_predictions(..., max_dets=100)`.

The CUDA sweep used the inference path from round 4. Rounds 5 and 6 changed CPU and Mac resizing. The 640×480 Mac measurements are from round 5 and skip resizing. The Mac 720p measurements are from round 6. The CPU sweep checked six frames per model, including 720p and two fractional resize ratios. Separate background workloads were possible, so interpret small timing changes cautiously.
