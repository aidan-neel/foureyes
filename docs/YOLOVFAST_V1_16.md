# yolovfast 1.16 benchmark

Six CUDA optimization rounds improved median throughput by **0.28%** over [v1.15](YOLOVFAST_V1_15.md) across 87 pretrained models on an RTX 3060. YOLOE-11s-seg gained **4.75%**, YOLOE-26n-seg gained **4.34%** and YOLOv8n-oiv7 gained **3.58%**. The four original targets gained between **0.08% and 0.41%**. The first timing pass measured median throughput of **2.55× eager PyTorch**. The longer runs used four capture pairs and 96 timed blocks per package per model.

All 79 models that used a change were faster on the longer comparison. Of these, 73 improved in all four capture pairs, five improved in three and one improved in two. Five of the eight unchanged models ran slightly slower overall. [The detailed timings](#slower-and-uncertain-results) include negative results, even on unchanged paths. Small changes may fall within run-to-run variation.

The changes target batch-one inference for static PyTorch models on CUDA. Coverage includes examples from YOLOv1 through YOLOv13 and YOLO26. Results depend on the device, input layout, weights and software stack. Neither the theoretical minimum latency nor a speedup for every YOLO variant has been established.

- [All 87 pretrained models](yolovfast_v116_measurements.csv) include call and replay timings, gains by round, per-pair ranges, warm setup time and memory.
- [Additional configurations](yolovfast_v116_supplemental.csv) cover 12 initialized architectures and 24 input layout tests.
- [Arithmetic comparisons](yolovfast_v116_capacity.csv) relate replay time to the GPU's matrix throughput.

Use [capture_cuda](../src/yolo_patch_forge/fourspeed/yolovfast_pkg/USAGE.md#raw-pytorch-detectors-on-cuda) once per model, input shape, dtype, device, stream and precision setting. Keep the weights and module state fixed. The optional Tensor Core kernels require SM80 or newer. They compile in memory using NVRTC.

```python
from yolovfast import capture_cuda

fast = capture_cuda(model.eval(), example)
predictions = fast(frame)
```

Each timed call copies a GPU-resident input, runs the graph and returns independent copies of the model outputs. GPU replay excludes the copies. Both exclude host preprocessing, upload and any external decoding or NMS. CPU and Apple Silicon support in the [image API](YOLOVFAST_V1_8.md#end-to-end-throughput) received separate functional checks. The reported speed changes apply only to the raw CUDA API.

## Throughput by model

FPS and the longer-run gains come from 96 timed blocks per package across four pairs of fresh captures. The pair count reports how many of the four had lower median latency with v1.16. The first, repeat and GPU replay columns show gains from separate shorter tests.

| Model | v1.15 FPS | v1.16 FPS | Longer run | Faster pairs | First | Repeat | GPU replay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | 495.75 | 497.54 | +0.36% | 4/4 | +0.37% | +0.53% | +0.42% |
| YOLO11x | 84.89 | 84.96 | +0.08% | 4/4 | +0.12% | +0.12% | +0.09% |
| YOLO26s | 419.40 | 420.57 | +0.28% | 4/4 | +0.25% | +0.40% | +0.21% |
| YOLO26m | 197.06 | 197.86 | +0.41% | 4/4 | +0.41% | +0.35% | +0.45% |
| YOLOv1 Tiny | 2396.00 | 2395.87 | -0.01% | 2/4 | -0.22% | -0.23% | -0.21% |
| YOLOv2 Tiny | 2553.52 | 2553.70 | +0.01% | 2/4 | +0.09% | -0.22% | +0.10% |
| YOLOv3 Tiny | 2287.31 | 2286.94 | -0.02% | 2/4 | +0.45% | -0.02% | +0.36% |
| YOLOv4 Tiny | 1688.86 | 1689.58 | +0.04% | 2/4 | +0.02% | -0.24% | -0.07% |
| YOLOv7 Tiny | 1302.10 | 1302.23 | +0.01% | 2/4 | +0.06% | -0.08% | +0.05% |
| YOLOv3-tinyu | 698.45 | 699.30 | +0.12% | 3/4 | +0.17% | +0.21% | +0.11% |
| YOLOv3u | 62.95 | 62.99 | +0.06% | 4/4 | +0.03% | +0.08% | +0.02% |
| YOLOv5n | 858.36 | 859.33 | +0.11% | 4/4 | +0.30% | +0.22% | +0.42% |
| YOLOv6n | 438.09 | 438.51 | +0.10% | 4/4 | +0.09% | +0.06% | +0.21% |
| YOLOv5nu | 733.04 | 736.14 | +0.42% | 4/4 | +0.45% | +0.48% | +0.41% |
| YOLOv8n | 802.90 | 807.59 | +0.58% | 4/4 | +0.28% | +0.65% | +0.25% |
| YOLOv9t | 354.06 | 354.96 | +0.26% | 4/4 | +0.19% | +0.28% | +0.24% |
| YOLOv9m | 130.21 | 130.30 | +0.07% | 3/4 | -0.03% | +0.06% | +0.02% |
| YOLOv10n | 694.48 | 697.90 | +0.49% | 4/4 | +0.58% | +0.64% | +0.73% |
| YOLOv10x | 69.88 | 70.63 | +1.07% | 4/4 | +1.06% | +1.05% | +1.08% |
| YOLOv8n-oiv7 | 533.99 | 553.13 | +3.58% | 4/4 | +3.38% | +3.65% | +3.78% |
| YOLO11n | 818.08 | 821.86 | +0.46% | 4/4 | +0.49% | +0.49% | +0.51% |
| YOLO26n | 705.31 | 707.96 | +0.38% | 4/4 | +0.43% | +0.41% | +0.30% |
| YOLO12s | 323.22 | 323.87 | +0.20% | 4/4 | +0.29% | +0.14% | +0.29% |
| YOLOv13n | 413.88 | 414.46 | +0.14% | 4/4 | -0.01% | +0.14% | +0.02% |
| YOLO11n-seg | 604.52 | 606.50 | +0.33% | 4/4 | +0.40% | +0.46% | +0.30% |
| YOLOv8n-cls | 3558.04 | 3556.28 | -0.05% | 2/4 | +0.21% | -0.16% | +0.19% |
| YOLO11n-cls | 2694.27 | 2692.78 | -0.06% | 1/4 | -0.18% | +0.05% | -0.25% |
| YOLO26n-cls | 2695.48 | 2693.63 | -0.07% | 1/4 | +0.00% | -0.35% | -0.13% |
| YOLO11n-pose | 654.30 | 655.31 | +0.16% | 3/4 | +0.19% | -0.06% | +0.34% |
| YOLO26n-obb | 642.99 | 644.04 | +0.16% | 4/4 | +0.43% | +0.29% | +0.48% |
| YOLO11n-grayscale | 817.94 | 820.83 | +0.35% | 4/4 | +0.37% | +0.76% | +0.42% |
| YOLOE-11s-seg | 146.63 | 153.59 | +4.75% | 4/4 | +4.80% | +4.86% | +5.00% |
| YOLOE-26n-seg | 214.06 | 223.35 | +4.34% | 4/4 | +4.30% | +4.35% | +4.48% |

## Throughput by group

Each model contributes one gain to its group median. Only the longer run determines the faster count and the range.

| Group | Faster on longer run | First | Repeat | Longer run | GPU replay | Longer run range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All pretrained | 82/87 | +0.30% | +0.30% | +0.28% | +0.31% | -0.07% to +4.75% |
| At least one change active | 79/79 | +0.32% | +0.35% | +0.33% | +0.34% | +0.06% to +4.75% |
| No change active | 3/8 | +0.04% | -0.19% | -0.01% | -0.01% | -0.07% to +0.04% |
| Legacy models | 5/7 | +0.09% | -0.08% | +0.01% | +0.10% | -0.02% to +0.11% |
| Ultralytics detectors | 59/59 | +0.36% | +0.41% | +0.38% | +0.35% | +0.06% to +3.58% |
| iMoonLab YOLOv13 | 4/4 | +0.13% | +0.15% | +0.13% | +0.07% | +0.10% to +0.19% |
| Other heads and inputs | 14/17 | +0.29% | +0.22% | +0.16% | +0.30% | -0.07% to +4.75% |

| Family or task | Faster on longer run | First | Repeat | Longer run | GPU replay | Longer run range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLOv3u | 3/3 | +0.05% | +0.15% | +0.10% | +0.05% | +0.06% to +0.12% |
| YOLOv5u | 10/10 | +0.35% | +0.38% | +0.39% | +0.35% | +0.09% to +0.54% |
| YOLOv8 | 10/10 | +0.53% | +0.64% | +0.64% | +0.55% | +0.09% to +3.58% |
| YOLOv9 | 5/5 | +0.19% | +0.23% | +0.25% | +0.24% | +0.07% to +0.38% |
| YOLOv10 | 6/6 | +0.41% | +0.40% | +0.36% | +0.43% | +0.09% to +1.07% |
| YOLO11 | 5/5 | +0.37% | +0.49% | +0.40% | +0.42% | +0.08% to +0.46% |
| YOLO12 | 5/5 | +0.29% | +0.25% | +0.33% | +0.29% | +0.12% to +0.47% |
| YOLO26 | 15/15 | +0.43% | +0.41% | +0.41% | +0.43% | +0.18% to +2.14% |
| Segmentation | 3/3 | +0.40% | +0.24% | +0.33% | +0.36% | +0.31% to +0.35% |
| Classification | 0/3 | +0.00% | -0.16% | -0.06% | -0.13% | -0.07% to -0.05% |
| Pose | 3/3 | +0.16% | -0.01% | +0.11% | +0.25% | +0.09% to +0.16% |
| Oriented boxes | 3/3 | +0.43% | +0.29% | +0.14% | +0.37% | +0.11% to +0.16% |
| Grayscale | 1/1 | +0.37% | +0.76% | +0.35% | +0.42% | — |
| YOLOE segmentation | 2/2 | +4.55% | +4.60% | +4.55% | +4.74% | +4.34% to +4.75% |
| World | 2/2 | +0.24% | +0.23% | +0.20% | +0.20% | +0.17% to +0.23% |

## Rounds 75–80

Each step compares independently captured graphs immediately before and after the change. The step median covers only models that used that change. Cumulative gains compare all 87 models with v1.15, so they can move slightly when most models run identical code. The CSV lists all 522 adjacent comparisons.

| Round | Change | Faster / active | Step median | Step range | Cumulative |
| --- | --- | ---: | ---: | ---: | ---: |
| 75 | Fuse eligible TF32 projections with normalization and activation | 2/2 | +2.53% | +2.39% to +2.67% | -0.01% |
| 76 | Read private FP32 inputs directly without concatenation | 2/2 | +1.81% | +1.43% to +2.19% | +0.02% |
| 77 | Use narrow tiles for low-channel FP16 layout conversions | 42/50 | +0.10% | -0.20% to +0.28% | +0.06% |
| 78 | Write class probabilities into the prediction buffer | 68/74 | +0.12% | -0.03% to +3.73% | +0.17% |
| 79 | Widen tiles for large 128-channel FP16 projections | 17/17 | +0.21% | +0.13% to +0.32% | +0.25% |
| 80 | Tune 20×20 and 40×40 projections for long reductions | 25/25 | +0.15% | +0.01% to +1.04% | +0.31% |

**FP32 projections.** Switching to channels-last storage changed results on 38 of 105 convolution shapes in the initial trials. Three of 30 TF32 projection shapes also disagreed with PyTorch. The selected path requires the caller to allow cuDNN TF32. Capture checks strides and convolution bits before normalization on the actual input and two probes. A mismatch keeps the native operation. The two YOLOE models used 18 projections in total, including seven that read multiple inputs directly. These checks cannot prove agreement on all possible inputs.

**Feature maps and predictions.** Smaller blocks reduced wasted work when transposing narrow maps. The class head can now write PyTorch sigmoid results directly into a prediction tensor when the only consumer joins them to the box coordinates. On YOLOv8n-oiv7 this step gained 3.73% in isolation. One profiled concatenation kernel fell from 78.9 to 15.9 μs per replay. A shared intermediate retains the original path.

**Projection sizes.** On 160×160 maps with 128 input and output channels, doubling the output tile from 64 to 128 channels reduced one dense projection from 69.1 to 56.1 μs. On the smaller maps we timed multiple layers with distinct inputs and weights. For a dense 256-to-128 projection on a 20×20 map, the native path took 6.57 μs versus 6.78 μs for the 32×64 tile. The dense case stays native.

**Discarded candidates.** Extra shared-memory buffers and fixed reduction lengths gave no consistent broad improvement. Separate vector copies still moved the full class tensor. None of the 24 pooling variants consistently improved the nine tested shapes. The previous Tiny pooling kernel remains in use.

## Additional configurations and layouts

The 12 initialized models check shapes and arithmetic with seeded weights. They have no accuracy score. The other tests compare two explicit input layouts on 12 pretrained models. Each layout has its own eager reference. The main RGB sweep uses a batch stride of three, which differs from the canonical channels-last stride even at batch one.

| Input | Faster on longer run | First | Repeat | Longer run | Longer run range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initialized architectures | 12/12 | +0.22% | +0.22% | +0.27% | +0.02% to +1.63% |
| Contiguous NCHW | 12/12 | +0.25% | +0.36% | +0.28% | +0.03% to +4.78% |
| Canonical channels-last | 12/12 | +0.17% | +0.09% | +0.13% | +0.01% to +0.38% |

| Channels-last model | Round 78 alone | First | Repeat | Longer run |
| --- | ---: | ---: | ---: | ---: |
| YOLOv3-tinyu | -0.01% | +0.01% | -0.17% | +0.06% |
| YOLOv5nu | +0.25% | +0.19% | +0.36% | +0.38% |
| YOLOv8n | +0.35% | +0.32% | +0.34% | +0.29% |
| YOLOv9t | +0.16% | +0.18% | +0.19% | +0.12% |
| YOLOv10n | +0.28% | +0.25% | +0.06% | +0.16% |
| YOLO11s | +0.25% | +0.11% | +0.09% | +0.19% |
| YOLO11x | +0.03% | +0.03% | +0.06% | +0.03% |
| YOLO12s | +0.12% | +0.32% | -0.08% | +0.09% |
| YOLO26s | +0.17% | +0.13% | +0.08% | +0.15% |
| YOLO26m | +0.05% | +0.17% | +0.03% | +0.06% |
| YOLO11n-pose | +0.06% | -0.11% | +0.36% | +0.01% |
| YOLOE-11s-seg | +0.18% | +0.18% | +0.14% | +0.17% |

## Slower and uncertain results

Every case with a nonpositive gain in at least one wall-clock comparison appears here. All five longer-run declines were on models that used none of the new paths. The eight unchanged models used the same ordered CUDA event names, and all existing custom SM86 kernels retained identical machine code. The observed range on those models was −0.069% to +0.043%. This range is descriptive and does not define a noise threshold for other models.

| Model | Input | First | Repeat | Longer test |
| --- | --- | ---: | ---: | ---: |
| YOLOv1 Tiny | Standard | -0.22% | -0.23% | -0.0054% |
| YOLOv2 Tiny | Standard | +0.09% | -0.22% | +0.0069% |
| YOLOv3 Tiny | Standard | +0.45% | -0.02% | -0.0158% |
| YOLOv4 Tiny | Standard | +0.02% | -0.24% | +0.0427% |
| YOLOv7 Tiny | Standard | +0.06% | -0.08% | +0.0103% |
| YOLOv8n-pose | Standard | +0.16% | -0.01% | +0.0884% |
| YOLOv8n-cls | Standard | +0.21% | -0.16% | -0.0493% |
| YOLO11n-pose | Standard | +0.19% | -0.06% | +0.1554% |
| YOLO11n-cls | Standard | -0.18% | +0.05% | -0.0553% |
| YOLO26n-cls | Standard | +0.00% | -0.35% | -0.0687% |
| YOLOv13n | Standard | -0.01% | +0.14% | +0.1401% |
| YOLOv8m | Standard | -0.01% | +0.12% | +0.0860% |
| YOLOv9m | Standard | -0.03% | +0.06% | +0.0668% |
| YOLOv3-tinyu | NCHW | -0.05% | +0.13% | +0.1516% |
| YOLOv3-tinyu | Channels-last | +0.01% | -0.17% | +0.0567% |
| YOLO12s | Channels-last | +0.32% | -0.08% | +0.0928% |
| YOLO11n-pose | Channels-last | -0.11% | +0.36% | +0.0062% |

Each active step with a nonpositive gain received an additional 96-block comparison across four capture pairs. These are adjacent-round GPU timings. All 14 retests turned positive, from +0.002% to +0.289%. The smallest changes are inconclusive. The first result stays in the CSV alongside the retest.

| Model | Round | First step gain | Longer test |
| --- | ---: | ---: | ---: |
| YOLO26n-obb | 77 | -0.01% | +0.0134% |
| YOLO11s | 77 | -0.14% | +0.0862% |
| YOLO12n | 77 | -0.10% | +0.2096% |
| YOLO26n-distill | 77 | -0.03% | +0.1818% |
| YOLO11l | 78 | -0.03% | +0.0748% |
| YOLO11m | 77 | -0.05% | +0.0553% |
| YOLO26n | 78 | -0.02% | +0.2891% |
| YOLOv10l | 78 | -0.00% | +0.0425% |
| YOLOv8s | 77 | -0.20% | +0.1280% |
| YOLOv8x | 78 | -0.00% | +0.0170% |
| YOLOv9c | 78 | -0.03% | +0.0021% |
| YOLOv9s | 78 | -0.03% | +0.0915% |
| YOLO26l-objv1-150 | 77 | -0.05% | +0.0935% |
| YOLO26s-objv1-150 | 77 | -0.09% | +0.0941% |

## Setup and memory

With capture order balanced across four pairs, the median increase in warm setup time was **2.45 ms** across all 87 models. For the 79 models using at least one change, it was **2.74 ms**, with a median of **153 calls** to recover the extra setup time. YOLO26s took an estimated 1,431 calls. The largest measured increase in retained PyTorch allocations was 1.58 MiB. These estimates depend on allocator state and timing variation.

The shorter repeat captured v1.16 first every time and showed a median setup increase of 18.23 ms. The balanced test prewarmed both packages and created v1.16 first in two of the four pairs. The table uses those balanced estimates. Zero calls means the warm setup time did not increase.

| Model | v1.15 warm ms | v1.16 warm ms | Warm capture Δ ms | Estimated calls to recover extra warm setup | Additional MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | 130.15 | 129.78 | -0.37 | 0 | +0.25 |
| YOLO11x | 324.46 | 331.58 | +7.11 | 787 | +0.00 |
| YOLO26s | 176.58 | 186.12 | +9.53 | 1431 | +0.00 |
| YOLO26m | 216.38 | 216.85 | +0.47 | 24 | +0.00 |
| YOLOE-11s-seg | 125.08 | 138.79 | +13.70 | 45 | -0.53 |
| YOLOE-26n-seg | 165.68 | 183.34 | +17.66 | 91 | +0.24 |
| YOLOv8n-oiv7 | 94.87 | 99.33 | +4.46 | 69 | +0.68 |
| YOLOv10x | 298.13 | 315.74 | +17.61 | 116 | -0.03 |

In four fresh processes per package, median first YOLO11s capture took 1.09 s on v1.15 and 1.10 s on v1.16. This includes in-memory compilation after three eager forwards. System caches remained in place.

## Output checks

- Each of the 87 models matched eager PyTorch on 128 inputs and 80 more with the capture and image orders reversed. The first pass checked 81,024 tensors containing 56,526,801,920 values. A further 640 comparisons checked original prompt and stride attributes. Each intermediate graph matched v1.15 on 13 inputs per model.
- YOLO11s, YOLO26s, YOLO11n-obb, YOLO26n-obb, YOLOE-11s-seg and YOLOE-26n-seg matched eager PyTorch and v1.15 across 120,832,000,000 raw values on all 5,000 COCO val2017 images. This includes the first 128 images. These checks compare tensor structure, shapes, dtype and exact values. They do not measure task accuracy for segmentation or oriented boxes.
- The bundled YOLO11s image API matched v1.15 on 533,745 detections. COCO mAP50–95 was 45.922%, mAP50 was 62.581% and mAP75 was 49.555%. Visual inspection of four scenes confirmed matching decoded boxes on YOLO11s, YOLO26s, YOLO12s and YOLOv9e. YOLO11s and YOLO12s still missed the second zebra.
- Of 288 synthetic FP32 shapes, 254 selected the new path. All 8,128 bit comparisons passed, including inputs at TF32 rounding boundaries and both dense and split inputs. Of 1,008 synthetic FP16 head shapes, 845 selected a fused kernel. All 20,280 additional inputs matched before and after bias.
- Both packages replay from an aligned input copy. An intentionally misaligned eager input changed 20 to 28 values per frame in a separate convolution. Both captures matched eager on the aligned clone. Reference comparisons need the same alignment because cuDNN can change algorithms.
- The CPU suite passed 1,135 tests. The focused suites passed 553 on Linux with CUDA and 43 on Apple Silicon. The package passed standalone CPU, CUDA and Core ML smoke checks. NVRTC compiled for 12 targets, including the optional matrix module for SM80 and newer. CUDA execution was tested on SM86 only.

## Remaining headroom

| Model | Reference | GFLOPs counted | Replay ms | Effective TFLOP/s | Arithmetic estimate ms | At measured rate ms | Convolution and GEMM share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s | FP16 | 21.59 | 1.9311 | 11.18 | 0.7021 | 0.7808 | 80.7% |
| YOLO11x | FP16 | 195.27 | 11.6517 | 16.76 | 6.3502 | 7.0616 | 90.3% |
| YOLO26s | FP16 | 22.78 | 2.2706 | 10.03 | 0.7406 | 0.8236 | 81.9% |
| YOLO26m | FP16 | 75.01 | 4.9107 | 15.28 | 2.4393 | 2.7126 | 88.3% |
| YOLO11n-cls | FP16 | 0.39 | 0.3657 | 1.07 | 0.0127 | 0.0142 | 66.6% |
| YOLOv3u | FP16 | 282.55 | 15.7810 | 17.90 | 9.1884 | 10.2178 | 84.2% |
| YOLOv8n | FP16 | 8.74 | 1.1702 | 7.47 | 0.2844 | 0.3162 | 74.9% |
| YOLOv13n | FP16 | 7.25 | 2.3667 | 3.06 | 0.2357 | 0.2621 | 59.6% |
| YOLOE-11s-seg | TF32 | 34.69 | 6.3260 | 5.48 | 2.2562 | 2.5090 | 64.6% |
| YOLOE-26n-seg | TF32 | 12.97 | 4.2492 | 3.05 | 0.8438 | 0.9383 | 60.6% |

The arithmetic estimates use 28 SMs and the maximum reported clock of 2,145 MHz. NVIDIA lists 512 dense FP16 fused multiply-adds per SM per cycle for GA10x with FP16 accumulation in [Table 6](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf#page=25). Applying the [GeForce ratios for FP16, FP32 accumulation and TF32](https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.1.pdf#page=14) gives an estimated 256 or 128 fused multiply-adds per cycle per SM for FP16 or TF32 with FP32 accumulation. That gives 30.75 and 15.38 TFLOP/s respectively. The main CSV retains the older 61.50 TFLOP/s FP16-accumulation estimate for comparison to earlier reports.

The fastest isolated matrix benchmarks reached 27.65 TFLOP/s for FP16 and 13.83 TFLOP/s for TF32 with FP32 accumulation. The table divides direct operation counts by the estimated arithmetic ceiling and by these measured rates. Neither calculation is a bound on whole-model latency. Convolution algorithms can change the operation count, and the estimates omit data movement, non-matrix operations, launch gaps and dependencies.

Convolutions and matrix products took a median 76.70% of profiled GPU time, including 90.35% on YOLO11x. Removing every standalone layout conversion at fixed cost for all other events would increase median throughput by about 6.23%. That hypothetical assumes no conversion cost moves into another kernel. The largest remaining opportunities depend on the shapes and the arithmetic used by the native convolutions.

## Reproduction

The Linux tests used a Ryzen 5 5600, RTX 3060 12 GB, PyTorch 2.11.0+cu130 and Ultralytics 8.4.230. The first 128 COCO val2017 images in filename order were resized with OpenCV, converted to RGB and scaled to [0, 1]. Grayscale used the first channel. YOLOE used FP32. Other models used FP16. The five Tiny models used PyTorch ports of the Darknet weights.

The first two wall comparisons synchronized around blocks of eight calls, keeping outputs alive through each block. After two warmups, the first pass timed 12 blocks and the repeat timed eight. The repeat reversed image order and capture order. The longer run used 24 measured blocks and two warmups per pair, checking 832 outputs per case against v1.15. The seven graphs used for the round comparisons ran in rotating and reversed order with CUDA events around four replays per block for 12 timed blocks.

The `yolovfast-v1.16-benchmarks.zip` archive includes samples, hashes, commit IDs for intermediate builds, profiling summaries, experimental scripts and `REPRODUCE.md`. Running `python -I summarize.py` in the extracted directory with NumPy validates the saved measurements and rebuilds the three CSVs. Model weights and images are excluded from the evidence archive. Its SHA-256 is `cd9635215db0b0c679b7b374f06a700b5ad1037db6dce11185b1938671bd4148`.

The `yolovfast-v1.16.zip` inference package grew by 3,987 bytes to 35,271,478 bytes. All eight bundled model files match v1.15 byte for byte. It ships without custom native libraries. Its SHA-256 is `10b9099d281c429cc7d03865523417db1260ed46401ea45c62ca166ea6bfb7fc`.
