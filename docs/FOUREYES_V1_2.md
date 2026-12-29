# Foureyes 1.2

[Download the release](https://github.com/aidan-neel/foureyes/releases/tag/foureyes-v1.2) and keep the extracted `foureyes/` directory together. The flagship retains the model name `foureyes_v1`. This version retires the separate Flash package. See the [package guide](../src/yolo_patch_forge/defense/foureyes_pkg/USAGE.md) for the scan, mitigation and video APIs.

The same ZIP runs on Apple Silicon with Core ML and NumPy, or on NVIDIA CUDA and CPU with PyTorch and NumPy. Both model formats include the YOLO evidence extractor. The runtime needs no custom shared libraries, Ultralytics or separate YOLO checkpoint.

## Apple M2 timing

The M2 study compared the frozen flagship before and after 20 optimization rounds. Each workload used 20 warmups and 100 timed scans in a fresh process. FPS is the reciprocal of median end-to-end latency. The primary model can finish a scan early. A clean frame usually runs the secondary model, and a borderline frame may also trigger a closer look at part of the image.

| Input and path | Earlier flagship median | Final median | Final p95 | Final FPS |
| --- | ---: | ---: | ---: | ---: |
| 640 RGB primary hit | 59.10 ms | 30.35 ms | 32.64 ms | 33.0 |
| 640 RGB clean | 107.72 ms | 45.49 ms | 48.02 ms | 22.0 |
| 640 RGB borderline | 156.92 ms | 69.78 ms | 72.59 ms | 14.3 |
| 1080p BGR primary hit | 97.59 ms | 35.53 ms | 37.60 ms | 28.1 |
| 1080p BGR clean | 135.67 ms | 50.57 ms | 52.70 ms | 19.8 |

Final numbers use `models.foureyes_v1.fp16.timing` in the [M2 results](../runs/fourspeed/foureyes_vendor_m2_results.json). A separate timing run of the selected configuration measured 30.22 ms and 45.34 ms on the first two workloads, as quoted in the package guide. Flash measured 44.67 ms on the 640 clean workload. The flagship still takes slightly longer on that input. The release ZIP contains both model formats, so verify its hash using the release checksums. The older Core ML archive hashes in the study apply only to those earlier packages.

## Output checks

The 247-case comparison against the frozen reference covered 200 clean, 41 stress and six edge inputs on M2. Both operating points matched on all cases. There were no box-count disagreements. The maximum absolute score difference was 0.21142 and mean absolute difference was 0.02210. Minimum mask IoU was 0.9840 and mean IoU was 0.9990. The selected model uses FP16 weights.

We also compared the published 1.1 flagship and the 1.2 release candidate on the same 60 recorded frames, letterboxed to 640×640. Each version and backend loaded its own packaged weights. The model name, checkpoint and operating thresholds stayed fixed. The results below apply individually to Apple M2 Core ML, Linux RTX 3060 CUDA and Linux CPU. Windows was not tested.

| Gate | First clip | Second clip | Blank false positives | Clean false positives | Changed decisions per backend |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recall | 11/11 | 11/11 | 0/24 | 0/14 | 0/60 |
| Strict | 5/11 | 10/11 | 0/24 | 0/14 | 0/60 |

Both versions missed the same seven visible frames at the strict threshold, at zero-based indices 2, 3, 4, 7, 16, 18 and 23. Recall caught all of them. No earlier hit was lost. The CPU mask review confirmed all 22 visible patches had corresponding masks and all 38 control masks were empty at the recall threshold.

| Backend | Maximum absolute score difference | Mean absolute score difference |
| --- | ---: | ---: |
| Apple M2 Core ML | 0.201989 | 0.021604 |
| RTX 3060 CUDA | 0.026464 | 0.004098 |
| Linux CPU | 0.005348 | 0.001193 |

These differences compare versions on the same backend. Scores and segmentation boundaries can differ across devices.

## Portable export and release verification

Earlier direct exports selected only the host format by default. On Apple Silicon, `export_model()` now builds both Core ML and TorchScript. Use `target="both"` to request the combined export explicitly. A fresh export in a Forge checkout produced five Core ML bundles and two TorchScript stages. We ran it on M2 Core ML and CPU, copied the folder to Linux, and checked automatic CUDA selection on a patch frame and two controls. Its decisions and box counts matched the packaged model on those three frames.

For conversion we used Python 3.12, PyTorch 2.11.0, coremltools 9.0 and NumPy 2.3.5. With NumPy 2.5.5, the coremltools converter failed while casting an array to a scalar. The packaged inference models ran with NumPy 2.5.5. A separate CPU repeat differed by up to 0.00000122 in score, with identical decisions, box counts and stage selection.

`foureyes_v1.zip` contains 41 files and is 449,488,749 bytes. Its SHA-256 is `3ca4188c17c969951099a05fbeb1af02e94a2d7140a9b321e13f5830ffe611b9`. All 28 model and metadata files match the M2 study bundle byte for byte. Changes since that build cover the public exporter, automatic selection and usage guide. The final guide update left all code and model files used for the 60-frame checks unchanged.

Run [the release check](../scripts/check_release_backends.py) against the same trusted ZIP on each system. The M2 selected `coreml`, the RTX 3060 selected `cuda` and Linux with CUDA hidden selected `cpu`. Both Foureyes and yolovfast must pass these checks before publication.
