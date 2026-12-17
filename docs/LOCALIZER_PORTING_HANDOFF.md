# PatchGuard v3 — Localizer Node Porting Handoff (Apple Silicon M5 Pro)

This document is a **complete, step-by-step porting manual** for moving our adversarial patch segmentation detector (**PatchGuard v3**) out of `yolo-patch-forge` and into an external **node-based flow platform** as a **Localizer** node (input: video/camera frame → output: patch detection boxes + heatmap + optional mitigated frame), running on an **Apple Silicon M5 Pro (`mps`)**.

It is written so a coding agent or developer can port the detector **without reading the rest of `yolo-patch-forge`**. Follow the steps in order. Do not improvise preprocessing, thresholds, or imports.

---

## 1. What the Localizer Node Does (Contract)

A **Localizer** node wraps `V3DetectorEngine` and runs this exact 6-step pipeline on every frame:

1. **Input**: RGB `uint8` image of any size `(H, W, 3)` (if your platform uses OpenCV BGR frames, convert `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` first!).
2. **Letterbox to `640×640`** with aspect-ratio-preserving resize and constant gray padding `114`. **NEVER skip this.** Passing raw `1920×1080` breaks receptive field, forensics stride, and RoI crop geometry by 3×.
3. **Run `V3DetectorEngine`** on float32 tensor `(1, 3, 640, 640)` scaled to `[0.0, 1.0]`:
   - Backbone + FPN (`SwinV2-T` primary + `ConvNeXt-Small` secondary in `cascade` mode, or `ConvNeXt-Small` alone in `fast` mode).
   - Built-in 7-channel `ForensicDiscrepancyBranch` (runs in FP32 automatically).
   - Built-in frozen `YoloAnomalyExtractor` (shared across both models, uses `weights/yolo11n.pt`).
   - Built-in adaptive 2× RoI zoom refinement (`refine_logits_roi`, `crop_size=160 → 320`, flat-top cosine window, `skip_yolo_on_roi=True`).
   - Fusion: probability-space averaging (`fusion_mode="prob"`), gated by cascade gray zone `[-6.0, 4.0]`.
   - Image score: `pool12` — max of a `12×12` average-pooled sliding window over the pixel **logit** map. **This score is a logit (roughly `-10` to `+12`), NOT a `0..1` probability.**
4. **Flag & Threshold**:
   - **High Recall gate (recommended default)**: `flagged = (score >= -2.462718)` (`thr_at_5`). Prefers false positives over missed patches.
   - **Strict gate**: `flagged = (score >= 0.441235)` (`thr_at_1`). Lower false positives.
   - **Conditional pixel mask**:
     - If `flagged`: `mask_640 = (prob_640 >= 0.15)`, then dilate by `12 px` (`cv2.MORPH_ELLIPSE`) so detections are slightly larger rather than too tight.
     - If not `flagged`: `mask_640 = all False` (empty detections).
5. **Unpad & Rescale Back to Original `(H, W)`**:
   - Crop out the `(left, top, new_w, new_h)` valid content region from `prob_640` and `mask_640`, then resize back to original `(H, W)`.
6. **Outputs**:
   - `detections`: connected components of `mask` → list of `{x1, y1, x2, y2, confidence, mean_prob, area_px, label: "adversarial_patch"}` in original `(H, W)` pixel coordinates.
   - `heatmap_rgb`: `(H, W, 3)` uint8 Inferno heatmap blended 55% over the original frame (45%).
   - `prob_map`: `(H, W)` float32 per-pixel patch probability in `[0, 1]`.
   - `mask`: `(H, W)` bool dilated patch mask.
   - `score` (`float`), `threshold` (`float`), `flagged` (`bool`).
   - `mitigated_rgb` (optional): `(H, W, 3)` uint8 image with masked patch pixels neutralized via `"gray"` (`114` fill) or `"svd80"` (0.8 singular-value rank reduction, keeping top 20% rank).

---

## 2. Exact Repo Filetree — What to COPY vs IGNORE

```text
yolo-patch-forge/
├── docs/
│   ├── LOCALIZER_PORTING_HANDOFF.md         <-- THIS FILE
│   └── DEFENSE_V3_OPERATING_POINTS.json     <-- [COPY] Frozen config + thresholds + SHA-256s (13 KB, in git)
│
├── src/yolo_patch_forge/
│   ├── defense/
│   │   ├── detectors/                       <-- [COPY ALL 5 RUNTIME FILES BELOW — 1,159 lines total]
│   │   │   ├── segnet_v3.py                 <-- [COPY] (496 lines) PatchSegNetV3, V3DetectorEngine, V3InferenceConfig, ScoreRule
│   │   │   ├── segnet.py                    <-- [COPY] (112 lines) _MEAN, _STD, PatchSegNet, load_segnet, topk_score
│   │   │   ├── v3_signals.py                <-- [COPY] (282 lines) ForensicDiscrepancyBranch, YoloAnomalyExtractor, pool_peaks
│   │   │   ├── v3_roi_refine.py             <-- [COPY] (128 lines) RoiRefineConfig, refine_logits_roi (flat-top 2x zoom)
│   │   │   ├── v3_recon_ae.py               <-- [COPY] (141 lines) ReconAEExtractor (imported by segnet_v3.py; unused at runtime)
│   │   │   └── baselines.py                 <-- [IGNORE] Legacy v1 heuristic baselines
│   │   │
│   │   ├── mitigate.py                      <-- [REFERENCE ONLY] (224 lines) Copy ONLY dilate(), fill(), _svd_reduce_region()
│   │   │                                        (DO NOT copy full file as-is; it imports training/metrics modules)
│   │   └── *.py (v3_train, v3_data, ...)    <-- [IGNORE] 40+ training, compositing, eval, and report scripts
│   │
│   ├── web/
│   │   ├── defense_live.py                  <-- [REFERENCE] (237 lines) LiveDefenseEngine (shows exact config load + gating)
│   │   ├── defense_live_render.py           <-- [REFERENCE] (220 lines) letterbox(), segment(), heatmap_overlay(), mitigate()
│   │   └── *.py (app.py, photoreal_*, ...)  <-- [IGNORE] FastAPI server & Forge UI routes
│   │
│   └── models/, photoreal/, patches/, ...   <-- [IGNORE] Patch training, Mitsuba 3D, YOLO training adapters
│
├── scripts/                                 <-- [IGNORE] CLI training/eval scripts
├── web/                                     <-- [IGNORE] React/Vite frontend
├── tests/                                   <-- [IGNORE] (Optional reference: tests/test_web_defense_live.py)
│
├── weights/                                 <-- [NOT IN GIT — COPY FROM SERVER]
│   └── yolo11n.pt                           <-- [COPY WEIGHT] 5.4 MB  (required by YoloAnomalyExtractor)
│
└── runs/defense_v3/                         <-- [NOT IN GIT — COPY FROM SERVER]
    ├── frozen_operating_points.json         <-- Same file as docs/DEFENSE_V3_OPERATING_POINTS.json
    └── train_runs/
        ├── r7a_swinv2_t_recall/
        │   └── last_ema.pt                  <-- [COPY WEIGHT] 108 MB  (Primary model in cascade mode)
        └── r7b_convnext_small_recall/
            └── last_ema.pt                  <-- [COPY WEIGHT] 192 MB  (Secondary in cascade; SOLE model in fast mode)
```

---

## 3. Weight Files (Not in Git — Must Be Copied Separately)

Because `.pt` files and `runs/` are gitignored, copy these **3 checkpoint files** (305.4 MB total for full cascade, or 197.4 MB total if you only run Fast Single mode) from the training server to your M5 Pro machine:

| File on Training Server (`/home/aneel/yolo-patch-forge/...`) | Size | Role | SHA-256 |
|---|---:|---|---|
| `runs/defense_v3/train_runs/r7a_swinv2_t_recall/last_ema.pt` | 108 MB | Model 0 (`swinv2_t_fpn`, cascade primary) | `9204fc07a236ff551414a265648710636a928bef9e56f1b3e5e9cbe37436a838` |
| `runs/defense_v3/train_runs/r7b_convnext_small_recall/last_ema.pt` | 192 MB | Model 1 (`convnext_small_fpn`, cascade secondary / fast single) | `303de6b65b18908618218d8520b1b509abef156df1c7528f7a2bb6ebcdc8839b` |
| `weights/yolo11n.pt` | 5.4 MB | Frozen YOLO11n feature extractor (`YoloAnomalyExtractor`) | `0ebbc80d4a7680d414987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |

Verify checksums on macOS after copying:
```bash
shasum -a 256 r7a_swinv2_t_recall.pt r7b_convnext_small_recall.pt yolo11n.pt
```

> **Offline safety**: `load_v3_checkpoint()` instantiates backbones with `pretrained_backbone=False` (`segnet_v3.py:247`). It will **NOT** try to download ImageNet weights from the internet. As long as the 3 `.pt` files above exist locally, inference works 100% offline.

---

## 4. Minimal Python Dependencies (Target Platform)

Do **NOT** install `mitsuba`, `drjit`, `trimesh`, `fastapi`, `uvicorn`, or `matplotlib` from `pyproject.toml` — those are only for 3D patch training and the web UI.

Your Localizer node only requires:
```text
python >= 3.11 (tested on 3.12)
torch >= 2.6
torchvision >= 0.21
ultralytics >= 8.3, < 9.0
opencv-python-headless >= 4.10   # (or opencv-python if your platform already has it)
numpy >= 2.0
pydantic >= 2.10
```

---

## 5. Exact Step-by-Step Porting Instructions

### Step 1: Copy the 5 Runtime Files and Fix Imports

Create a clean folder inside your target repo (example: `localizers/patchguard_v3/` with an empty `__init__.py`) and copy these 5 files verbatim:

1. `src/yolo_patch_forge/defense/detectors/segnet_v3.py` → `localizers/patchguard_v3/segnet_v3.py`
2. `src/yolo_patch_forge/defense/detectors/segnet.py` → `localizers/patchguard_v3/segnet.py`
3. `src/yolo_patch_forge/defense/detectors/v3_signals.py` → `localizers/patchguard_v3/v3_signals.py`
4. `src/yolo_patch_forge/defense/detectors/v3_roi_refine.py` → `localizers/patchguard_v3/v3_roi_refine.py`
5. `src/yolo_patch_forge/defense/detectors/v3_recon_ae.py` → `localizers/patchguard_v3/v3_recon_ae.py`

Then change **only** the package-relative imports in **2 files**:

**In `localizers/patchguard_v3/segnet_v3.py` (lines 19–35)**, replace:
```python
from yolo_patch_forge.defense.detectors.segnet import (
    _MEAN,
    _STD,
    PatchSegNet,
    load_segnet,
    topk_score,
)
from yolo_patch_forge.defense.detectors.v3_recon_ae import ReconAEExtractor
from yolo_patch_forge.defense.detectors.v3_roi_refine import RoiRefineConfig, refine_logits_roi
from yolo_patch_forge.defense.detectors.v3_signals import (
    ForensicDiscrepancyBranch,
    GatedProjection,
    YoloAnomalyExtractor,
    differentiable_image_logit,  # noqa: F401
    pool_peaks,
    share_yolo_extractors,
)
```
with relative imports:
```python
from .segnet import (
    _MEAN,
    _STD,
    PatchSegNet,
    load_segnet,
    topk_score,
)
from .v3_recon_ae import ReconAEExtractor
from .v3_roi_refine import RoiRefineConfig, refine_logits_roi
from .v3_signals import (
    ForensicDiscrepancyBranch,
    GatedProjection,
    YoloAnomalyExtractor,
    differentiable_image_logit,  # noqa: F401
    pool_peaks,
    share_yolo_extractors,
)
```

**In `localizers/patchguard_v3/v3_roi_refine.py` (lines 15–16)**, replace:
```python
if TYPE_CHECKING:
    from yolo_patch_forge.defense.detectors.segnet_v3 import V3DetectorEngine
```
with:
```python
if TYPE_CHECKING:
    from .segnet_v3 import V3DetectorEngine
```

Verify zero `yolo_patch_forge` imports remain:
```bash
grep -rn "yolo_patch_forge" localizers/patchguard_v3/
# Expected: no output
```

---

### Step 2: Fix the Hardcoded `weights/yolo11n.pt` Path (CRITICAL)

Look at **`v3_signals.py:13`**:
```python
YOLO_WEIGHTS = Path("weights/yolo11n.pt")
```
And **`segnet_v3.py:208`**:
```python
extractor = self.yolo_extractor or YoloAnomalyExtractor()
```
If your flow platform starts from a different working directory, `YoloAnomalyExtractor()` will crash with `FileNotFoundError: place local YOLO11n weights at weights/yolo11n.pt`.

**Fix (do BOTH):**
1. Add a helper or pass `yolo_weights_path` explicitly when initializing models (shown in the `PatchLocalizerNode` adapter in Step 4 below — it sets `model.yolo_extractor = shared_yolo` BEFORE `V3DetectorEngine(...)` runs!).
2. Optionally update `v3_signals.py:13` to point to a default relative to `__file__` or an env var if your platform uses a fixed weights folder.

---

### Step 3: Apply the Apple Silicon M5 Pro (`mps`) Patch

The detector code was originally tuned for NVIDIA CUDA (`torch.channels_last` + `bfloat16` CUDA autocast + CUDA graphs). Here is the exact line-by-line status for `mps` on Apple Silicon M5 Pro:

| File & Lines | Current Code | What Happens on M5 Pro (`mps`) | Required Action |
|---|---|---|---|
| `v3_signals.py:189-196` | `replay = images.is_cuda and ...` | Already skips CUDA Graph capture on `mps` and `cpu`. | **None needed.** |
| `v3_signals.py:72` | `torch.autocast(images.device.type, enabled=False)` | Runs forensic statistics in FP32 on `mps` safely. | **None needed.** |
| `segnet_v3.py:403, 409, 439` | `torch.channels_last` | Some PyTorch versions on `mps` have slower or buggy `channels_last` ops on ConvNeXt/SwinV2. | **Use `torch.contiguous_format` when `self.device.type != "cuda"`** (patch below). |
| `v3_signals.py:183-185` | `convert_conv2d_weight_memory_format(..., torch.channels_last)` | Same as above for frozen YOLO11n on `mps`. | **Only apply `channels_last` when `images.is_cuda`.** |
| `segnet_v3.py:419-421, 440` | `torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda")` | Runs in FP32 on `mps` (safe, ~1.5–2× slower than FP16). | **Optional 2× speedup**: enable `torch.autocast("mps", dtype=torch.float16)` (patch below; toggle off if you ever see NaN). |

**Exact drop-in patch for `localizers/patchguard_v3/segnet_v3.py`**:
1. Around line 401–405 (`V3DetectorEngine.__init__`):
```python
        self._mem_fmt = torch.channels_last if self.device.type == "cuda" else torch.contiguous_format
        self.models = []
        for m in models:
            m = m.to(self.device)
            if self.device.type == "cuda":
                m = nn.utils.convert_conv2d_weight_memory_format(m, torch.channels_last)
            self.models.append(m.eval())
        share_yolo_extractors(self.models)
```
2. Add a small helper method on `V3DetectorEngine`:
```python
    def _autocast(self):
        if self.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16, enabled=True)
        if self.device.type == "mps":
            return torch.autocast("mps", dtype=torch.float16, enabled=True)
        return torch.autocast("cpu", enabled=False)
```
3. In `model_logits` (lines 409, 419–421):
   - Change `images = images.to(self.device, memory_format=torch.channels_last)` to `images = images.to(self.device, memory_format=self._mem_fmt)`
   - Change `with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):` to `with self._autocast():`
4. In `zoom_logits` (lines 439–440):
   - Change `crops = crops.contiguous(memory_format=torch.channels_last)` to `crops = crops.contiguous(memory_format=self._mem_fmt)`
   - Change `with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):` to `with self._autocast():`

**Exact drop-in patch for `localizers/patchguard_v3/v3_signals.py` (lines 182–187)**:
```python
        if self.device != images.device:
            self.detector.to(images.device)
            if images.is_cuda:
                nn.utils.convert_conv2d_weight_memory_format(self.detector, torch.channels_last)
            self.device = images.device
            self._graphs.clear()
```

---

### Step 4: Drop In the Complete `PatchLocalizerNode` Adapter

Save this as `localizers/patchguard_v3/node.py` (adapt the return dataclass to your platform's exact Localizer node output schema):

```python
"""Self-contained PatchGuard v3 Localizer node for node-based flow platforms."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch

from .segnet_v3 import ScoreRule, V3DetectorEngine, V3InferenceConfig, load_v3_checkpoint
from .v3_roi_refine import RoiRefineConfig
from .v3_signals import YoloAnomalyExtractor

MODEL_INPUT = 640
PAD_GRAY = 114
THR_AT_5_RECALL = -2.4627184867858887  # Default: High Recall (fewer missed patches)
THR_AT_1_STRICT = 0.4412352442741394   # Strict: Low False Positives
FLAGGED_PIXEL_THRESHOLD = 0.15         # Larger, safer patch masks once frame is flagged
DEFAULT_DILATION_PX = 12               # Grows mask by 12px in 640-space
SVD_KEEP_FRAC = 0.20                   # 0.8 SVD rank reduction (keeps top 20% rank)

Mode = Literal["cascade", "fast"]
Gate = Literal["recall", "strict"]
FillMethod = Literal["none", "gray", "svd80"]


@dataclass(frozen=True)
class PatchDetection:
    """Single localized adversarial patch bounding box in original image coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float   # Peak patch probability inside this component (0..1)
    mean_prob: float    # Mean patch probability inside this component (0..1)
    area_px: int        # Pixel area of the dilated component in original image space
    label: str = "adversarial_patch"


@dataclass
class LocalizerOutput:
    """Standard Localizer node outputs: detections + heatmap + optional mitigation."""

    flagged: bool
    score: float                         # Raw pool12 logit (NOT 0..1 probability)
    threshold: float                     # Active logit gate threshold
    detections: list[PatchDetection]     # Patch bounding boxes in original (H, W) coords
    prob_map: np.ndarray                 # (H, W) float32 in [0, 1]
    mask: np.ndarray                     # (H, W) bool dilated binary mask
    heatmap_rgb: np.ndarray              # (H, W, 3) uint8 Inferno overlay on input RGB
    mitigated_rgb: np.ndarray | None     # (H, W, 3) uint8 if fill != "none"


def select_device(preferred: str = "auto") -> str:
    if preferred != "auto":
        return preferred
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _letterbox(rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    h, w = rgb.shape[:2]
    scale = min(MODEL_INPUT / w, MODEL_INPUT / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    canvas = np.full((MODEL_INPUT, MODEL_INPUT, 3), PAD_GRAY, dtype=np.uint8)
    left, top = (MODEL_INPUT - new_w) // 2, (MODEL_INPUT - new_h) // 2
    canvas[top : top + new_h, left : left + new_w] = cv2.resize(
        rgb, (new_w, new_h), interpolation=interp
    )
    return canvas, (left, top, new_w, new_h)


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or not mask.any():
        return mask.copy()
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def _svd80_fill(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    rows, cols = np.nonzero(mask)
    y1, y2 = int(rows.min()), int(rows.max()) + 1
    x1, x2 = int(cols.min()), int(cols.max()) + 1
    crop = rgb[y1:y2, x1:x2].astype(np.float32)
    rank = max(1, int(round(min(crop.shape[0], crop.shape[1]) * SVD_KEEP_FRAC)))
    recon = np.empty_like(crop)
    for ch in range(3):
        u, s, vt = np.linalg.svd(crop[:, :, ch], full_matrices=False)
        recon[:, :, ch] = (u[:, :rank] * s[:rank]) @ vt[:rank, :]
    out = rgb.copy()
    sub = mask[y1:y2, x1:x2]
    out[y1:y2, x1:x2][sub] = np.clip(np.rint(recon), 0, 255).astype(np.uint8)[sub]
    return out


def _apply_fill(rgb: np.ndarray, mask: np.ndarray, method: FillMethod) -> np.ndarray | None:
    if method == "none":
        return None
    if not mask.any():
        return rgb.copy()
    if method == "gray":
        out = rgb.copy()
        out[mask] = PAD_GRAY
        return out
    return _svd80_fill(rgb, mask)


def _extract_detections(
    mask: np.ndarray, prob_map: np.ndarray, min_area_px: int = 16
) -> list[PatchDetection]:
    if not mask.any():
        return []
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    dets: list[PatchDetection] = []
    for idx in range(1, count):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue
        x = int(stats[idx, cv2.CC_STAT_LEFT])
        y = int(stats[idx, cv2.CC_STAT_TOP])
        w = int(stats[idx, cv2.CC_STAT_WIDTH])
        h = int(stats[idx, cv2.CC_STAT_HEIGHT])
        region_probs = prob_map[labels == idx]
        dets.append(
            PatchDetection(
                x1=float(x),
                y1=float(y),
                x2=float(x + w),
                y2=float(y + h),
                confidence=round(float(region_probs.max()), 4),
                mean_prob=round(float(region_probs.mean()), 4),
                area_px=area,
            )
        )
    return sorted(dets, key=lambda d: -d.confidence)


def _heatmap_overlay(rgb: np.ndarray, prob_map: np.ndarray) -> np.ndarray:
    heat_u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(rgb, 0.45, heat_rgb, 0.55, 0)


class PatchLocalizerNode:
    """Drop-in PatchGuard v3 Localizer for Apple Silicon M5 Pro (mps), CUDA, or CPU."""

    def __init__(
        self,
        swinv2_ckpt: str | Path | None,
        convnext_ckpt: str | Path,
        yolo_weights: str | Path,
        *,
        mode: Mode = "fast",
        gate: Gate = "recall",
        dilation_px: int = DEFAULT_DILATION_PX,
        pixel_threshold: float = FLAGGED_PIXEL_THRESHOLD,
        fill: FillMethod = "none",
        device: str = "auto",
    ) -> None:
        self.device = select_device(device)
        self.mode = mode
        self.gate = gate
        self.dilation_px = dilation_px
        self.pixel_threshold = pixel_threshold
        self.fill = fill

        yolo_path = Path(yolo_weights)
        if not yolo_path.is_file():
            raise FileNotFoundError(f"Missing YOLO11n weights at {yolo_path}")
        shared_yolo = YoloAnomalyExtractor(yolo_path)

        roi = RoiRefineConfig(
            trigger_prob=0.06,
            max_rois=2,
            crop_size=160,
            roi_input_size=320,
            blend_alpha=0.65,
            window_kind="flat_top",
            skip_yolo_on_roi=True,
        )
        rule = ScoreRule(kind="pool12")

        if mode == "fast":
            ckpts = (Path(convnext_ckpt),)
            weights = (1.0,)
            gray_zone = None
        else:
            if swinv2_ckpt is None:
                raise ValueError("cascade mode requires both swinv2_ckpt and convnext_ckpt")
            ckpts = (Path(swinv2_ckpt), Path(convnext_ckpt))
            weights = (0.5, 0.5)
            gray_zone = (-6.0, 4.0)

        loaded = []
        for path in ckpts:
            model = load_v3_checkpoint(path, self.device)
            if getattr(model, "use_yolo_anomaly", False):
                model.yolo_extractor = shared_yolo
            loaded.append(model)

        cfg = V3InferenceConfig(
            checkpoints=ckpts,
            weights=weights,
            scales=(1.0,),
            hflip=False,
            roi_refine=roi,
            score_rule=rule,
            fusion_mode="prob",
            cascade_gray_zone=gray_zone,
        )
        self.engine = V3DetectorEngine(cfg, self.device, models=loaded)

    def run(self, frame: np.ndarray, *, input_is_bgr: bool = False) -> LocalizerOutput:
        """Run patch localization on one uint8 `(H, W, 3)` image."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if input_is_bgr else frame
        orig_h, orig_w = rgb.shape[:2]

        canvas, (left, top, new_w, new_h) = _letterbox(rgb)
        tensor = torch.from_numpy(canvas).permute(2, 0, 1).float().div(255.0).unsqueeze(0)

        with torch.inference_mode():
            probs_t, _, scores_t = self.engine(tensor)

        prob_640 = probs_t[0, 0].detach().to("cpu", torch.float32).numpy()
        score = float(scores_t.reshape(-1)[0].item())
        threshold = THR_AT_5_RECALL if self.gate == "recall" else THR_AT_1_STRICT
        flagged = score >= threshold

        # Compute & dilate mask in 640-space so dilation_px=12 is resolution-consistent
        mask_640 = (
            _dilate(prob_640 >= self.pixel_threshold, self.dilation_px)
            if flagged
            else np.zeros((MODEL_INPUT, MODEL_INPUT), dtype=bool)
        )

        # Unpad valid area and resize back to original (orig_h, orig_w)
        prob_crop = prob_640[top : top + new_h, left : left + new_w]
        mask_crop = mask_640[top : top + new_h, left : left + new_w]
        prob_map = cv2.resize(prob_crop, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        mask = (
            cv2.resize(
                mask_crop.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST
            ).astype(bool)
            if flagged
            else np.zeros((orig_h, orig_w), dtype=bool)
        )

        detections = _extract_detections(mask, prob_map) if flagged else []
        heatmap_rgb = _heatmap_overlay(rgb, prob_map)
        mitigated_rgb = _apply_fill(rgb, mask, self.fill)

        return LocalizerOutput(
            flagged=flagged,
            score=round(score, 4),
            threshold=round(threshold, 4),
            detections=detections,
            prob_map=prob_map,
            mask=mask,
            heatmap_rgb=heatmap_rgb,
            mitigated_rgb=mitigated_rgb,
        )
```

---

## 6. Choosing Fast Single vs Cascade Mode on Apple Silicon M5 Pro

| Mode | Models Loaded | RAM / Unified Memory | Typical M5 Pro (`mps`) Speed | Best For |
|---|---|---:|---:|---|
| **`fast`** (recommended for live webcam) | `r7b_convnext_small_recall` + shared `yolo11n.pt` | ~197 MB weights (~600 MB runtime) | ~18–28 ms / frame (~35–55 FPS) | Smooth real-time webcam Localizer node |
| **`cascade`** (full frozen v3) | `r7a_swinv2_t_recall` + `r7b_convnext_small_recall` + shared `yolo11n.pt` | ~305 MB weights (~900 MB runtime) | ~25–55 ms / frame (~18–40 FPS) | Highest accuracy (runs secondary model when score ∈ `[-6, +4]`) |

> **Tip**: Start with `mode="fast"` (`convnext_small_fpn`) when wiring up the Localizer node. Once verified, you can expose `mode: "fast" | "cascade"` and `gate: "recall" | "strict"` as node parameters in your flow platform UI.

---

## 7. Verification Smoke Test (Run Right After Porting)

Run this script on the M5 Pro to confirm everything loads on `mps`, produces valid shapes/dtypes, and passes a clean image without false alarms:

```python
import time
import numpy as np
from localizers.patchguard_v3.node import PatchLocalizerNode

node = PatchLocalizerNode(
    swinv2_ckpt="/path/to/r7a_swinv2_t_recall/last_ema.pt",
    convnext_ckpt="/path/to/r7b_convnext_small_recall/last_ema.pt",
    yolo_weights="/path/to/yolo11n.pt",
    mode="fast",       # test "cascade" too once "fast" passes
    gate="recall",
    fill="gray",
    device="auto",     # selects "mps" on M5 Pro
)
print("Active device:", node.device)

# 1. Warmup + verify blank frame is NOT flagged
blank = np.full((720, 1280, 3), 120, dtype=np.uint8)
out0 = node.run(blank)
assert out0.prob_map.shape == (720, 1280) and out0.prob_map.dtype == np.float32
assert out0.heatmap_rgb.shape == (720, 1280, 3) and out0.heatmap_rgb.dtype == np.uint8
assert out0.mask.shape == (720, 1280) and out0.mask.dtype == bool
assert not out0.flagged, f"Blank frame should not flag (score={out0.score})"

# 2. Measure steady-state FPS
t0 = time.perf_counter()
for _ in range(10):
    out = node.run(blank)
ms = (time.perf_counter() - t0) * 100.0
print(f"OK! score={out.score:.3f} (thr={out.threshold:.3f}), {ms:.1f} ms/frame ({1000/ms:.1f} FPS)")
```

---

## 8. Top 10 Footguns (Read Before Debugging!)

1. **OpenCV BGR vs RGB**: `cv2.imread()` and `cv2.VideoCapture.read()` return **BGR**. PatchGuard v3 expects **RGB**. Pass `input_is_bgr=True` to `node.run()` or convert first; otherwise red/blue channels flip and accuracy drops.
2. **Skipping `640×640` letterboxing**: NEVER feed raw `1920×1080` or `1280×720` directly into `V3DetectorEngine`. Always letterbox with pad `114` first, then unpad & resize the output mask/prob map back to `(H, W)`.
3. **Passing `[0..255]` instead of `[0.0..1.0]`**: The tensor passed to `V3DetectorEngine` MUST be `float32` in `[0.0, 1.0]`, shape `(1, 3, 640, 640)`. `PatchSegNetV3` applies ImageNet mean/std normalization internally (`segnet_v3.py:173`) — do NOT normalize twice!
4. **Treating `score` as a `0..1` probability**: `score` is a **logit** (`pool12`). A score of `-1.5` is **POSITIVE** under High Recall (`>= -2.4627`), and `-7.0` is clean. If your flow platform UI wants a `0..1` bar for display, show `1 / (1 + math.exp(-(score - threshold)))` (so `0.50` = right at threshold), NOT raw `sigmoid(score)`.
5. **Relative `weights/yolo11n.pt` crash**: Always inject `model.yolo_extractor = YoloAnomalyExtractor(Path(yolo_weights))` before constructing `V3DetectorEngine`, as done in `PatchLocalizerNode.__init__`.
6. **Forgetting to dilate in 640-space**: `dilation_px = 12` was tuned at `640×640`. Dilating at `4K` or `1080p` gives a tiny 4px border instead of 12px. Dilate `mask_640` BEFORE resizing back to `(orig_h, orig_w)`.
7. **M5 Pro `mps` float16 edge case**: If `mps` float16 autocast ever produces `NaN` on a specific PyTorch build, change `enabled=True` → `enabled=False` in `_autocast()` for `"mps"` (FP32 fallback still runs cleanly at ~20–30 FPS on M5 Pro).
8. **Thread safety**: Share one `PatchLocalizerNode` instance across frames, protected by a `threading.Lock()` if your flow platform executes nodes from multiple worker threads.
9. **Memory cleanup**: If your platform unloads nodes dynamically, delete the node and call `gc.collect()` + `torch.mps.empty_cache()` (on macOS) or `torch.cuda.empty_cache()` (on CUDA).
10. **Drop-in Defense v4 Upgrade Path**: We are currently training **Defense v4** (`runs/defense_v4/`) to dramatically improve physical RetinaNet patches (`apricot`) and backlit/dark webcam prints (`recorded`). When v4 freezes, you will **NOT** need to rewrite your Localizer node — just swap the `.pt` checkpoint paths and the two threshold floats (`THR_AT_5_RECALL`, `THR_AT_1_STRICT`) from the v4 operating-points JSON.

---

## 9. Frozen v3 Held-Out Performance Reference (Zero Leakage)

For context when demoing the Localizer node:
- **Clean COCO (`500` images)**: `0.2%` FPR@1% / `1.2%` FPR@5%, **0.000 YOLO mAP50 drop**.
- **Real Photoreal Compositor (`300` unseen prints — handheld, wall, cloth, subtle `v5` shirt)**: `98.2%` AUROC, **`98.3%` Recall@5%**, **`94.7%` F1**, **`88.6%` mIoU**.
- **3D Dust II (FNI / FPI / Fresh, `3,807` frames)**: `99.5%–99.9%` AUROC, **`95.8%–99.7%` Recall@5%**, **`89.0%–94.8%` Flagged IoU**.
- **Known v3 weak spots (solved in Defense v4 below)**: zero-shot physical RetinaNet collage prints (`apricot` `87.1%` Recall@5%) and backlit/smooth webcam prints.

---

## 10. Defense v4 Upgrade (4×–6× Faster, Zero YOLO Dependency, +6.1 pts on Physical APRICOT)

Defense v4 (`docs/DEFENSE_V4_OPERATING_POINTS.json`) drops the unused frozen YOLO11n branch completely (`use_yolo_anomaly=False`), adds native Apple Silicon `mps` FP16 + zero-sync RoI fast paths straight into `segnet_v3.py` / `v3_roi_refine.py`, and ships TWO pure-PyTorch tiers:

| Tier | Checkpoint(s) | Size | RTX 3060 Speed | M5 Pro Target | `val` Thresholds (`@5%` Recall / `@1%` Strict) | Held-Out Highlights |
|---|---|---:|---:|---:|---|---|
| **v4 Ultra-Fast Single (Recommended for Live M5 Pro)** | `r8d_convnext_t_v4_distilled/last_ema.pt` (`input_size=512`, pure PyTorch) | **108 MB** | **`8.8 ms` (`113.5 FPS`) compiled / `11.1 ms` (`89.7 FPS`) eager** | **65–110+ FPS (`mps` / CoreML ANE)** | `-0.1961` / `+3.9017` | `0.6%` Clean COCO FPR@5%, `96.1%` Photoreal-Real TPR@5%, `80.8%` APRICOT TPR@1%, `30.4%` (`0%` FPR) `recorded` |
| **v4 Max-Accuracy Cascade** | `r8a_convnext_s_v4_warm` + `r8c_swinv2_t_v4_warm` (high-only exit `(None, 4.0)`) | 300 MB | `~25–45 ms` (`22–40 FPS`) | `~25–45 FPS` | `-0.3963` / `+5.1604` | `0.0% / 1.0%` Clean COCO FPR, **`93.2%` APRICOT TPR@5%**, `96.7%` Photoreal-Real (`0.902` fIoU), `0.884` AUC (`0%` FPR) `recorded` |

### What Changed in Runtime Files for v4
- **NO `ultralytics` and NO `weights/yolo11n.pt` needed** for v4!
- Copy **`v3_scoring.py`** (91 lines) and **`v4_dinov2.py`** (220 lines) alongside the original 5 files in `src/yolo_patch_forge/defense/detectors/` (so `segnet_v3.py` imports resolve cleanly).
- Native Apple Silicon `mps` FP16 + contiguous format + clean-frame/obvious-patch RoI skip (`skip_above_logit=4.0`) + `input_size=512` are now **built directly into `segnet_v3.py` and `v3_roi_refine.py`** — no manual MPS patching required!
- **CoreML / Apple Neural Engine Export**: A fused zero-dependency TorchScript module (`runs/defense_v4/exports/last_ema_512.pt`, `max_abs_diff = 0.0`) is pre-exported. Convert to `.mlpackage` on macOS in 3 lines:
  ```python
  import torch, coremltools as ct
  traced = torch.jit.load("patchguard_v4_fast_512_torchscript.pt")
  mlmodel = ct.convert(
      traced,
      inputs=[ct.ImageType(name="images", shape=(1, 3, 512, 512), scale=1 / 255.0)],
      compute_units=ct.ComputeUnit.ALL,
  )
  mlmodel.save("patchguard_v4_fast_512.mlpackage")
  ```

---

## 11. Defense v5 (`foureyes_v5`) Upgrade — Real Handheld Webcam Breakthrough (21/22 Cascade, 20/22 Fast @ 142 FPS)

Defense v5 (`docs/DEFENSE_V5_OPERATING_POINTS.json`, Release **`foureyes-v5.0`**) solves real-world handheld backlit webcam misses (edge-cropped foamboards, ±60° steep tilt/perspective, dark low-chroma×blur close-ups) while keeping **zero YOLO dependency**, **zero regressions vs v3 & v4**, and **142 FPS compiled / 90 FPS eager** single-model speed on RTX 3060:

| Tier | Release Filename | Size | RTX 3060 Speed | `val` Thresholds (`@5%` Recall / `@1%` Strict) | Held-Out & Webcam Highlights |
|---|---|---:|---:|---|---|
| **`foureyes_v5_fast` (Recommended for M5 Pro Localizer)** | `foureyes_v5_fast.pt` (`r10d` ConvNeXt-Tiny, `input_size=512`) | **108 MB** | **`7.04 ms` (`142.0 FPS`) compiled / `11.13 ms` (`89.8 FPS`) eager** (`227–315 MB` VRAM) | `-0.4934` / `+4.8929` | **`20 / 22` (`90.9%`) genuine recorded frames** (`0/14` clean FP), `0.0% / 0.8%` Clean COCO FPR, **`90.0%` APRICOT TPR@5%**, `97.9%` `test_id` |
| **`foureyes_v5_cascade` (Max Accuracy)** | `foureyes_v5_cascade_primary.pt` (`r10b` ConvNeXt-S) + `foureyes_v5_cascade_secondary.pt` (`r10c` SwinV2-T), `fusion_mode="soft_or"`, `scales=(0.8, 1.0)`, `scale_fusion="max"`, high-only exit `(None, 4.0)` | 300 MB | `~95 ms` (`10.5 FPS` eager) | `+2.0572` / `+6.9351` | **`21 / 22` (`95.5%`) genuine recorded frames** (`0/24` blank-board FP, `0/14` clean FP, **0 regressions vs v3/v4**), `0.2% / 0.8%` Clean COCO FPR, `92.4%` APRICOT, `95.6%` Photoreal-Real (`0.905` fIoU) |

### Runtime Porting Notes for `foureyes_v5`
- **Same pure-PyTorch files as v4**: update `v3_scoring.py` (adds `fusion_mode="soft_or"`) and `segnet_v3.py` (adds `scale_fusion="max"`). Still **zero `ultralytics` / `yolo11n.pt`**!
- **CoreML ANE Export**: Download `foureyes_v5_fast_512_ts.pt` (`max_abs_diff = 0.0`) from Release `foureyes-v5.0` or Forge `/api/defense/live/downloads/foureyes_v5_fast_ts` and run the exact same 3-line `coremltools` snippet above.
- **Download via GitHub CLI**:
  ```bash
  gh release download foureyes-v5.0 --repo aidan-neel/foureyes
  ```

---

## 12. Defense v6 Upgrade — Motion Robustness, `<0.4 ms` Temporal Tracker & Simplified Claude-Tier Naming

Defense v6 (`docs/DEFENSE_V6_OPERATING_POINTS.json`, Release **`foureyes-v6.0`**) adds real-world motion blur, rotational smear, and rolling-shutter robustness (`+4 to +7 pts` worst-cell motion stress, `+16.7 pts` peak-motion localized recall on accelerating 16-frame clips with 4× fewer benign frame FPs) plus a `<0.4 ms` quarter-resolution `TemporalPatchTracker` (`src/yolo_patch_forge/defense/v6_temporal.py`) — with **zero YOLO dependency** and **zero `v5_sonnet` regressions on `recorded` (`20/22`)**.

### Simplified Naming Convention (`v<N>_<tier>_<physScore>_<fps>fps`)
`<physScore>` is the integer average of **APRICOT Recall@5%** and **Recorded 22-frame Recall** (0–99), so every version is directly comparable on the same physical ruler:

| Tier | Release Filename(s) | Size | RTX 3060 Speed | `val` Thresholds (`@5%` Recall / `@1%` Strict) | Highlights |
|---|---|---:|---:|---|---|
| **`v6_sonnet_89_142fps` (Recommended for M5 Pro Localizer)** | `v6_sonnet_89_142fps.pt` (`r11c` ConvNeXt-Tiny @ 512) + `v6_sonnet_89_142fps_ts.pt` (TorchScript `max_abs_diff=0.0`) | **108 MB** | **`7.0 ms` (`142 FPS`) compiled / `11.1 ms` (`90 FPS`) eager** | `-0.0705` / `+5.1829` | **`92.0%` worst-cell motion stress** (`+7 pts` vs v5, `rot_motion 95%`), **`88.9%` peak-motion clip recall** (`+16.7 pts`), **`20/22` recorded** (**0 regressions vs v3/v4/v5 fast**), `0.0% / 1.0%` Clean COCO FPR |
| **`v6_fable_91_30fps` (Max Robustness Cascade)** | `v6_fable_91_30fps_p1.pt` + `v6_fable_91_30fps_p2.pt` (`50/50` `r11+r10` soup, `soft_or`, `512+640` max-scale) | 300 MB | `~30 FPS` (`~25–35 FPS` cascade) | `+2.5439` / `+7.5333` | **`89.0%` worst-cell motion stress** (`+4 pts` vs v5), **`20/22` recorded** (`0/24` blank FP, `0/14` clean FP), `99.6%` `dust2_fni`, `97.5%` `dust2_fresh`, `96.1%` Photoreal-Real, `92.1%` APRICOT, `0.2% / 0.8%` Clean COCO FPR |

### Drop-In `<0.4 ms` Temporal Motion Tracker for Video Flows
Copy `src/yolo_patch_forge/defense/v6_temporal.py` (398 lines, pure NumPy + OpenCV) into your Localizer node and wrap each video frame's `(prob_map, score)` output:
```python
from yolo_patch_forge.defense.v6_temporal import TemporalPatchTracker

tracker = TemporalPatchTracker()  # one instance per camera / stream; call tracker.reset() on stream restart

# Inside your per-frame Localizer loop (after V3DetectorEngine):
upd = tracker.update(
    prob_map=prob_640,          # float32 (H, W) in [0, 1]
    score=score,                # float pool12 logit
    thr_1=5.18289,              # strict @1% threshold (v6_sonnet_89_142fps)
    thr_5=-0.070518,            # recall @5% threshold (v6_sonnet_89_142fps)
    pixel_threshold=0.15,
    context_key="cam0:v6:sonnet:recall",
)
# Use upd.flagged, upd.prob_map, upd.boxes, upd.track_state ("clean"|"tentative"|"confirmed"|"coasting"),
# and effective_dilation = 12 + upd.extra_dilation_px
```

### Important M5 Pro CoreML ANE Notes (from Astra Performance Audit)
- **FP16 Forensics `NaN` Guard**: `ForensicDiscrepancyBranch` uses `floor = 1e-4 ** 2 = 1e-8`, which underflows to `0` in pure FP16 on flat `114` gray letterbox bars (`0 * rsqrt(0) = NaN`). PyTorch `mps`/`cuda` is safe because `autocast(enabled=False)` keeps forensics in FP32, **but when converting `v6_sonnet_89_142fps_ts.pt` with `coremltools`**, pass `compute_precision=ct.precision.FLOAT32` (or keep forensic ops typed FP32) and verify zero NaNs on a letterboxed frame before deploying to ANE!
- **Export Threshold Note**: `FusedPatchGuardModule` computes `pool12` at native `512×512` without RoI zoom; either resize logits to `640×640` before `pool12` or recalibrate a native-512 threshold on your Localizer stream.
- **Download via GitHub CLI**:
  ```bash
  gh release download foureyes-v6.0 --repo aidan-neel/foureyes
  ```

---

## 13. Defense Haiku Tier (`v5_haiku_66_574fps` & `v6_haiku_64_571fps` — 570+ FPS, ANE-Native FP16-Safe)

For ultra-high-FPS or low-power Apple Silicon M5 Pro flows (Release **`foureyes-haiku-v1.0`**), the **Haiku** tier distills frozen v5 and v6 teachers into a BN-folded 4-stage `ResNet18-TinyFPN @ 512` (`44 MB`, `45–80 MB` VRAM, **zero YOLO, zero `ForensicDiscrepancyBranch`, zero RoI zoom, zero FP16 `NaN` hazard**):

| Model | RTX 3060 Speed (BN-Folded FP16) | `val` Thresholds (`@5%` / `@1%`) | Highlights |
|---|---:|---|---|
| **`v5_haiku_66_574fps`** (`docs/DEFENSE_V5_HAIKU_OPERATING_POINTS.json`) | **`1.74 ms` (`574 FPS`) graph / `1.89 ms` (`530 FPS`) eager** | `+1.1782` / `+4.8566` | **`14/22` recorded** (`0/24` blank, `0/14` clean — beats v3 Fable at 23× speed), `68.9%` APRICOT, `91.7%` `dust2_fni`, `0.2% / 1.4%` Clean COCO FPR |
| **`v6_haiku_64_571fps`** (`docs/DEFENSE_V6_HAIKU_OPERATING_POINTS.json`) | **`1.75 ms` (`571 FPS`) graph / `1.85 ms` (`542 FPS`) eager** | `+1.3073` / `+5.0151` | **`83.0%` worst-cell motion stress** (`+11 pts` vs `v5_haiku`), **`92.0%` `webcam_motion_combo`** (`+20 pts`), `72.9%` APRICOT (`+4 pts`), `0.2% / 1.0%` Clean COCO FPR, `12/22` recorded (`0/24` blank, `0/14` clean) |

- **Direct CoreML ANE Conversion (Safe in FP16!)**: Because Haiku drops `ForensicDiscrepancyBranch` and folds every `Conv2d+BatchNorm2d` pair algebraically, `v5_haiku_66_574fps_ts.pt` and `v6_haiku_64_571fps_ts.pt` convert cleanly to FP16 CoreML `.mlpackage` with verified finite outputs on black, white, and constant-114 gray letterbox inputs.
- **Download via GitHub CLI**:
  ```bash
  gh release download foureyes-haiku-v1.0 --repo aidan-neel/foureyes
  ```
