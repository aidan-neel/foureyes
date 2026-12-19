# Architecture Lessons, Caught Bugs & Dead Ends

This log prevents repeating solved mistakes or wasted GPU experiments.

## Proven Winners (Keep)
- **Zero-YOLO Pure-PyTorch Segmenters**: Frozen `yolo11n` anomaly branch learned `yolo_proj.gamma = -0.015` (dead weight). Removing it (`--no-yolo-anomaly`) cut dependencies (`ultralytics`/`yolo11n.pt` gone from detector runtime), unlocked fused TorchScript → CoreML ANE export, and delivered **4×–6× speedup**.
- **Hierarchical Stride-4 Backbones (`ConvNeXt-Tiny`, `ConvNeXt-Small`, `SwinV2-Tiny`)**: Decisively beat stride-14 ViT (`DINOv2-S/14`) on small/medium patch boundaries and worst-cell recall.
- **Distilled `ConvNeXt-Tiny` (`r8d`, 108 MB @ 512px)**: Runs at **8.8 ms (113.5 FPS) compiled / 11.1 ms (89.7 FPS) eager** on RTX 3060 (`226–313 MB` VRAM), and actually beat both larger teachers on `unseen_detector`, `backlight_dark`, `webcam_combo`, and `recorded` (`14/22` vs `11/22`!).
- **One-Sided High-Only Cascade (`cascade_gray_zone=(None, 4.0)`)**: Never early-exit on low primary scores (secondary model rescues misses); only skip secondary when primary is already high-confidence (`>= +4.0`).
- **Flat-Top RoI Window + `skip_above_logit`**: Preserves border refinement without Hann tapering, skips redundant RoI crops on already-confident frames, and skips YOLO on RoI crops.
- **Scoring & Mitigation**: `pool12` beats `pool16` on tiny/pre-P J; conditional `flagged_pixel_threshold=0.15` (recall-first larger masks); `gray` and `svd80` fills work best.

## Critical Bugs Caught & Fixed (Never Reintroduce)
1. **1080p native eval mismatch** *(caught by Fable 5.2 in v4)*: `v3_eval.py` never letterboxed `recorded` (1920×1080) while live webcam letterboxed to `640×640`. Fixed via shared `v3_letterbox.py`.
2. **Letterbox active-area compositing bug** *(caught by Astra in v5)*: Never composite handheld boards onto a pre-letterboxed `640×640` canvas — 80.6% of patches spilled onto the `114` gray letterbox bars. Always render inside a true `16:9` / `4:3` / `1:1` active viewport first, apply camera optics inside it, and letterbox with `114` (and mask `0`) **last**.
3. **Stacked darkness & board shortcut** *(caught by Astra in v5)*: Don't stack `apply_v4_pre_warp` exposure AND a second `0.14×` exposure multiply; use one unified foreground exposure + shared illumination gradient across board and print, and render `blank_foamboard` as a continuous unprinted board (no inner rectangle shortcut!).
4. **`soft_or` distillation temperature bias** *(caught by Astra in v5)*: Applying noisy-OR after temperature `T=2` shifts clean background logits up by `+1.5` to `+2.2` logits everywhere. Keep `distill_fusion="mean"` for background pixels (or boost only inside positive masks).
5. **RoI zoom-in can reverse a positive smooth-patch hit** *(caught by Astra in v5)*: A `+2.0` coarse hit on a large smooth patch can be reversed to `-2.55` by a `blend_alpha=0.65` zoomed-in interior crop. Always ablate `roi_refine=None` vs light `blend_alpha=0.30` on `val`.
6. **`input_size` + `scales` interaction** *(caught by Astra in v5)*: Setting `input_size=512` with `scales=(0.75, 1.0)` runs two identical `512px` passes. For genuine multi-scale (`512 + 640`), use `input_size=None` with `scales=(0.8, 1.0)`.
7. **`max(pool8, pool16)` mathematical dominance** *(caught by Fable 5.2 & Astra)*: Any `16×16` mean is the average of four `8×8` means, so `pool8` always dominates `max(pool8, pool16)`. Align loss & hard-neg mining with `pool12`.
8. **Logit cache key omission** *(caught by Astra in v5)*: `v3_metrics.py` must include `input_size` and `scale_fusion` in cache keys so sweeps never collide.
9. **YOLO patch vanishing gradient** *(caught in v4)*: Optimize YOLO patch objectives in logit space (`torch.logit(probs.clamp(1e-6, 1-1e-6))`), not saturated sigmoid probabilities.
10. **CoreML FP16 `NaN` hazard in `ForensicDiscrepancyBranch`** *(caught by Astra in v6)*: `1e-4 ** 2 = 1e-8` underflows to `0` in FP16 (`0 * rsqrt(0) = NaN` on constant `114` gray bars). Keep forensics FP32 during CoreML conversion or distill it into RGB (`haiku` / `Turbo-512`).
11. **Exact algebraic FPN collapse** *(discovered by Astra in v6)*: No nonlinearity sits between `_FPN.project (384→32)` and `_FPN.head (48→1)`. Folding `h[:32] @ P` into 4 scalar `96→1` heads cuts projection MACs `65.2×` (`1.3e-5` max FP32 diff, `~0.9 ms` saved, zero retraining).
12. **Weight-soup safety valve for motion fine-tuning** *(recommended by Fable 5.2, proven in v6)*: Interpolating `0.50 * r11 + 0.50 * r10` recovered `val_webcam_stress` and backlit `recorded` `#15` (`19/22 → 20/22`) while keeping `+4 pts` motion stress gain and `0.24%` `clean_coco` FPR@5%.
13. **SwinV2 FP16/ANE `0/0 = NaN` at padded resolutions (`576`/`640`)** *(caught by Opus 5.5, fixed in v8)*: At `576` (`18×18`) and `640` (`20×20`), SwinV2 pads windows with zero tokens, and torchvision's `F.normalize(k, eps=1e-12)` underflows to `0` in FP16 (`0/0 = NaN`). `FP16SafeShiftedWindowAttentionV2` in `v7_fpn_collapse.py` sets `eps=1e-4` (above FP16's smallest normal `6.1e-5`, FTZ/ANE-safe), making `512`/`576`/`640` 100% FP16-finite with `0.00e+00` TorchScript parity.
14. **v4 `photo_init` & FNI label noise + `masked_lme` `-log(count)` dilution** *(caught by Fable 5.2 & verified in v9)*: 44/50 v4 train FNI patches moved `<0.5` logit and v4 `photo_init` positives were near-unmodified photos (so training against real matched `step0_control` benign photos lowers recall `-6.6 pp` on `val_confirm_physical` `photo_init`). In `v9_patch_losses.py`, replacing full-box `masked_lme` (`-log(1500) = -7.31` dilution!) with top-8 `masked_lme` + `softplus(r + 2.5)` + centered box placement (`0.32–0.46` cover) fixed `grounded_fni` convergence `5×`.
15. **CNN+ViT (`ConvNeXt-S + SwinV2-T`) complementarity is mandatory for Fable** *(proven in v7 R1/R2 & v8)*: Dropping `SwinV2-Tiny` capped held-out Physical Score at `84–86` (`18/22` recorded, `85.8–89.6%` APRICOT) even when `val` matched `v6_fable`; keeping pure-RGB collapsed single-scale `576px` `ConvNeXt-S + SwinV2-T` (`v8_fable_91_25fps`) held Physical Score `91` (`20/22` recorded) at `2.72×` faster p95 (`40.3 ms`).

## Abandoned Dead Ends (Do Not Retry Unprompted)
- **`DINOv2-S/14` (`r8b_dinov2_s_v4`)**: Stride-14 crushed small-patch localization (`preP = 0.521`, `13.1%` worst-cell TPR@5%).
- **`CleanReconAE` branch**: Added overhead without beating pure ConvNeXt/SwinV2.
- **BatchNorm backbones**: Poor cross-domain calibration vs LayerNorm (`ConvNeXt` / `SwinV2`).
- **Low-side cascade early exit**: Dropped recoverable frames that the second model detected.
- **Chasing `P < 0.03`**: Fable 5.2 proved `P` sits near its statistical noise floor (`~0.09`, `SE=0.029`); rank models by `pre-P J` (`SE=0.007`) and fixed-threshold stress TPR/FPR.
