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
13. **SwinV2 FP16 padded-window `0/0 = NaN`** *(caught in v8)*: At `576`/`640`, SwinV2-T pads the last stage's feature map and runs `F.normalize(eps=1e-12)`, which underflows to `0` in FP16. Patching `eps=1e-4` (above FP16 normal floor `6.1e-5`) in `v7_fpn_collapse.py` makes `512`/`576`/`640` 100% CoreML ANE FP16-safe with `0.00e+00` TorchScript parity.
14. **Live video anti-flicker invariants (`V10Stabilizer`)** *(caught by Astra & Fable 5.2 in v10)*: Never update a track as a "hit" before checking the active gate (which made `v6_temporal` drop `0%` of flicker); always pass both `thr_5` & `thr_1` plus explicit `gate` so `strict` mode never bypasses or collapses `thr_1 - thr_5`; keep fixed `pixel_threshold=0.15` before stabilization (no `0.15↔0.50` cliff); require genuine hits (`raw_flagged` + local `pool12 >= gate`) for confirmation/credit so sub-threshold evidence can hold (`<= 3` frames / `150 ms`) without ever latching on; warp crops bilinearly without unioning old+new masks; and carry monotonic `source_seq`/`capture_ms` so duplicate RTSP or `--uncapped` frames never confirm 1-frame blips.
15. **Compare candidates at the same `cascade_gray_zone`** *(caught in v14)*: v14 at `cgz=8.5` looked `+6.5 pp` better than frozen v13 at `cgz=4.0`; `4.4 pp` of that was the cascade setting. Run `defense_v14_select.py --pairs 0:0` as a control, then `defense_v14_compare.py` for a lineage-resampled interval. `val` has only 25 positive lineages, so gains under about 4 pp at the 1% gate are within noise.
16. **`val` cannot measure hidden-person recovery** *(caught in v14)*: half of its `dust2_shirt` patches are FPI (nobody is hidden), and YOLO11n still finds the person on all 256 person-targeting shirts with no fill. Score fills on fake objects removed (`154 → 10` gray, `→ 0` bleed, of 472) and visible people kept (`255/256` for both).

## Abandoned Dead Ends (Do Not Retry Unprompted)
- **`DINOv2-S/14` (`r8b_dinov2_s_v4`)**: Stride-14 crushed small-patch localization (`preP = 0.521`, `13.1%` worst-cell TPR@5%).
- **`CleanReconAE` branch**: Added overhead without beating pure ConvNeXt/SwinV2.
- **BatchNorm backbones**: Poor cross-domain calibration vs LayerNorm (`ConvNeXt` / `SwinV2`).
- **Low-side cascade early exit**: Dropped recoverable frames that the second model detected.
- **Chasing `P < 0.03`**: Fable 5.2 proved `P` sits near its statistical noise floor (`~0.09`, `SE=0.029`); rank models by `pre-P J` (`SE=0.007`) and fixed-threshold stress TPR/FPR.
