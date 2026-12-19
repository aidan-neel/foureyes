# Defense Roadmap & Current Status

## Version Timeline
- **Defense v3** — **MERGED** (PR #1 `https://github.com/aidan-neel/foureyes/pull/1`, Release `defense-v3.0`, frozen in `runs/defense_v3/`):
  - First multi-domain segmentation ensemble (`r7b` ConvNeXt-S + `r7a` SwinV2-T with YOLO anomaly branch), live Forge webcam panel, and initial M5 Pro Localizer handoff (`docs/LOCALIZER_PORTING_HANDOFF.md` + `docs/patchguard_v3_filetree.png`).
- **Defense v4** — **MERGED** (PR #2 `https://github.com/aidan-neel/foureyes/pull/2`, Release `defense-v4.0`, frozen in `runs/defense_v4/`):
  - 7-detector converged patch bank (fixed RetinaNet/APRICOT gap: `87.1% → 93.2%`, misses `93 → 49`).
  - Removed frozen YOLO dependency, added pure-PyTorch M5 Pro `mps` FP16 + fused TorchScript/CoreML export, distilled 108 MB `ConvNeXt-Tiny` `r8d` (**113.5 FPS compiled / 89.7 FPS eager @ 512px**, 4×–6× faster than v3).
  - Fixed 1080p letterbox mismatch (`recorded` jumped `7/22` v3@640 → `14/22` v4 Fast512, `0/14` clean FP).
- **Defense v5 (`v5_fable_94_30fps` / `v5_opus_90_142fps`)** — **MERGED** (PR #3 `https://github.com/aidan-neel/foureyes/pull/3`, Release `foureyes-v5.0`, frozen in `runs/defense_v5/`):
  - **Real handheld webcam breakthrough**: **`21 / 22` (`95.5%`) genuine recorded frames on Cascade (`soft_or` + `512+640` max-scale)** and **`20 / 22` (`90.9%`) on Opus (`142 FPS` compiled / `90 FPS` eager, zero YOLO)** — **0 regressions vs v3 & v4**, `0/14` clean room FP, `0.0–0.2% / 0.8%` `coco_reserved` FPR.
  - **Forge Website upgrades**: Live `v5 / v4 / v3` version switcher (VRAM-safe lazy swap) + live `rtsp://` / `rtsps://` stream input + persistent `.context/` folder.
- **Defense v6 (`v6_fable_91_30fps` / `v6_opus_89_142fps`)** — **MERGED** (PR #4, Release `foureyes-v6.0`, frozen in `runs/defense_v6/`):
  - **Motion-robust detection + `<0.4 ms` temporal tracking**: Active-viewport overscan motion physics (`v6_motion_comp.py`, `v6_data.py`), 50/50 `r11+r10` weight-soup for `v6_fable_91_30fps` (single-file cascade bundle, `89%` worst-cell motion stress, `20/22` recorded, `99.6%` `dust2_fni`, `96.1%` photoreal) and distilled `r11c` for `v6_opus_89_142fps` (`92%` worst-cell motion stress, `+16.7 pts` peak-motion localized clip recall with 4× fewer benign frame FPs, `20/22` recorded with **0 regressions vs v3/v4/v5 fast**).
  - **Forge Website upgrades**: Live `v6 / v5 / v4 / v3` switcher, session-scoped `Motion tracking (temporal)` toggle, simplified Claude-tier names (`v<N>_<tier>_<score>_<fps>fps`), and clean-frame zero-duplicate JPEG/YOLO speedup.
- **Defense Haiku (`v5_haiku_66_574fps` & `v6_haiku_64_571fps`)** — **MERGED** (PR #5, Release `foureyes-haiku-v1.0`, frozen in `runs/defense_v5_haiku/` & `runs/defense_v6_haiku/`):
  - **570+ FPS BN-Folded ResNet18-TinyFPN @ 512 (zero YOLO, zero forensics, 100% CoreML ANE-native FP16-safe, `45–80 MB` VRAM)**: `1.74 ms` graph / `1.85 ms` eager on RTX 3060 (`6.4×` over Opus eager, `4.0×` over compiled, `23×` over v3 Fable).
  - **`v5_haiku_66_574fps`**: `14/22` recorded (`0/24` blank, `0/14` clean — beats `v3_fable` and matches `v4_opus` at 5× speed), `68.9%` APRICOT, `91.7%` `dust2_fni`, `1.4%` `coco_reserved`.
  - **`v6_haiku_64_571fps`**: **`+11 pts`** `val_motion_stress` worst-cell (`72% → 83%`), **`+20 pts`** `webcam_motion_combo` (`72% → 92%`, matching `v6_opus`!), `+4 pts` APRICOT (`72.9%`), `+16.7 pts` peak-motion video recall, `1.0%` `coco_reserved`, `12/22` recorded (`0/24` blank, `0/14` clean).
  - **Forge UI**: Live 3-tier selector (`Fable` / `Opus (142 FPS)` / `Haiku (570 FPS)`), single-file Fable bundle downloads, and standalone local runner (`scripts/foureyes_local.py`).
- **Defense v7 (Experiment — Blocked, Not Shipped; Preserved under `runs/defense_v7/`)**:
  - Proved exact algebraic FPN collapse (`v7_fpn_collapse.py`, `-1.2 ms`/model, zero accuracy loss) and stripping dead `ForensicDiscrepancyBranch` (`|γ| ≤ 0.045`, CoreML FP16-safe).
  - Round 1 (`r12b+r12a @ 512 logit`, `26.7/26.8 ms`) and Round 2 (`S_r11a_rgb@576_roi030`, `20.3/30.6 ms`) both dropped `SwinV2-Tiny` and capped at Physical Score `84` / `86` (`18/22` recorded, `85.8%–89.6%` APRICOT) — confirming CNN+ViT (`ConvNeXt-S + SwinV2-T`) complementarity is mandatory for Fable.
- **Defense v8 (`v8_fable_91_25fps`) — FROZEN & SHIPPING (Release `foureyes-v8.0`, frozen in `runs/defense_v8/`)**:
  - **2.72× faster p95 Fable (`40.3 ms` p95 / `~20 ms` on hits vs `v6_fable`'s `109.8 ms`) with Physical Score `91` (ties `v6_fable`) & 100% CoreML ANE FP16-safe**: stripped pure-RGB `r11a+r11b` soups, `CollapsedFPN`, FP16/ANE-safe SwinV2 cosine-attention `eps=1e-4` (above FP16 normal floor `6.1e-5` so 512/576/640 all pass `FP16: all_finite`), single-scale `576px`, `soft_or`, lossless `(None, 4.0)` cascade (`0.00` Recall@5 delta), `20/22` recorded (`0/24` blank, `0/14` clean, regained `#16`), `90.6%` APRICOT (`71.5%` at 1%, `+3.9 pts`), `96.1%` photoreal/dust2_fresh, `99.4%` dust2_fni, single-file `.pt` bundle + `0.00e+00`-parity fused TorchScript + `./update.sh`.
- **Defense v9 (Next — Diverse `train`-Only Patch Bank + Pure-RGB `r13a`/`r13b` Adaptation)**:
  - Astra blueprint + Fable 5.2 red-team audit (`MODIFY-then-GO`): hard post-NMS QC (`≥25 pp` over step-0 control, `RMS(blur(patch-init)) ≥ 0.06`), object-grounded FNI, spatial `K=2..4` collage loss, step-0 exact matched controls, dedicated `v9_train` sampler group (`9%/9%`), `6%` `dust2_shirt` positive protection, 3-epoch `r13a` (`ConvNeXt-S`) + `r13b` (`SwinV2-T`) warm-start from stripped RGB soups, paired lineage-clustered bootstrap gates re-based on frozen v8.
- **Defense v10 (Planned — Live Video / RTSP Anti-Flicker)**:
  - User observation: **Defense v3 did not flicker at all** on live webcam/RTSP. Before slapping on a generic temporal smoother, directly benchmark frame-to-frame score jitter, clean-vs-patch margin separation, and mask IoU stability on **v3 vs v4/v5/v6/v8/v9** to diagnose *why* v3 was rock-steady and restore that stability without losing physical/webcam recall.

## Related Work
- **FPI Master Uncompressed Zip**: GitHub Release `fpi-apex-v5-master` (`fpi_apex_v5_master_uncompressed.zip`, 22.0 MB `ZIP_STORED`).
- **Sibling VLM Real-Time Thread (`homeserver`, `/home/aneel/braille`)**: `[Real-Time VLM Adversarial Detector Hill-Climb (Braille)](t3-thread://v2/33d2f56d-3fc8-4739-b27d-0341e525a9ac/mcp:launch:8d2bb0d6895a7db5ac4f132ecd78b7ebba9119c0e7e5c8ca966f74ef728aa927)`.
