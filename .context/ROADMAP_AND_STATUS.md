# Defense Roadmap & Current Status

## Version Timeline
- **Defense v3** — **MERGED** (PR #1 `https://github.com/aidan-neel/foureyes/pull/1`, Release `defense-v3.0`, frozen in `runs/defense_v3/`):
  - First multi-domain segmentation ensemble (`r7b` ConvNeXt-S + `r7a` SwinV2-T with YOLO anomaly branch), live Forge webcam panel, and initial M5 Pro Localizer handoff (`docs/LOCALIZER_PORTING_HANDOFF.md` + `docs/patchguard_v3_filetree.png`).
- **Defense v4** — **MERGED** (PR #2 `https://github.com/aidan-neel/foureyes/pull/2`, Release `defense-v4.0`, frozen in `runs/defense_v4/`):
  - 7-detector converged patch bank (fixed RetinaNet/APRICOT gap: `87.1% → 93.2%`, misses `93 → 49`).
  - Removed frozen YOLO dependency, added pure-PyTorch M5 Pro `mps` FP16 + fused TorchScript/CoreML export, distilled 108 MB `ConvNeXt-Tiny` `r8d` (**113.5 FPS compiled / 89.7 FPS eager @ 512px**, 4×–6× faster than v3).
  - Fixed 1080p letterbox mismatch (`recorded` jumped `7/22` v3@640 → `14/22` v4 Fast512, `0/14` clean FP).
- **Defense v5 (`foureyes_v5`)** — **READY / MERGING** (PR #3 `https://github.com/aidan-neel/foureyes/pull/3`, Release `foureyes-v5.0`, frozen in `runs/defense_v5/`):
  - **Real handheld webcam breakthrough**: **`21 / 22` (`95.5%`) genuine recorded frames on Cascade (`soft_or` + `512+640` max-scale)** and **`20 / 22` (`90.9%`) on Fast 512 (`foureyes_v5_fast.pt`, 142 FPS compiled / 90 FPS eager, zero YOLO)** — **0 regressions vs v3 & v4**, `0/14` clean room FP, `0.0–0.2% / 0.8%` `coco_reserved` FPR.
  - **Forge Website upgrades**: Live `v5 / v4 / v3` version switcher (VRAM-safe lazy swap) + live `rtsp://` / `rtsps://` stream input + `foureyes_v5_*` checkpoint naming.
  - **Persistent repo context**: `AGENTS.md` + `.context/` folder (this directory).
- **Defense v6** — **PLANNED NEXT** (initial WIP parked on branch `feat/defense-v6-motion-wip`, commit `3237f1d`):
  - **Motion-robust live video**: Patch-only object motion smear + rotational smear + rolling shutter (`v5_motion_aug.py`) + `< 0.5 ms/frame` real-time `TemporalPatchTracker` with Schmitt-trigger hysteresis and velocity-compensated mask/box coasting (`v5_temporal.py`).

## Related Work
- **FPI Master Uncompressed Zip**: GitHub Release `fpi-apex-v5-master` (`fpi_apex_v5_master_uncompressed.zip`, 22.0 MB `ZIP_STORED`).
- **Sibling VLM Real-Time Thread (`homeserver`, `/home/aneel/braille`)**: `[Real-Time VLM Adversarial Detector Hill-Climb (Braille)](t3-thread://v2/33d2f56d-3fc8-4739-b27d-0341e525a9ac/mcp:launch:8d2bb0d6895a7db5ac4f132ecd78b7ebba9119c0e7e5c8ca966f74ef728aa927)`.
