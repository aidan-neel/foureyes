# yolo-patch-forge

YOLO adversarial patch generator (**FNI** — False Negative Induction / hiding, and **FPI** — False Positive Induction / hallucination) with a physically-accurate differentiable 3D world simulator built on **Mitsuba 3 (`cuda_ad_rgb` / `llvm_ad_rgb`) + PyTorch**.

## Architecture

- **`src/yolo_patch_forge/config.py`**: Typed Pydantic schemas (`TrainConfig`, `Sim3DConfig`, `EvalConfig`, `CameraCalibrationProfile`, `ForgeSettings`).
- **`src/yolo_patch_forge/sim3d/`**:
  - `meshes.py`: Procedural 3D patch geometry (`rigid_board`, wrinkled/draped `cloth_fold`, cylindrical `curved_panel`) and 3D world layouts (`outdoor_street`, `indoor_office`, `courtyard`).
  - `mitsuba_world.py`: Differentiable Mitsuba 3 Path Replay Backpropagation (`prb`) renderer with `twosided` Disney `principled` BRDF (roughness, specular, sheen, clearcoat), dynamic camera pose (`0.5m–15m`), directional sun, sky/indoor lighting, ray-traced cast-shadow occluders, and custom per-render `torch.autograd.Function` restoring scene state on backward.
  - `isp.py`: Differentiable printer ink/gamut/dynamic-range model (`sRGB <-> linear`) and camera ISP (exposure EV, Kelvin white balance, defocus + directional motion blur, ACES/Reinhard tonemapping, Poisson-Gaussian sensor noise, straight-through JPEG quantization).
  - `epson_matte.py`: Differentiable 16-primary Yule-Nielsen CMYK-Neugebauer **Epson Enhanced Matte Paper** profile (lifted matte blacks `Dmax ≈ 1.58`, neon cyan/magenta gamut compression, ink bleed, paper grain, ±8% batch drift, gamut loss, and soft-proof PNG export).
  - `physical_eot.py` & `physical_optics.py`: 100% GPU-batched differentiable 3D Print-to-Camera EoT engine (`phys3d_eot`) with 3D curved/bent/folded sheets, Oren-Nayar matte BRDF, dual-source warm/cool lighting, cast shadows, white paper borders, partial edge cutoffs, finger/clip occluders, Brown-Conrady radial lens distortion, chromatic aberration, FFT defocus/motion blur, auto-exposure, sensor noise, and real 4:2:0 DCT-JPEG STE.
  - `glb_loader.py` & `dust2_world.py`: GLB 2.0 static/skinned character loader (`EXT_texture_webp`, linear blend skinning, garment UV mapping, conforming torso cloth meshes) and cached Mitsuba 3 **Dust II** path-traced environment (`dust2_a_site`, `dust2_a_long`, `dust2_catwalk`, `dust2_ramp`, `dust2_goose`) with 3 selectable CS2-style characters (`cs2_agent`, `ct_vanguard`, `t_operative`) and end-to-end `prb` shirt/chest-patch gradients (`attacks/dust2_trainer.py`).
  - `eot2d.py`: Classic 2D-EoT baseline (affine/perspective + brightness/contrast/noise) for controlled 2D-vs-3D sim-to-real ablations.
- **`src/yolo_patch_forge/models/yolo_adapter.py`**: White-box differentiable Ultralytics YOLO wrapper (`yolo11n.pt`, `yolov8n.pt`, `yolo11s.pt`, `yolov8s.pt`, multi-model `YOLOEnsemble`) + batched NMS evaluation.
- **`src/yolo_patch_forge/data/`**: Read-only COCO `val2017` + recorded session loader (`datasets.py`) and empirical real-camera ISP calibrator (`calibration.py`).
- **`src/yolo_patch_forge/attacks/`**: Multi-scale logit pyramid parameterization + 3D EoT curriculum + EMA weights (`pyramid.py`), active-anchor BCE-to-zero FNI / top-3 FPI / `misclassify` losses + TV/NPS/print-fidelity regularizers (`losses.py`), Adam + cosine trainer (`optimizer.py`), batched GPU physical matte trainer (`physical_trainer.py`), exact `pHYs` DPI PNG export (`patch_io.py`), and presets (`person_fni`, `car_fni`, `person_fpi`, `stop_sign_fpi`, plus physical matte presets `person_fpi_matte`, `stop_sign_fpi_matte`, `car_fpi_matte`, `bicycle_fpi_matte`, `car_fni_matte`).
- **`src/yolo_patch_forge/eval/`**: Independent high-SPP held-out 3D physical benchmark (`bench3d.py`, `conditions.py`) and Artificial Analysis / LMArena editorial 300-DPI charts (`arena_charts.py`, `chart_style.py`, `frontier_chart.py`, `visualize.py`).
- **`src/yolo_patch_forge/dataset_gen/`**: Idempotent multi-family, multi-class adversarial patch + 3D-rendered paired scene + binary pixel mask + hard benign negative dataset generator (`schema.py`, `benign.py`, `render.py`, `builder.py`, `cli_cmd.py`).
- **`src/yolo_patch_forge/web/` & `web/`**: FastAPI loopback server (`127.0.0.1:8097`) + React/Vite/Tailwind `@neel-ui/react` web UI with two views: **Photoreal**, a patch tester that composites a frozen or uploaded FNI/FPI patch onto a gallery or uploaded photo and shows YOLO11n, YOLOv8n and held-out YOLO11m boxes, verdicts and frozen test metrics; and **Defense**, the frozen `runs/defense_v2` report.

## Quickstart

```bash
uv sync --locked

# Calibrate camera ISP profile from recorded sessions
uv run yolo-patch-forge calibrate

# Train a physical Epson Enhanced Matte FPI patch on the batched GPU 3D EoT engine
uv run yolo-patch-forge train --preset stop_sign_fpi_matte --backend phys3d_eot --steps 900 --batch-size 12

# Train a Mitsuba 3D-world preset
uv run yolo-patch-forge train --preset person_fpi --backend 3d_world --steps 300

# Run full 4-preset 2D-vs-3D training, held-out 3D benchmark, and Arena proof pack
uv run yolo-patch-forge suite --steps 450 --batch-size 8 --eval-samples 32 --eval-spp 16 --train-models yolo11n.pt yolov8n.pt

# Generate a diverse multi-family patch detector dataset with 3D pixel masks and benign negatives
uv run yolo-patch-forge dataset --output-dir datasets/patch_forge_v1 --scenes-per-patch 8
```

## Patch detection and mitigation (defense)

`src/yolo_patch_forge/defense/` trains and tests patch detectors without leaking test data.
Every step reads `runs/defense/split_manifest.json`, which puts each patch lineage in one split.

```bash
uv run yolo-patch-forge defense split          # lineage-grouped split manifest
uv run yolo-patch-forge defense build-data     # train/val, v1 test, Dust II FNI/FPI, APRICOT, reserved COCO
uv run yolo-patch-forge defense train          # LR-ASPP MobileNetV3 segmenter; checkpoint picked on val
uv run yolo-patch-forge defense calibrate      # freeze thresholds + mitigation recipe on val only
uv run yolo-patch-forge defense eval           # score each test suite once (refuses a rescore)
uv run yolo-patch-forge defense mitigate       # mask, fill, re-run YOLO on the test suites
uv run yolo-patch-forge defense report         # runs/defense/report.json, REPORT.md, figures/
uv run yolo-patch-forge defense audit          # leak audit, including edits after a test run
```

Training-free baselines (local gradient energy, local entropy, colourfulness) are scored next to
the learned segmenter. Negatives go through the same compositing and post-processing as patches.

## Web UI (forge.aneel.dev)

The photoreal patch tester picks patches from a gallery of every patch on disk:

- `runs/photoreal/*`: photoreal runs, frozen or earlier iterations.
- `runs/defense_attacks/*`: fresh attacks.
- `runs/hillclimb/**` and `datasets/patch_forge_v1/patches/raw/`: earlier patches.

The patch's objective sets the scene. FNI patches go on a shirt and FPI patches on a wall banner.

The live server runs from a separate worktree, `~/yolo-patch-forge-live`, pinned to a commit.
Edits in progress in this checkout don't reach the site. The worktree links `runs/`, `datasets/` and
`weights/` back to this checkout, so new runs show up without a deploy. The systemd user unit
`yolo-patch-forge-ui.service` serves it on `127.0.0.1:8097`.

To deploy a commit:

```bash
scripts/deploy_web.sh          # HEAD; pass a revision to pin another one
```

The script does these steps:

1. It checks out the commit in the live worktree.
2. It runs `uv sync --frozen` and builds `web/dist`.
3. It restarts the unit.
4. It fails if the catalog then lists no patches.

## Verification

```bash
uv sync --locked && uv run ruff format --check && uv run ruff check && uv run ty check && ./scripts/check-file-length.sh && uv run pytest
```
