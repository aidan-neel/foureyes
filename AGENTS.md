# Repository Agent Guide (`yolo-patch-forge` / `aidan-neel/foureyes`)

Read this file and `.context/` before starting any non-trivial defense, training, evaluation, or Forge web task.

## Workspace & Live Deployment Map
- **Dev repo**: `/home/aneel/yolo-patch-forge` (GitHub remote: `aidan-neel/foureyes`, private).
- **Live Forge worktree**: `/home/aneel/yolo-patch-forge-live` (detached HEAD synced to `origin/main`, served by `yolo-patch-forge-ui.service` at `http://127.0.0.1:8097` / `https://forge.aneel.dev`).
- **GPU**: Single local NVIDIA RTX 3060 (12 GB VRAM). Always keep GPU clean/unloaded when idle and never run GPU work inside read-only audit subagents (`CUDA_VISIBLE_DEVICES=""`).
- **Deployment targets**: Apple Silicon (Core ML), NVIDIA CUDA (PyTorch) and CPU fallback. The M5 Pro Localizer flow is one deployment. Keep inference independent of Ultralytics and separate YOLO checkpoints.

## Preferred Multi-Model Orchestration Stack
When the user enables delegation for ML / defense hill-climbing or multi-slice work, use this exact stack (details & option schemas in `.context/STACK_AND_WORKFLOW.md`):
1. **Orchestrator (current thread, Gemini 4 Neon)**: Holds full user intent, writes unambiguous concrete specs, synthesizes specialist outputs, runs GPU training/eval, verifies visually with real PNGs, and reports plainly.
2. **Claude Opus 5.6 High (`claudeAgent` / `claude-opus-5-6`, `effort="high"` MAX — default when safeguards allow)**: Extremely capable and smart, autistic and hard to talk to. Always brief with exact numbers, paths, boundaries, and non-goals; review and translate its output clearly.
3. **GPT-6.3 Astra High (`codex` / `gpt-6.3-astra`, `reasoningEffort="high"` MAX — fallback)**: Fallback when Opus 5.6 is unavailable or blocked by safeguards (e.g. adversarial patch/evasion tasks). Extreme ML/engineering intelligence for deep failure diagnosis, loss/architecture/hyperparameter design, and quantitative recipes; same explicit-spec and translation discipline.
4. **Gemini 4 Carbon xHigh (`antigravity` / `gemini-4-carbon`, `thought_level="xhigh"` when exposed, else `"high"`)**: Max-intelligence ML architect & red-team auditor (replaces Fable 5.2; Antigravity sessions only). Consult **before** expensive GPU training or dataset builds to catch compositor shortcuts, leakage, calibration flaws, and eval bugs early.
5. **Workers (only if really needed)**: **Gemini Helium** (`antigravity` / `gemini-helium`, `thought_level="high"`, Antigravity sessions only) or **DeepSeek V4.1 Flash 1214** (`opencode` / `opencode-go/deepseek-v4.1-flash` or `opencode/deepseek-v4.1-flash`, `variant="high"`, never `fast`/`pro`) for bounded implementation slices, dataset/script refactors, Forge backend/UI features, and unit tests.
- **Hard reasoning-effort ceiling**: Never use `max` (or `ultra`/`ultrathink`/`persistent`) reasoning on any model. Cap Opus 5.6, Astra, Helium, and DeepSeek at **`high`**; allow **`xhigh`** only on **Gemini 4 Carbon** for ML work (when supported by the provider).
- Keep at most **2 parallel delegates** at a time with **strictly disjoint file ownership**.

## Mandatory Anti-Regression & Zero-Leakage Rules
1. **Immutable frozen versions**: Never modify `runs/defense_v3/`, `runs/defense_v4/`, or any frozen `runs/defense_vN/`. Every new version writes strictly to its own `runs/defense_vN/`.
2. **Strict split isolation**: Never train or calibrate operating thresholds on held-out suites (`coco_reserved`, `test_id`, `dust2_*`, `photoreal_real_test`, `apricot`, `recorded`). Calibrate on `val` (`val_dev_backgrounds`), confirm on `val_confirm`, and run one-shot held-out evaluation once frozen.
3. **Per-frame anti-regression gate (`v3 → v4 → v5 → ...`)**: Before shipping any new defense version, run the fair `@640` letterboxed side-by-side check across all **22 verified genuine front-facing patch frames** in `recorded` (plus the 24 non-visible/back-of-board frames and 14 clean frames) and report **every single regression** where an earlier version hit and the new version missed. See `.context/ANTI_REGRESSION_AND_EVAL.md`.
4. **Recall-first & human-readable metrics**: User prefers false positives over false negatives and slightly larger masks over too small (`gray` and `svd80` fills are preferred). Always report plain-English metrics (`Recall`, `F1`, `AUROC`, `mIoU`, `FPR`, `FPS`) and verify detections visually via rendered PNG contact sheets.
5. **Repo hygiene**: All Python files `<= 500` lines (`bash scripts/check-file-length.sh`), `ruff check` & `ruff format --check`, `pytest` CPU tests, and for web changes `tsc --noEmit`, `biome check`, `vite build`.
6. **Keep `README.md` empty**: `README.md` must remain completely empty (0 bytes). Never write content into `README.md` or regenerate a README.
7. **Ship both backends for both packages**: Every Foureyes and yolovfast release must ship one ZIP per package containing both the Apple Silicon Core ML and NVIDIA CUDA TorchScript models, plus CPU fallback. Preserve automatic backend selection and explicit overrides. Do not publish a single-platform release. Before publishing, run `python -I scripts/check_release_backends.py <zip> --expect coreml` on Apple Silicon and `--expect cuda` on an NVIDIA system against the same ZIP digest. Check `--expect cpu` with CUDA hidden. Include both platforms in the release notes.

## Context Folder Index
- [STACK_AND_WORKFLOW.md](.context/STACK_AND_WORKFLOW.md) — Exact delegate provider/model/option configs, research log rules, Forge deploy & GitHub Release commands.
- [ANTI_REGRESSION_AND_EVAL.md](.context/ANTI_REGRESSION_AND_EVAL.md) — Exact 22 genuine `recorded` frame list, v3/v4/v5 regression scoreboard, held-out suites, and split-isolation checks.
- [ARCHITECTURE_AND_FINDINGS.md](.context/ARCHITECTURE_AND_FINDINGS.md) — Durable ML breakthroughs, caught P0 bugs, and abandoned dead ends so we never repeat mistakes.
- [ROADMAP_AND_STATUS.md](.context/ROADMAP_AND_STATUS.md) — Version history (v3 → v4 → v5 → v6 motion), PR/Release links, and live features.
