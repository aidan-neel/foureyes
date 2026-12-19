# Running Foureyes Locally (Apple Silicon M5 Pro / CUDA / CPU)

The Forge web preview runs over HTTP with sequential JPEG round-trips and a 30 FPS camera feed, so the browser FPS counter tops out around ~30–45 FPS even when Haiku finishes in `<2 ms`.

`scripts/foureyes_local.py` runs **directly on your machine** with zero FastAPI/HTTP/YOLO/Mitsuba dependencies, automatically uses **Apple Silicon `mps` FP16** (or **NVIDIA CUDA Graph FP16**), downloads checkpoints into `~/.cache/foureyes/` on first run (from `https://forge.aneel.dev` or GitHub Releases via `gh`), and displays **true model FPS** separately from camera/display FPS.

## Quick Start on macOS (Apple Silicon M5 Pro)

```bash
git clone https://github.com/aidan-neel/foureyes.git
cd foureyes

# 1. Benchmark true hardware FPS (no camera / HTTP cap)
uv run --script scripts/foureyes_local.py --model v6_haiku --bench
uv run --script scripts/foureyes_local.py --bench --all

# Optional: native Apple Neural Engine (CoreML FP16) benchmark for Haiku
uv run --script --with coremltools scripts/foureyes_local.py --model v6_haiku --bench --coreml

# 2. Live MacBook webcam (3-pane Input | Heatmap | Mitigated window; v10 anti-flicker ON by default)
uv run --script scripts/foureyes_local.py --model v6_haiku --source 0

# 3. Live RTSP camera (with v10 anti-flicker; pass --no-temporal to disable)
uv run --script scripts/foureyes_local.py --model v6_haiku --source rtsp://192.168.1.170

# 4. Uncapped live preview (re-runs inference without waiting for 30 FPS camera ticks; duplicate-frame safe)
uv run --script scripts/foureyes_local.py --model v6_haiku --source 0 --uncapped
```

> **Note:** `uv run --script` reads the inline PEP 723 header in `scripts/foureyes_local.py` and installs only `torch`, `torchvision`, `opencv-python`, `numpy`, and `pydantic` — skipping Mitsuba, DrJit, Ultralytics, and FastAPI.

## Available Models

| Flag (`--model`) | Release Name | RTX 3060 Speed | Best For |
|---|---|---:|---|
| `v6_haiku` (or `haiku`) | `v6_haiku_64_571fps` | **571 FPS** (`1.75 ms`) | Ultra-fast live / ANE / moving patches (43 MB) |
| `v5_haiku` | `v5_haiku_66_574fps` | **574 FPS** (`1.74 ms`) | Ultra-fast static webcam |
| `v6_opus` (or `opus`) | `v6_opus_89_142fps` | **142 FPS** (`7.0 ms` compiled) | Best speed + accuracy balance (motion + 20/22 recorded) |
| `v5_opus` | `v5_opus_90_142fps` | **142 FPS** (`7.0 ms` compiled) | Best static single-model balance |
| `v8_fable` (or `fable`) | `v8_fable_91_25fps` *(1 file, ANE FP16)* | **25–50 FPS** (`40.3 ms` p95 / `20 ms` hits) | Fastest Fable (`2.72×` faster p95 than v6, pure RGB, CoreML ANE FP16-safe) |
| `v6_fable` | `v6_fable_91_30fps` *(1 file)* | **9–30 FPS** (`109.8 ms` p95) | Legacy 2-scale Fable cascade bundle (motion) |
| `v5_fable` | `v5_fable_94_30fps` *(1 file)* | **9–30 FPS** (`109.8 ms` p95) | Legacy 2-scale Fable cascade bundle (`21/22` recorded) |

## Updating Your Checkout Easily

Run [`update.sh`](../update.sh) from inside the repo or pass any folder path:

```bash
./update.sh                  # auto-finds foureyes, pulls latest main, syncs uv
./update.sh /path/to/foureyes
./update.sh status           # branch, commits, model cache, service status
./update.sh models           # list available Foureyes models
```

## Live Window Hotkeys

- `1` / `2` / `3`: Switch live between **Haiku**, **Opus**, and **Fable**
- `t`: Toggle `<1 ms` Defense v10 anti-flicker stabilizer (ON by default; `--no-temporal` starts OFF)
- `f`: Toggle mitigation fill (`gray` / `svd80`)
- `g`: Toggle gate (`recall` @5% FPR / `strict` @1% FPR)
- `b`: Run an instant 100-iteration raw model benchmark in the terminal
- `q` / `ESC`: Quit
