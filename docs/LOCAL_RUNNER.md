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

# 2. Live MacBook webcam (3-pane Input | Heatmap | Mitigated window)
uv run --script scripts/foureyes_local.py --model v6_haiku --source 0 --temporal

# 3. Live RTSP camera
uv run --script scripts/foureyes_local.py --model v6_haiku --source rtsp://192.168.1.170 --temporal

# 4. Uncapped live preview (re-runs inference without waiting for 30 FPS camera ticks)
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
| `v6_fable` (or `fable`) | `v6_fable_91_30fps` *(1 file)* | **30 FPS** | Max accuracy single-file cascade bundle (motion) |
| `v5_fable` | `v5_fable_94_30fps` *(1 file)* | **30 FPS** | Max accuracy single-file cascade bundle (21/22 recorded) |

## Live Window Hotkeys

- `1` / `2` / `3`: Switch live between **Haiku**, **Opus**, and **Fable**
- `t`: Toggle `<0.4 ms` temporal patch tracker
- `f`: Toggle mitigation fill (`gray` / `svd80`)
- `g`: Toggle gate (`recall` @5% FPR / `strict` @1% FPR)
- `b`: Run an instant 100-iteration raw model benchmark in the terminal
- `q` / `ESC`: Quit
