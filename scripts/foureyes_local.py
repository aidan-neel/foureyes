#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy>=2.0,<3.0",
#   "opencv-python>=4.10,<6.0",
#   "pydantic>=2.10,<3.0",
#   "torch>=2.6,<2.12",
#   "torchvision>=0.21,<1.0",
# ]
# ///
"""Run Foureyes (Haiku 570 FPS / Sonnet 142 FPS / Fable 30 FPS) locally on MPS, CUDA, or CPU."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from yolo_patch_forge.defense.detectors.segnet_v3 import (  # noqa: E402
    PatchSegNetV3,
    load_v3_checkpoint,
)
from yolo_patch_forge.defense.detectors.v6_haiku import (  # noqa: E402
    FusedHaikuGuard,
    fold_bn_eval,
)
from yolo_patch_forge.defense.local_runner import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_FORGE_URL,
    MODEL_SPECS,
    FramePrediction,
    LocalFill,
    LocalGate,
    LocalPatchDetector,
    resolve_checkpoints,
    resolve_model_spec,
    run_frame_pipeline,
)
from yolo_patch_forge.defense.v6_temporal import TemporalPatchTracker  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class _LatestFrameCapture:
    """Background OpenCV reader that always serves the newest webcam/RTSP frame."""

    def __init__(self, source: int | str) -> None:
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open video source: {source}")
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._failed = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            ok, bgr = self.cap.read()
            if not ok or bgr is None:
                self._failed = True
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = bgr
                self._seq += 1
                self._failed = False

    def read(
        self, last_seq: int, *, wait_new: bool, timeout_s: float = 2.0
    ) -> tuple[np.ndarray | None, int]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if self._frame is not None and (not wait_new or self._seq != last_seq):
                    return self._frame.copy(), self._seq
                if self._failed and self._frame is None:
                    return None, last_seq
            time.sleep(0.001)
        return None, last_seq

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.cap.release()


def _render_hud(
    display: np.ndarray,
    heatmap: np.ndarray,
    mitigated: np.ndarray,
    pred: FramePrediction,
    *,
    detector: LocalPatchDetector,
    gate: LocalGate,
    fill_method: LocalFill,
    loop_fps: float,
    model_fps_ema: float,
) -> np.ndarray:
    h, w = display.shape[:2]
    triptych = np.concatenate([display, heatmap, mitigated], axis=1)
    bar_h = 68
    canvas = np.zeros((h + bar_h, w * 3, 3), dtype=np.uint8)
    canvas[:bar_h] = (18, 20, 26)
    canvas[bar_h:] = triptych

    status = "PATCH DETECTED" if pred.flagged else "CLEAN"
    status_color = (239, 68, 68) if pred.flagged else (34, 197, 94)
    thr = detector.threshold(gate)
    pct = 100.0 * pred.masked_pixels / max(pred.total_pixels, 1)
    line1 = (
        f"{status}  |  {detector.spec.name} ({detector.backend_label})  |  "
        f"Model: {pred.model_ms:.2f} ms ({model_fps_ema:.0f} FPS)  |  Loop: {loop_fps:.1f} FPS"
    )
    line2 = (
        f"Score: {pred.score:+.2f} / thr({gate}): {thr:+.2f} | "
        f"Mask: {pct:.1f}% ({fill_method}) | Track: {pred.track_state} | "
        "[1]Haiku [2]Sonnet [3]Fable [T]Track [F]Fill [G]Gate [B]Bench [Q]Quit"
    )
    cv2.putText(
        canvas, line1, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.60, status_color, 2, cv2.LINE_AA
    )
    cv2.putText(
        canvas, line2, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (203, 213, 225), 1, cv2.LINE_AA
    )

    pane_titles = ("Input", f"{detector.spec.name} Heatmap", f"Mitigated ({fill_method})")
    for idx, title in enumerate(pane_titles):
        x = idx * w + 10
        cv2.putText(
            canvas,
            title,
            (x, bar_h + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (248, 250, 252),
            2,
            cv2.LINE_AA,
        )
    return canvas


def _build_detector(model_name: str, args: argparse.Namespace) -> LocalPatchDetector:
    spec = resolve_model_spec(model_name)
    ckpts = resolve_checkpoints(
        spec,
        repo_root=REPO_ROOT,
        cache_dir=args.cache_dir,
        base_url=None if args.no_forge_url else args.base_url,
        auto_download=not args.no_download,
    )
    return LocalPatchDetector(
        spec,
        ckpts,
        device=args.device,
        compile_models=args.compile,
        cuda_graph=not args.no_cuda_graph,
        disable_roi=args.no_roi,
        fp32=args.fp32,
    )


def _bench_coreml_haiku(model_name: str, args: argparse.Namespace) -> dict[str, float | str]:
    try:
        import coremltools as ct
    except ImportError as exc:
        raise RuntimeError(
            "coremltools is not installed. Run on macOS with:\n"
            "  uv run --script --with coremltools scripts/foureyes_local.py "
            f"--model {model_name} --bench --coreml"
        ) from exc

    spec = resolve_model_spec(model_name)
    if not spec.is_haiku:
        raise RuntimeError(
            "--coreml FP16 ANE fast export is supported for Haiku (v6_haiku / v5_haiku)."
        )
    ckpts = resolve_checkpoints(
        spec,
        repo_root=REPO_ROOT,
        cache_dir=args.cache_dir,
        base_url=None if args.no_forge_url else args.base_url,
        auto_download=not args.no_download,
    )
    size = spec.input_size or 512
    pkg_path = args.cache_dir / f"{spec.label}_fp16.mlpackage"
    if not pkg_path.exists():
        print(f"[foureyes] converting {spec.label} -> CoreML FP16 ANE ({pkg_path}) ...")
        model = load_v3_checkpoint(ckpts[0], "cpu")
        assert isinstance(model, PatchSegNetV3)
        guard = FusedHaikuGuard(fold_bn_eval(model).eval()).eval()
        sample = torch.rand(1, 3, size, size)
        traced = torch.jit.trace(guard, sample)
        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name="images", shape=sample.shape)],
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.ALL,
        )
        mlmodel.save(str(pkg_path))
    else:
        mlmodel = ct.models.MLModel(str(pkg_path), compute_units=ct.ComputeUnit.ALL)

    feed = {"images": np.random.rand(1, 3, size, size).astype(np.float32)}
    for _ in range(args.warmup):
        mlmodel.predict(feed)
    times_ms = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        mlmodel.predict(feed)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    return {
        "model": spec.name,
        "label": spec.label,
        "backend": "CoreML FP16 (ANE/ALL)",
        "p50_ms": round(p50, 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "mean_ms": round(float(arr.mean()), 3),
        "fps": round(1000.0 / max(p50, 1e-6), 1),
        "peak_vram_mb": 0.0,
    }


def _run_bench(args: argparse.Namespace) -> int:
    targets = ["v6_haiku", "v6_sonnet", "v6_fable"] if args.all else [args.model]
    rows: list[dict[str, float | str]] = []
    for name in targets:
        if args.coreml:
            rows.append(_bench_coreml_haiku(name, args))
            continue
        detector = _build_detector(name, args)
        rows.append(detector.benchmark(warmup=args.warmup, iters=args.iters))
        del detector
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.json:
        print(json.dumps(rows, indent=2))
        return 0

    print("\nFoureyes Local Throughput Benchmark (pure model, no HTTP / camera cap)")
    print("-" * 86)
    print(
        f"{'Model':<12} {'Backend':<22} {'p50 ms':>8} {'p95 ms':>8} "
        f"{'Model FPS':>11} {'VRAM MB':>9}"
    )
    print("-" * 86)
    for row in rows:
        print(
            f"{str(row['model']):<12} {str(row['backend']):<22} "
            f"{float(row['p50_ms']):>8.2f} {float(row['p95_ms']):>8.2f} "
            f"{float(row['fps']):>11.1f} {float(row['peak_vram_mb']):>9.1f}"
        )
    print("-" * 86)
    return 0


def _run_image(detector: LocalPatchDetector, path: Path, args: argparse.Namespace) -> int:
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise FileNotFoundError(f"could not read image: {path}")
    detector.warmup(2)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    display, heatmap, mitigated, pred, _ = run_frame_pipeline(
        detector,
        rgb,
        gate=args.gate,
        fill_method=args.fill,
        dilation_px=args.dilation,
    )
    model_fps = 1000.0 / max(pred.model_ms, 1e-6)
    panel = _render_hud(
        display,
        heatmap,
        mitigated,
        pred,
        detector=detector,
        gate=args.gate,
        fill_method=args.fill,
        loop_fps=model_fps,
        model_fps_ema=model_fps,
    )
    summary = {
        "image": str(path),
        "model": detector.spec.name,
        "backend": detector.backend_label,
        "flagged": pred.flagged,
        "score": round(pred.score, 4),
        "threshold": round(detector.threshold(args.gate), 4),
        "model_ms": round(pred.model_ms, 3),
        "model_fps": round(model_fps, 1),
        "masked_pixels": pred.masked_pixels,
    }
    if args.save_out is not None:
        args.save_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.save_out), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        summary["saved_out"] = str(args.save_out)
        print(f"[foureyes] saved preview -> {args.save_out}", file=sys.stderr)
    print(json.dumps(summary, indent=2))
    if not args.headless:
        cv2.imshow("Foureyes Local", cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def _run_stream(detector: LocalPatchDetector, args: argparse.Namespace) -> int:
    source: int | str = int(args.source) if args.source.isdigit() else args.source
    detector.warmup(2)
    reader = _LatestFrameCapture(source)
    tracker: TemporalPatchTracker | None = TemporalPatchTracker() if args.temporal else None
    gate: LocalGate = args.gate
    fill_method: LocalFill = args.fill
    last_seq = -1
    frames = 0
    model_ms_ema: float | None = None
    loop_fps_ema = 0.0
    prev_t = time.perf_counter()
    saved = False

    print(
        f"[foureyes] running {detector.spec.name} on {detector.backend_label} "
        f"(source={args.source}, temporal={args.temporal}, uncapped={args.uncapped})"
    )
    try:
        while args.max_frames <= 0 or frames < args.max_frames:
            bgr, last_seq = reader.read(last_seq, wait_new=not args.uncapped)
            if bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            display, heatmap, mitigated, pred, _ = run_frame_pipeline(
                detector,
                rgb,
                gate=gate,
                fill_method=fill_method,
                dilation_px=args.dilation,
                tracker=tracker,
                context_key=f"{detector.spec.name}:{args.source}",
            )
            now = time.perf_counter()
            dt = max(now - prev_t, 1e-6)
            prev_t = now
            loop_fps_ema = (1.0 / dt) if frames == 0 else (0.85 * loop_fps_ema + 0.15 / dt)
            model_ms_ema = (
                pred.model_ms
                if model_ms_ema is None
                else (0.85 * model_ms_ema + 0.15 * pred.model_ms)
            )
            model_fps = 1000.0 / max(model_ms_ema, 1e-6)
            frames += 1

            panel = _render_hud(
                display,
                heatmap,
                mitigated,
                pred,
                detector=detector,
                gate=gate,
                fill_method=fill_method,
                loop_fps=loop_fps_ema,
                model_fps_ema=model_fps,
            )
            if args.save_out is not None and not saved:
                args.save_out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.save_out), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
                saved = True

            if args.headless:
                if frames == 1 or frames % 30 == 0 or frames == args.max_frames:
                    print(
                        f"[frame {frames}] {'PATCH' if pred.flagged else 'CLEAN'} "
                        f"score={pred.score:+.2f} model={pred.model_ms:.2f}ms "
                        f"({model_fps:.0f} FPS) loop={loop_fps_ema:.1f} FPS"
                    )
                continue

            cv2.imshow("Foureyes Local", cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("1"), ord("2"), ord("3")):
                target = {ord("1"): "v6_haiku", ord("2"): "v6_sonnet", ord("3"): "v6_fable"}[key]
                print(f"[foureyes] switching model -> {target} ...")
                detector = _build_detector(target, args)
                model_ms_ema = None
                if tracker is not None:
                    tracker.reset()
            elif key == ord("t"):
                tracker = None if tracker is not None else TemporalPatchTracker()
                print(f"[foureyes] temporal tracker: {'ON' if tracker is not None else 'OFF'}")
            elif key == ord("f"):
                fill_method = "svd80" if fill_method == "gray" else "gray"
            elif key == ord("g"):
                gate = "strict" if gate == "recall" else "recall"
            elif key == ord("b"):
                stats = detector.benchmark(warmup=10, iters=100)
                print(f"[foureyes] raw bench: {json.dumps(stats)}")
    finally:
        reader.close()
        if not args.headless:
            cv2.destroyAllWindows()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default="v6_haiku",
        help=f"Model tier ({', '.join(MODEL_SPECS)} or haiku/sonnet/fable). Default: v6_haiku",
    )
    parser.add_argument(
        "--source", default="0", help="Webcam index (0), RTSP URL, video, or image."
    )
    parser.add_argument(
        "--device", default="auto", help="auto (mps->cuda->cpu), mps, cuda, or cpu."
    )
    parser.add_argument("--bench", action="store_true", help="Run raw model throughput benchmark.")
    parser.add_argument(
        "--all", action="store_true", help="With --bench, benchmark Haiku/Sonnet/Fable."
    )
    parser.add_argument(
        "--coreml", action="store_true", help="With --bench on macOS, benchmark CoreML FP16 ANE."
    )
    parser.add_argument("--warmup", type=int, default=20, help="Benchmark warmup iterations.")
    parser.add_argument("--iters", type=int, default=100, help="Benchmark timed iterations.")
    parser.add_argument("--gate", choices=("recall", "strict"), default="recall")
    parser.add_argument("--fill", choices=("gray", "svd80"), default="gray")
    parser.add_argument("--dilation", type=int, default=12)
    parser.add_argument(
        "--temporal", action="store_true", help="Enable <0.4ms temporal patch tracking."
    )
    parser.add_argument(
        "--uncapped", action="store_true", help="Re-run inference without waiting on 30 FPS camera."
    )
    parser.add_argument(
        "--compile", action="store_true", help="Enable torch.compile on CUDA (Sonnet ~142 FPS)."
    )
    parser.add_argument(
        "--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture on Haiku."
    )
    parser.add_argument(
        "--no-roi", action="store_true", help="Disable RoI zoom refinement (Sonnet/Fable)."
    )
    parser.add_argument("--fp32", action="store_true", help="Force FP32 inference.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument(
        "--base-url", default=DEFAULT_FORGE_URL, help="Forge URL for direct checkpoint downloads."
    )
    parser.add_argument(
        "--no-forge-url", action="store_true", help="Skip Forge URL and use gh release download."
    )
    parser.add_argument(
        "--no-download", action="store_true", help="Fail instead of auto-downloading weights."
    )
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV GUI window.")
    parser.add_argument(
        "--max-frames", type=int, default=0, help="Stop after N frames (0 = unlimited)."
    )
    parser.add_argument(
        "--save-out", type=Path, default=None, help="Save rendered 3-pane preview PNG."
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON for --bench.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.bench:
        return _run_bench(args)
    detector = _build_detector(args.model, args)
    src_path = Path(args.source)
    if src_path.is_file() and src_path.suffix.lower() in IMAGE_EXTS:
        return _run_image(detector, src_path, args)
    return _run_stream(detector, args)


if __name__ == "__main__":
    raise SystemExit(main())
