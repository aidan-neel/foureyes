#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "numpy>=2.0,<3.0",
#   "opencv-python>=4.10,<6.0",
#   "pydantic>=2.10,<3.0",
#   "pydantic-settings>=2.7,<3.0",
#   "torch>=2.6,<2.12",
#   "torchvision>=0.21,<1.0",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu128"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cu128", marker = "sys_platform == 'win32'" }]
# torchvision = [{ index = "pytorch-cu128", marker = "sys_platform == 'win32'" }]
# ///
"""Run Foureyes (Haiku 570 FPS / Opus 142 FPS / Fable 30 FPS) locally on MPS, CUDA, or CPU."""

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

from yolo_patch_forge.defense.local_runner import (  # noqa: E402
    DEFAULT_CACHE_DIR,
    DEFAULT_FORGE_URL,
    MODEL_SPECS,
    FramePrediction,
    LocalFill,
    LocalGate,
    LocalPatchDetector,
    bench_coreml_haiku,
    resolve_checkpoints,
    resolve_model_spec,
    run_frame_pipeline,
)
from yolo_patch_forge.defense.v10_stabilizer import V10Stabilizer  # noqa: E402
from yolo_patch_forge.defense.v13_viz import (  # noqa: E402
    HEATMAP_STYLES,
    HeatmapStyle,
    VisualHeatDecay,
    render_xray_strip,
)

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
        self._capture_ms = 0.0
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
            captured_ms = time.monotonic() * 1000.0
            with self._lock:
                self._frame = bgr
                self._seq += 1
                self._capture_ms = captured_ms
                self._failed = False

    def read(
        self, last_seq: int, *, wait_new: bool, timeout_s: float = 2.0
    ) -> tuple[np.ndarray | None, int, float]:
        """Return `(bgr, seq, capture_ms)`; `seq` only advances when a fresh frame is decoded."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                if self._frame is not None and (not wait_new or self._seq != last_seq):
                    return self._frame.copy(), self._seq, self._capture_ms
                if self._failed and self._frame is None:
                    return None, last_seq, 0.0
            time.sleep(0.001)
        return None, last_seq, 0.0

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
    heatmap_style: HeatmapStyle = "ember",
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
    xray_tag = "ON" if pred.xray_summary is not None else "OFF"
    line2 = (
        f"Score: {pred.score:+.2f} / thr({gate}): {thr:+.2f} | "
        f"Mask: {pct:.1f}% ({fill_method}) | Heat: {heatmap_style} | XRay: {xray_tag} | "
        "[1-3]Model [H]Heat [X]XRay [T]Track [F]Fill [G]Gate [Q]Quit"
    )
    cv2.putText(
        canvas, line1, (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.60, status_color, 2, cv2.LINE_AA
    )
    cv2.putText(
        canvas, line2, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (203, 213, 225), 1, cv2.LINE_AA
    )

    pane_titles = (
        "Input",
        f"{detector.spec.name} ({heatmap_style})",
        f"Mitigated ({fill_method})",
    )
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
    if pred.xray_visuals is not None and pred.xray_summary is not None:
        s = pred.xray_summary
        strip = render_xray_strip(
            pred.xray_visuals,
            rgb_share=s.rgb_share,
            yolo_share=s.yolo_share,
            forensic_share=s.forensic_share,
            fusion_boost=s.fusion_boost,
            dominant_branch=s.dominant_branch,
            supported=s.supported,
            target_width=w * 3,
        )
        canvas = np.vstack([canvas, strip])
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
    spec = resolve_model_spec(model_name)
    ckpts = resolve_checkpoints(
        spec,
        repo_root=REPO_ROOT,
        cache_dir=args.cache_dir,
        base_url=None if args.no_forge_url else args.base_url,
        auto_download=not args.no_download,
    )
    return bench_coreml_haiku(
        spec, ckpts[0], cache_dir=args.cache_dir, warmup=args.warmup, iters=args.iters
    )


def _run_bench(args: argparse.Namespace) -> int:
    targets = ["v6_haiku", "v6_opus", "v6_fable"] if args.all else [args.model]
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
        heatmap_style=args.heatmap,
        xray=args.xray,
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
        heatmap_style=args.heatmap,
        loop_fps=model_fps,
        model_fps_ema=model_fps,
    )
    summary: dict[str, object] = {
        "image": str(path),
        "model": detector.spec.name,
        "backend": detector.backend_label,
        "flagged": pred.flagged,
        "score": round(pred.score, 4),
        "threshold": round(detector.threshold(args.gate), 4),
        "model_ms": round(pred.model_ms, 3),
        "model_fps": round(model_fps, 1),
        "masked_pixels": pred.masked_pixels,
        "heatmap_style": args.heatmap,
    }
    if pred.xray_summary is not None:
        s = pred.xray_summary
        summary["xray"] = {
            "supported": s.supported,
            "dominant_branch": s.dominant_branch,
            "rgb_share": s.rgb_share,
            "yolo_share": s.yolo_share,
            "forensic_share": s.forensic_share,
            "fusion_boost": s.fusion_boost,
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
    tracker: V10Stabilizer | None = V10Stabilizer() if args.temporal else None
    heat_decay = VisualHeatDecay()
    gate: LocalGate = args.gate
    fill_method: LocalFill = args.fill
    heatmap_style: HeatmapStyle = args.heatmap
    xray_on: bool = args.xray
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
            bgr, last_seq, capture_ms = reader.read(last_seq, wait_new=not args.uncapped)
            if bgr is None:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            display, heatmap, mitigated, pred, _ = run_frame_pipeline(
                detector,
                rgb,
                gate=gate,
                fill_method=fill_method,
                heatmap_style=heatmap_style,
                xray=xray_on,
                dilation_px=args.dilation,
                tracker=tracker,
                heat_decay=heat_decay,
                source_seq=last_seq,
                capture_ms=capture_ms,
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
                heatmap_style=heatmap_style,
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
                target = {ord("1"): "v6_haiku", ord("2"): "v6_opus", ord("3"): "v6_fable"}[key]
                print(f"[foureyes] switching model -> {target} ...")
                detector = _build_detector(target, args)
                model_ms_ema = None
                heat_decay.reset()
                if tracker is not None:
                    tracker = V10Stabilizer()
            elif key == ord("t"):
                tracker = None if tracker is not None else V10Stabilizer()
                heat_decay.reset()
                print(f"[foureyes] temporal tracker: {'ON' if tracker is not None else 'OFF'}")
            elif key == ord("f"):
                fill_method = "svd80" if fill_method == "gray" else "gray"
            elif key == ord("h"):
                heatmap_style = HEATMAP_STYLES[(HEATMAP_STYLES.index(heatmap_style) + 1) % 3]
            elif key == ord("x"):
                xray_on = not xray_on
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
        help=f"Model tier ({', '.join(MODEL_SPECS)} or haiku/opus/fable). Default: v6_haiku",
    )
    parser.add_argument(
        "--source", default="0", help="Webcam index (0), RTSP URL, video, or image."
    )
    parser.add_argument(
        "--device", default="auto", help="auto (mps->cuda->cpu), mps, cuda, or cpu."
    )
    parser.add_argument("--bench", action="store_true", help="Run raw model throughput benchmark.")
    parser.add_argument(
        "--all", action="store_true", help="With --bench, benchmark Haiku/Opus/Fable."
    )
    parser.add_argument(
        "--coreml", action="store_true", help="With --bench on macOS, benchmark CoreML FP16 ANE."
    )
    parser.add_argument("--warmup", type=int, default=20, help="Benchmark warmup iterations.")
    parser.add_argument("--iters", type=int, default=100, help="Benchmark timed iterations.")
    parser.add_argument("--gate", choices=("recall", "strict"), default="recall")
    parser.add_argument("--fill", choices=("gray", "svd80"), default="gray")
    parser.add_argument("--heatmap", choices=HEATMAP_STYLES, default="ember")
    parser.add_argument("--xray", action="store_true", help="Show 3-branch Evidence X-Ray strip.")
    parser.add_argument("--dilation", type=int, default=12)
    parser.add_argument(
        "--temporal",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="v10 anti-flicker stabilizer on live camera/RTSP (default on; --no-temporal).",
    )
    parser.add_argument(
        "--uncapped", action="store_true", help="Re-run inference without waiting on 30 FPS camera."
    )
    parser.add_argument(
        "--compile", action="store_true", help="Enable torch.compile on CUDA (Opus ~142 FPS)."
    )
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph on Haiku.")
    parser.add_argument("--no-roi", action="store_true", help="Disable RoI zoom refinement.")
    parser.add_argument("--fp32", action="store_true", help="Force FP32 inference.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--base-url", default=DEFAULT_FORGE_URL, help="Forge URL for downloads.")
    parser.add_argument("--no-forge-url", action="store_true", help="Skip Forge URL; use gh.")
    parser.add_argument("--no-download", action="store_true", help="Fail instead of downloading.")
    parser.add_argument("--headless", action="store_true", help="Disable OpenCV GUI window.")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0=inf).")
    parser.add_argument("--save-out", type=Path, default=None, help="Save rendered preview PNG.")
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
