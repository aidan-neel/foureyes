"""Generate intermittent val-only status report PNGs (curves + live heatmap comparison)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from yolo_patch_forge.defense.detectors.segnet_v3 import (
    ScoreRule,
    V3DetectorEngine,
    V3InferenceConfig,
)
from yolo_patch_forge.defense.v3_schema import (
    DEFENSE_V3_DIR,
    POSITIVE_VAL_DOMAINS,
    V3_CACHE_DIR,
    V3SampleRecord,
    load_v3_sample,
    read_v3_fit_index,
)

STATUS_DIR = DEFENSE_V3_DIR / "status_shots"


def _pick_val_samples(records: list[V3SampleRecord]) -> list[V3SampleRecord]:
    picks: list[V3SampleRecord] = []
    for domain in POSITIVE_VAL_DOMAINS:
        pos = [r for r in records if r.domain == domain and r.label == 1]
        if not pos:
            continue
        tiny = [r for r in pos if 120 <= r.visible_pixels < 1024]
        chosen = (
            tiny[len(tiny) // 2]
            if (tiny and domain in ("synth_2d", "photoreal"))
            else pos[len(pos) // 3]
        )
        picks.append(chosen)

    hard_neg = [r for r in records if r.domain == "dust2_shirt" and r.label == 0]
    if hard_neg:
        picks.append(hard_neg[len(hard_neg) // 3])

    clean = [r for r in records if r.domain == "clean_coco" and r.label == 0]
    if clean:
        picks.append(clean[len(clean) // 4])

    return picks


def _blend_heatmap(image: np.ndarray, prob: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    base = np.stack([gray, gray, gray], axis=-1).astype(np.float32) * 0.55
    cmap = (plt.get_cmap("inferno")(np.clip(prob, 0.0, 1.0))[..., :3] * 255.0).astype(np.float32)
    alpha = np.clip(0.18 + 0.72 * prob, 0.0, 0.90)[..., None]
    out = base * (1.0 - alpha) + cmap * alpha

    return np.clip(out, 0, 255).astype(np.uint8)


def _draw_gt_outline(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = image.copy()
    if mask.any():
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(out, contours, -1, (0, 255, 110), 2)

    return out


def _render_heatmap_sheet(
    picks: list[V3SampleRecord],
    v2_ckpt: Path,
    v3_ckpt: Path | None,
    v3_label: str,
    cache_dir: Path,
    device: str,
    out_path: Path,
) -> None:
    samples = [load_v3_sample(r, cache_dir) for r in picks]
    batch = torch.stack(
        [torch.from_numpy(s.image).permute(2, 0, 1).float() / 255.0 for s in samples]
    )

    v2_engine = V3DetectorEngine(
        V3InferenceConfig(
            checkpoints=(v2_ckpt,), scales=(1.5,), score_rule=ScoreRule(kind="pool16")
        ),
        device,
    )
    with torch.no_grad():
        v2_probs, _, v2_scores = v2_engine(batch)
    v2_probs_np = v2_probs[:, 0].cpu().numpy()
    v2_scores_l = v2_scores.cpu().tolist()
    del v2_engine
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    v3_probs_np = None
    v3_scores_l = None
    if v3_ckpt is not None and v3_ckpt.is_file():
        payload = torch.load(v3_ckpt, map_location="cpu", weights_only=True)
        needs_ae = bool(isinstance(payload, dict) and payload.get("use_recon_ae", False))
        ae_path = Path("runs/defense_v3/recon_ae/best_ae.pt") if needs_ae else None
        v3_engine = V3DetectorEngine(
            V3InferenceConfig(
                checkpoints=(v3_ckpt,),
                use_recon_ae=needs_ae,
                recon_ae_checkpoint=ae_path,
                scales=(1.0,),
                score_rule=ScoreRule(kind="pool16"),
            ),
            device,
        )
        with torch.no_grad():
            v3_probs, _, v3_scores = v3_engine(batch)
        v3_probs_np = v3_probs[:, 0].cpu().numpy()
        v3_scores_l = v3_scores.cpu().tolist()
        del v3_engine
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cols = 3 if v3_probs_np is not None else 2
    fig, axes = plt.subplots(
        len(samples), cols, figsize=(3.6 * cols, 3.0 * len(samples)), squeeze=False
    )
    fig.patch.set_facecolor("#0f1117")
    for row, sample in enumerate(samples):
        rec = sample.record
        gt_vis = _draw_gt_outline(
            sample.image, sample.mask if rec.label else np.zeros_like(sample.mask)
        )
        axes[row, 0].imshow(gt_vis)
        tag = f"POS {rec.visible_pixels}px" if rec.label else f"NEG ({rec.kind})"
        axes[row, 0].set_title(f"{rec.domain} | {tag}", color="white", fontsize=8.5)
        axes[row, 0].axis("off")

        v2_p = v2_probs_np[row]
        v2_px = int((v2_p >= 0.5).sum())
        axes[row, 1].imshow(_blend_heatmap(sample.image, v2_p))
        axes[row, 1].set_title(
            f"v2 LR-ASPP | s={v2_scores_l[row]:.2f} | px={v2_px}", color="#ff9f68", fontsize=8.5
        )
        axes[row, 1].axis("off")

        if v3_probs_np is not None and v3_scores_l is not None:
            v3_p = v3_probs_np[row]
            v3_px = int((v3_p >= 0.5).sum())
            axes[row, 2].imshow(_blend_heatmap(sample.image, v3_p))
            axes[row, 2].set_title(
                f"{v3_label} | s={v3_scores_l[row]:.2f} | px={v3_px}", color="#7ee787", fontsize=8.5
            )
            axes[row, 2].axis("off")

    fig.suptitle(
        "Defense v3 Live Val Heatmap Status (fixed 0-1 inferno scale, val split only)",
        color="white",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)


def _render_progress_chart(defense_dir: Path, out_path: Path) -> None:
    runs_dir = defense_dir / "train_runs"
    histories: dict[str, list[dict]] = {}
    if runs_dir.is_dir():
        for run in sorted(runs_dir.iterdir()):
            hpath = run / "history.jsonl"
            if hpath.is_file():
                rows = [json.loads(line) for line in hpath.read_text().splitlines() if line.strip()]
                if rows:
                    histories[run.name] = rows

    baseline_path = defense_dir / "round0_v2_baseline.json"
    v2_j = None
    v2_domains: dict[str, float] = {}
    if baseline_path.is_file():
        bdata = json.loads(baseline_path.read_text())
        pick = next(
            (r for r in bdata if r["inference"]["score_rule"]["kind"] == "pool16"), bdata[0]
        )
        v2_j = pick["report"]["J"]
        for dom in POSITIVE_VAL_DOMAINS:
            if dom in pick["report"].get("q", {}):
                v2_domains[dom] = pick["report"]["q"][dom]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    fig.patch.set_facecolor("#0f1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9")
        for spine in ax.spines.values():
            spine.set_color("#30363d")

    if v2_j is not None:
        ax1.axhline(
            v2_j,
            color="#ff7b72",
            linestyle="--",
            linewidth=1.6,
            label=f"v2 baseline (J={v2_j:.3f})",
        )

    best_name, best_row = None, None
    for name, rows in histories.items():
        epochs = [r["epoch"] for r in rows]
        js = [r["val"]["J"] for r in rows]
        ax1.plot(epochs, js, marker="o", linewidth=2.0, label=f"{name} (best {max(js):.3f})")
        top = max(rows, key=lambda r: r["val"]["J"])
        if best_row is None or top["val"]["J"] > best_row["val"]["J"]:
            best_name, best_row = name, top

    ax1.set_title("Val Selection Objective J vs Epoch", color="white", fontsize=11)
    ax1.set_xlabel("Epoch", color="#c9d1d9")
    ax1.set_ylabel("J (higher is better)", color="#c9d1d9")
    ax1.grid(True, alpha=0.2, color="#8b949e")
    ax1.legend(facecolor="#0f1117", edgecolor="#30363d", labelcolor="white", fontsize=8)

    doms = list(POSITIVE_VAL_DOMAINS)
    x = np.arange(len(doms))
    w = 0.36
    v2_vals = [v2_domains.get(d, 0.0) for d in doms]
    ax2.bar(x - w / 2, v2_vals, width=w, color="#ff7b72", alpha=0.85, label="v2 baseline (pool16)")
    if best_row is not None:
        v3_vals = [best_row["val"].get("q", {}).get(d, 0.0) for d in doms]
        ax2.bar(
            x + w / 2,
            v3_vals,
            width=w,
            color="#58a6ff",
            alpha=0.9,
            label=f"best: {best_name} e{best_row['epoch']}",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(doms, rotation=22, ha="right", color="#c9d1d9", fontsize=8.5)
    ax2.set_ylim(0, 1.05)
    ax2.set_title("Per-Domain Quality Q_d on Val (Lineage-Balanced)", color="white", fontsize=11)
    ax2.grid(True, axis="y", alpha=0.2, color="#8b949e")
    ax2.legend(facecolor="#0f1117", edgecolor="#30363d", labelcolor="white", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--v3-checkpoint", type=Path, default=None)
    parser.add_argument("--v3-label", default="v3 current")
    parser.add_argument(
        "--v2-checkpoint",
        type=Path,
        default=Path("runs/defense_v2/train_runs/lraspp_mix_a/best.pt"),
    )
    parser.add_argument("--cache-dir", type=Path, default=V3_CACHE_DIR)
    parser.add_argument("--defense-dir", type=Path, default=DEFENSE_V3_DIR)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    records = read_v3_fit_index("val", args.cache_dir)
    picks = _pick_val_samples(records)
    hm_path = STATUS_DIR / f"{args.tag}_heatmaps.png"
    ch_path = STATUS_DIR / f"{args.tag}_progress.png"
    _render_heatmap_sheet(
        picks,
        args.v2_checkpoint,
        args.v3_checkpoint,
        args.v3_label,
        args.cache_dir,
        args.device,
        hm_path,
    )
    _render_progress_chart(args.defense_dir, ch_path)
    print(hm_path.resolve())
    print(ch_path.resolve())


if __name__ == "__main__":
    main()
