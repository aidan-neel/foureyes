"""CPU unit tests for Defense v14 losses, paired sampling, tail textures, and split isolation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from yolo_patch_forge.defense.detectors.segnet_v11 import V11Outputs
from yolo_patch_forge.defense.lineage import sha256_file
from yolo_patch_forge.defense.textures_unseen import UNSEEN_FAMILIES
from yolo_patch_forge.defense.v3_schema import V3SampleRecord
from yolo_patch_forge.defense.v3_textures import V3_VAL_UNSEEN_FAMILIES
from yolo_patch_forge.defense.v14_gate import load_selected, paired_bootstrap
from yolo_patch_forge.defense.v14_losses import (
    NegativeScoreQueue,
    V14LossConfig,
    compute_v14_loss,
)
from yolo_patch_forge.defense.v14_textures import V14_TAIL_FAMILIES, sample_v14_tail_texture
from yolo_patch_forge.defense.v14_train import V14TrainConfig
from yolo_patch_forge.defense.v14_train_data import v14_draw_paired_epoch


def test_v14_tail_families_disjoint_from_val_and_test_unseen() -> None:
    forbidden = set(V3_VAL_UNSEEN_FAMILIES) | set(UNSEEN_FAMILIES)
    assert set(V14_TAIL_FAMILIES).isdisjoint(forbidden)
    for fam in V14_TAIL_FAMILIES:
        tex = sample_v14_tail_texture(fam, seed=42)
        assert tex.shape == (256, 256, 3)
        assert tex.dtype == np.float32
        assert 0.0 <= float(tex.min()) <= float(tex.max()) <= 1.0


def test_v14_loss_tail_rank_queue_and_teacher_anchor() -> None:
    cfg = V14LossConfig()
    queue = NegativeScoreQueue(capacity=8)
    logits = torch.randn(2, 1, 64, 64, requires_grad=True)
    rgb_logits = logits * 0.9
    out = V11Outputs(logits=logits, rgb_logits=rgb_logits, yolo_logits=None, forensic_logits=None)
    masks = torch.zeros(2, 1, 64, 64)
    masks[0, :, 16:40, 16:40] = 1.0
    teacher = torch.tensor([6.0, -3.0])

    loss, metrics = compute_v14_loss(out, masks, cfg, neg_queue=queue, teacher_scores=teacher)
    assert torch.isfinite(loss)
    assert "neg_tail" in metrics and "rank" in metrics and "anchor" in metrics
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    assert queue.topk(4, logits.device) is not None


def _fake_rec(
    sid: str, domain: str, label: int, view_id: str | None = None, ref: str | None = None
) -> V3SampleRecord:
    return V3SampleRecord(
        sample_id=sid,
        suite="train",
        domain=domain,  # type: ignore[arg-type]
        label=label,  # type: ignore[arg-type]
        kind="patch" if label else "benign",
        image_path="a.png",
        mask_path="m.png" if label else None,
        background_id="coco:1",
        view_id=view_id,
        reference_id=ref,
        visible_pixels=400 if label else 0,
    )


def test_v14_paired_epoch_alternates_pos_neg_and_matches_twins() -> None:
    recs = [
        _fake_rec("p_base", "dust2_shirt", 1),
        _fake_rec("n_base", "clean_coco", 0),
        _fake_rec("p_web", "photoreal", 1, "v5_webcam:a"),
        _fake_rec("n_web", "photoreal", 0, "v5_webcam:a"),
        _fake_rec("p_mot", "photoreal", 1, "v11_motion:a"),
        _fake_rec("n_mot", "photoreal", 0, "v11_motion:a"),
        _fake_rec("p_pr", "photoreal", 1, "photoreal_real:v5"),
        _fake_rec("n_pr", "photoreal", 0, "photoreal_real:v5"),
        _fake_rec("p_v4", "photoreal", 1, "v4_train:a"),
        _fake_rec("n_v4", "photoreal", 0, "v4_train:a"),
        _fake_rec("p_tw1", "photoreal", 1, "v14_hard_phys:matted_board_dark", "twin_1"),
        _fake_rec("n_tw1", "photoreal", 0, "v14_hard_phys:matted_board_dark", "twin_1"),
        _fake_rec("n_tail", "synth_2d", 0, "v14_tail_neg:terrazzo"),
    ]
    cfg = V14TrainConfig(
        name="unit_v14",
        init_full_from=Path("dummy.pt"),
        samples_per_epoch=40,
        hard_neg_max_repeats=20,
    )
    draws, shared = v14_draw_paired_epoch(
        recs, cfg, hardness={1: 5.0}, rng=np.random.default_rng(7)
    )
    assert len(draws) == 40 and len(shared) == 20
    for b in range(20):
        p_rec, n_rec = recs[int(draws[2 * b])], recs[int(draws[2 * b + 1])]
        assert p_rec.label == 1 and n_rec.label == 0
        if shared[b]:
            assert p_rec.reference_id == n_rec.reference_id == "twin_1"


def _val_rec(i: int, label: int, domain: str = "synth_2d") -> V3SampleRecord:
    return V3SampleRecord(
        sample_id=f"s{label}_{i}",
        suite="val",
        domain=domain,
        label=label,
        kind="patch" if label else "clean",
        image_path="x.png",
        lineage_id=f"lin{i % 10}" if label else None,
        background_id=f"coco:{i}",
    )


def test_paired_bootstrap_is_zero_for_identical_detectors_and_positive_for_a_better_one() -> None:
    rng = np.random.default_rng(0)
    records = [_val_rec(i, 1) for i in range(200)] + [_val_rec(i, 0) for i in range(300)]
    base = {r.sample_id: float(rng.normal(2.0 if r.label else 0.0)) for r in records}
    better = {r.sample_id: base[r.sample_id] + (3.0 if r.label else 0.0) for r in records}

    same = paired_bootstrap(records, base, base, reps=50)
    assert same["strict_1pct"]["ci95"] == [0.0, 0.0]

    gain = paired_bootstrap(records, base, better, reps=50)
    assert gain["strict_1pct"]["ci95"][0] > 0


def test_freeze_refuses_failed_guardrails_and_changed_weights(tmp_path: Path) -> None:
    soups = {}
    for part in ("c", "s"):
        soups[part] = tmp_path / f"{part}.pt"
        soups[part].write_bytes(part.encode())
    good = {
        "name": "good",
        "guardrails_ok": True,
        "guardrail_fails": [],
        **{f"ckpt_{p}": str(f) for p, f in soups.items()},
        **{f"sha256_{p}": sha256_file(f) for p, f in soups.items()},
    }
    bad = good | {"name": "bad", "guardrails_ok": False, "guardrail_fails": ["motion"]}
    select = tmp_path / "select.json"
    select.write_text(json.dumps([good, bad]))

    assert load_selected(select, "good")["name"] == "good"
    with pytest.raises(ValueError, match="guardrails"):
        load_selected(select, "bad")

    soups["s"].write_bytes(b"different weights")
    with pytest.raises(ValueError, match="not the file the sweep scored"):
        load_selected(select, "good")
