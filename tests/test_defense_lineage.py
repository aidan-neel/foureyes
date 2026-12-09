"""Tests for patch lineage: perceptual hashing, colour correlation, and component building."""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from yolo_patch_forge.defense.lineage import (
    LF_CORR_MIN,
    PHASH_MAX_HAMMING,
    LineageNode,
    PatchFeatures,
    build_lineage,
    lf_correlation,
    patch_features,
    phash_distance,
    sha256_file,
)


def _write_patch(path: Path, seed: int, noise_std: float = 0.0) -> Path:
    rng = np.random.default_rng(seed)
    blocks = rng.uniform(0.0, 255.0, (16, 16, 3)).repeat(16, axis=0).repeat(16, axis=1)
    noisy = blocks + np.random.default_rng(seed + 1000).normal(0.0, noise_std, blocks.shape)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8)).save(path)

    return path


def _node(
    path: Path,
    root: Path,
    init_mode: str | None = None,
    init_seed: int | None = None,
    init_parent_key: str | None = None,
) -> LineageNode:
    return LineageNode(
        key=path.relative_to(root).as_posix(),
        sha256=sha256_file(path),
        features=patch_features(path),
        init_mode=init_mode,
        init_seed=init_seed,
        init_parent_key=init_parent_key,
    )


def test_noisy_copy_is_within_phash_and_lf_thresholds_while_unrelated_patch_is_not(
    tmp_path: Path,
) -> None:
    base = patch_features(_write_patch(tmp_path / "a.png", seed=1))
    noisy = patch_features(_write_patch(tmp_path / "b.png", seed=1, noise_std=6.0))
    other = patch_features(_write_patch(tmp_path / "c.png", seed=2))

    assert phash_distance(base, noisy) <= PHASH_MAX_HAMMING
    assert lf_correlation(base, noisy) >= LF_CORR_MIN
    assert phash_distance(base, other) > PHASH_MAX_HAMMING
    assert lf_correlation(base, other) < LF_CORR_MIN


def test_lf_correlation_is_zero_when_a_patch_is_flat() -> None:
    flat = PatchFeatures(phash=0, lf_colour=np.zeros(192))
    textured = PatchFeatures(phash=1, lf_colour=np.linspace(-1.0, 1.0, 192))

    assert lf_correlation(flat, textured) == 0.0


def test_byte_copy_near_duplicate_and_init_chains_join_one_lineage(tmp_path: Path) -> None:
    original = _write_patch(tmp_path / "runs/a/patch_raw.png", seed=1)
    copy = tmp_path / "suite/a_copy.png"
    copy.parent.mkdir(parents=True)
    shutil.copyfile(original, copy)
    near = _write_patch(tmp_path / "runs/near/patch_raw.png", seed=1, noise_std=6.0)
    child = _write_patch(tmp_path / "runs/child/patch_raw.png", seed=3)
    grandchild = _write_patch(tmp_path / "runs/grandchild/patch_raw.png", seed=4)
    unrelated = _write_patch(tmp_path / "runs/unrelated/patch_raw.png", seed=5)
    nodes = [
        _node(original, tmp_path),
        _node(copy, tmp_path),
        _node(near, tmp_path),
        _node(child, tmp_path, init_parent_key="runs/a/patch_raw.png"),
        _node(grandchild, tmp_path, init_parent_key=sha256_file(child)),
        _node(unrelated, tmp_path),
    ]

    lineage, edges = build_lineage(nodes)

    joined = {lineage[node.key] for node in nodes[:5]}
    assert len(joined) == 1
    assert lineage["runs/unrelated/patch_raw.png"] not in joined
    reasons = {edge.reason.split("=")[0] for edge in edges}
    assert {"byte_identical", "init_patch_path", "phash_hamming"} <= reasons


def test_shared_seeded_init_joins_patches_that_look_unrelated(tmp_path: Path) -> None:
    a = _write_patch(tmp_path / "a.png", seed=10)
    b = _write_patch(tmp_path / "b.png", seed=11)

    lineage, edges = build_lineage(
        [
            _node(a, tmp_path, init_mode="spectral_noise", init_seed=42),
            _node(b, tmp_path, init_mode="spectral_noise", init_seed=42),
        ]
    )

    assert lineage["a.png"] == lineage["b.png"]
    assert [edge.reason for edge in edges] == ["shared_init=spectral_noise:seed=42"]


def test_shared_seed_does_not_join_gray_init_or_warm_started_runs(tmp_path: Path) -> None:
    paths = [_write_patch(tmp_path / f"{name}.png", seed=20 + i) for i, name in enumerate("abcd")]
    nodes = [
        _node(paths[0], tmp_path, init_mode="gray", init_seed=7),
        _node(paths[1], tmp_path, init_mode="gray", init_seed=7),
        _node(paths[2], tmp_path, init_mode="spectral_noise", init_seed=7),
        _node(paths[3], tmp_path, init_mode="spectral_noise", init_seed=7, init_parent_key="x"),
    ]

    lineage, _ = build_lineage(nodes)

    assert len(set(lineage.values())) == 4


def test_lineage_ids_and_edges_do_not_depend_on_input_order(tmp_path: Path) -> None:
    nodes = [_node(_write_patch(tmp_path / f"p{i}.png", seed=i % 3), tmp_path) for i in range(6)]
    shuffled = nodes[:]
    random.Random(0).shuffle(shuffled)

    assert build_lineage(nodes) == build_lineage(shuffled)
