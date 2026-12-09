"""Patch lineage: byte identity, perceptual hashes, low-frequency colour, and init chains.

Patches that share bytes, look alike, were warm-started from one another, or grew from the same
seeded init tensor belong to one lineage. A held-out split must never share a lineage with
training data, so every split decision starts from the components built here.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import BaseModel

PHASH_MAX_HAMMING = 10
LF_CORR_MIN = 0.85
PHASH_IMAGE_SIZE = 32
PHASH_LOW_FREQ = 8
LF_GRID = 8
SEEDED_INIT_MODES = frozenset({"uniform", "color_blocks", "spectral_noise"})

_HASH_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class PatchFeatures:
    """Perceptual fingerprint of one patch image."""

    phash: int
    lf_colour: np.ndarray


@dataclass(frozen=True)
class LineageNode:
    """One patch as the lineage graph sees it; `key` is its manifest path."""

    key: str
    sha256: str
    features: PatchFeatures
    init_mode: str | None = None
    init_seed: int | None = None
    init_parent_key: str | None = None


class LineageEdge(BaseModel):
    """Why two patches were joined into one lineage."""

    a: str
    b: str
    reason: str


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)

    return digest.hexdigest()


def _dct_matrix(size: int) -> np.ndarray:
    n = np.arange(size)
    basis = np.cos(np.pi * (2 * n[None, :] + 1) * n[:, None] / (2 * size))
    basis[0] *= np.sqrt(1.0 / size)
    basis[1:] *= np.sqrt(2.0 / size)

    return basis


_DCT = _dct_matrix(PHASH_IMAGE_SIZE)


def phash_bits(image: Image.Image) -> int:
    """63-bit DCT perceptual hash of the 32x32 luma: low-frequency AC terms above their median."""
    size = (PHASH_IMAGE_SIZE, PHASH_IMAGE_SIZE)
    luma = np.asarray(image.convert("L").resize(size, Image.Resampling.BOX), dtype=np.float64)
    coeffs = (_DCT @ luma @ _DCT.T)[:PHASH_LOW_FREQ, :PHASH_LOW_FREQ].ravel()[1:]
    bits = coeffs > np.median(coeffs)

    return int(sum(1 << index for index, bit in enumerate(bits) if bit))


def lf_colour_vector(image: Image.Image) -> np.ndarray:
    """Mean-centred 8x8 RGB block means, the patch's low-frequency colour layout."""
    grid = image.convert("RGB").resize((LF_GRID, LF_GRID), Image.Resampling.BOX)
    vector = np.asarray(grid, dtype=np.float64).ravel()

    return vector - vector.mean()


def patch_features(path: Path) -> PatchFeatures:
    """Load an image and compute its perceptual fingerprint."""
    with Image.open(path) as image:
        return PatchFeatures(phash=phash_bits(image), lf_colour=lf_colour_vector(image))


def phash_distance(a: PatchFeatures, b: PatchFeatures) -> int:
    """Hamming distance between two perceptual hashes."""
    return (a.phash ^ b.phash).bit_count()


def lf_correlation(a: PatchFeatures, b: PatchFeatures) -> float:
    """Pearson correlation of two low-frequency colour layouts; 0 when either is flat."""
    norm = float(np.linalg.norm(a.lf_colour) * np.linalg.norm(b.lf_colour))
    if norm == 0.0:
        return 0.0

    return float(a.lf_colour @ b.lf_colour) / norm


def near_duplicate_reason(a: PatchFeatures, b: PatchFeatures) -> str | None:
    """Describe why two patches look like one lineage, or `None` when they look unrelated."""
    distance = phash_distance(a, b)
    if distance <= PHASH_MAX_HAMMING:
        return f"phash_hamming={distance}"

    correlation = lf_correlation(a, b)
    if correlation >= LF_CORR_MIN:
        return f"lf_corr={correlation:.3f}"

    return None


class _UnionFind:
    def __init__(self, keys: Iterable[str]) -> None:
        self._parent = {key: key for key in keys}

    def find(self, key: str) -> str:
        root = key
        while self._parent[root] != root:
            root = self._parent[root]

        while self._parent[key] != root:
            self._parent[key], key = root, self._parent[key]

        return root

    def union(self, a: str, b: str) -> None:
        root_a, root_b = sorted((self.find(a), self.find(b)))
        self._parent[root_b] = root_a


def _grouped_edges(nodes: list[LineageNode]) -> list[LineageEdge]:
    groups: dict[tuple[str, str], list[str]] = {}
    for node in nodes:
        groups.setdefault(("sha256", node.sha256), []).append(node.key)
        seeded = node.init_mode in SEEDED_INIT_MODES and node.init_seed is not None
        if seeded and node.init_parent_key is None:
            label = f"init={node.init_mode}:seed={node.init_seed}"
            groups.setdefault(("init", label), []).append(node.key)

    edges: list[LineageEdge] = []
    for (kind, label), keys in sorted(groups.items()):
        anchor, *rest = sorted(keys)
        reason = "byte_identical" if kind == "sha256" else f"shared_{label}"
        edges += [LineageEdge(a=anchor, b=key, reason=reason) for key in rest]

    return edges


def _chain_edges(nodes: list[LineageNode]) -> list[LineageEdge]:
    keys = {node.key for node in nodes}
    by_sha = {node.sha256: node.key for node in sorted(nodes, key=lambda item: item.key)}
    edges: list[LineageEdge] = []
    for node in nodes:
        parent = node.init_parent_key
        if parent is None:
            continue

        target = parent if parent in keys else by_sha.get(parent)
        if target is not None and target != node.key:
            edges.append(LineageEdge(a=target, b=node.key, reason="init_patch_path"))

    return edges


def _similarity_edges(nodes: list[LineageNode]) -> list[LineageEdge]:
    edges: list[LineageEdge] = []
    for index, a in enumerate(nodes):
        for b in nodes[index + 1 :]:
            reason = near_duplicate_reason(a.features, b.features)
            if reason is not None and a.sha256 != b.sha256:
                edges.append(LineageEdge(a=a.key, b=b.key, reason=reason))

    return edges


def lineage_id_for(members: Iterable[str]) -> str:
    """Stable id of a lineage component, derived from its sorted member keys."""
    digest = hashlib.sha256("\n".join(sorted(members)).encode()).hexdigest()

    return f"lin_{digest[:12]}"


def build_lineage(nodes: Iterable[LineageNode]) -> tuple[dict[str, str], list[LineageEdge]]:
    """Join patches into lineage components; return `key -> lineage_id` and the joining edges.

    `init_parent_key` may name another node's key or a SHA-256 of the parent file.
    """
    ordered = sorted(nodes, key=lambda node: node.key)
    edges = _grouped_edges(ordered) + _chain_edges(ordered) + _similarity_edges(ordered)
    forest = _UnionFind(node.key for node in ordered)
    for edge in edges:
        forest.union(edge.a, edge.b)

    components: dict[str, list[str]] = {}
    for node in ordered:
        components.setdefault(forest.find(node.key), []).append(node.key)

    lineage = {key: lineage_id_for(members) for members in components.values() for key in members}
    edges.sort(key=lambda edge: (edge.a, edge.b, edge.reason))

    return lineage, edges
