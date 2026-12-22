"""Frozen defense version discovery, metadata, and allow-listed download catalogs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from yolo_patch_forge.defense.detectors.segnet_v3 import V3InferenceConfig
from yolo_patch_forge.web import defense_live_render as render

LiveVersion = Literal["v3", "v4", "v5", "v6", "v7", "v8", "v12", "v13"]
VERSION_ORDER: tuple[LiveVersion, ...] = ("v13", "v12", "v8", "v7", "v6", "v5", "v4", "v3")
VERSION_DIRS: dict[LiveVersion, str] = {
    "v13": "defense_v13",
    "v12": "defense_v12",
    "v8": "defense_v8",
    "v7": "defense_v7",
    "v6": "defense_v6",
    "v5": "defense_v5",
    "v4": "defense_v4",
    "v3": "defense_v3",
}
VERSION_LABELS: dict[LiveVersion, str] = {
    "v13": "v13 (Fast 4x)",
    "v12": "v12 (YOLO+Motion)",
    "v8": "v8 (Fable Fast)",
    "v7": "v7 (Fable 3x)",
    "v6": "v6 (Motion)",
    "v5": "v5 (Webcam)",
    "v4": "v4 (Physical)",
    "v3": "v3 (Legacy)",
}
VERSION_DOWNLOAD_NAMES: dict[LiveVersion, tuple[str, str]] = {
    "v13": ("v13_opus", "v13_fable"),
    "v12": ("v12_opus", "v12_fable"),
    "v8": ("v8_opus", "v8_fable_91_25fps"),
    "v7": ("v7_opus", "v7_fable"),
    "v6": ("v6_opus_89_142fps", "v6_fable_91_30fps"),
    "v5": ("v5_opus_90_142fps", "v5_fable_94_30fps"),
    "v4": ("v4_opus_75_114fps", "v4_fable_72_25fps"),
    "v3": ("v3_opus_59_45fps", "v3_fable_59_25fps"),
}
HAIKU_DOWNLOAD_NAMES: dict[LiveVersion, str] = {
    "v6": "v6_haiku_64_571fps",
    "v5": "v5_haiku_66_574fps",
}


class LiveVersionInfo(BaseModel):
    id: LiveVersion
    label: str
    frozen_utc: str | None = None
    git_head: str | None = None
    thr_at_1: float
    thr_at_5: float
    fast_thr_at_1: float
    fast_thr_at_5: float
    has_haiku: bool = False
    haiku_thr_at_1: float | None = None
    haiku_thr_at_5: float | None = None


@dataclass
class VersionState:
    id: LiveVersion
    config: V3InferenceConfig
    fast_config: V3InferenceConfig | None
    frozen_utc: str | None
    git_head: str | None
    thr_at_1: float
    thr_at_5: float
    fast_thr_at_1: float
    fast_thr_at_5: float
    config_path: Path
    checkpoints: tuple[Path, ...]
    fast_checkpoints: tuple[Path, ...]
    haiku_config: V3InferenceConfig | None = None
    haiku_checkpoints: tuple[Path, ...] = ()
    haiku_thr_at_1: float | None = None
    haiku_thr_at_5: float | None = None
    haiku_config_path: Path | None = None

    def info(self) -> LiveVersionInfo:
        return LiveVersionInfo(
            id=self.id,
            label=VERSION_LABELS[self.id],
            frozen_utc=self.frozen_utc,
            git_head=self.git_head,
            thr_at_1=self.thr_at_1,
            thr_at_5=self.thr_at_5,
            fast_thr_at_1=self.fast_thr_at_1,
            fast_thr_at_5=self.fast_thr_at_5,
            has_haiku=self.haiku_config is not None,
            haiku_thr_at_1=self.haiku_thr_at_1,
            haiku_thr_at_5=self.haiku_thr_at_5,
        )


def resolve_path(runs_dir: Path, raw: Path) -> Path:
    if raw.is_absolute():
        return raw
    for candidate in (runs_dir.parent / raw, runs_dir / raw):
        if candidate.is_file():
            return candidate
    return runs_dir.parent / raw


def _parse_inference(runs_dir: Path, raw: dict) -> tuple[V3InferenceConfig, tuple[Path, ...]]:
    inference = dict(raw)
    resolved = tuple(
        resolve_path(runs_dir, Path(item)) for item in inference.get("checkpoints", [])
    )
    if not resolved:
        raise ValueError("frozen inference lists no checkpoints")
    inference["checkpoints"] = resolved
    if inference.get("recon_ae_checkpoint"):
        inference["recon_ae_checkpoint"] = resolve_path(
            runs_dir, Path(inference["recon_ae_checkpoint"])
        )
    return V3InferenceConfig.model_validate(inference), resolved


def _load_version(
    runs_dir: Path, weights_dir: Path, version: LiveVersion, path: Path
) -> VersionState:
    frozen = json.loads(path.read_text(encoding="utf-8"))
    config, resolved = _parse_inference(runs_dir, frozen["inference"])
    fast_config: V3InferenceConfig | None = None
    fast_resolved: tuple[Path, ...] = ()
    if frozen.get("fast_inference"):
        fast_config, fast_resolved = _parse_inference(runs_dir, frozen["fast_inference"])
    val = frozen["val"]
    thr_at_1, thr_at_5 = float(val["thr_at_1"]), float(val["thr_at_5"])
    fast_thr_1 = float(val["fast_thr_at_1"]) if val.get("fast_thr_at_1") is not None else thr_at_1
    fast_thr_5 = float(val["fast_thr_at_5"]) if val.get("fast_thr_at_5") is not None else thr_at_5
    missing = [str(item) for item in (*resolved, *fast_resolved) if not item.is_file()]
    if not (weights_dir / render.YOLO_WEIGHTS).is_file():
        missing.append(str(weights_dir / render.YOLO_WEIGHTS))
    if missing:
        raise ValueError("missing weights: " + ", ".join(missing))
    haiku_cfg: V3InferenceConfig | None = None
    haiku_ckpts: tuple[Path, ...] = ()
    haiku_t1: float | None = None
    haiku_t5: float | None = None
    haiku_path = runs_dir / f"{VERSION_DIRS[version]}_haiku" / "frozen_operating_points.json"
    if haiku_path.is_file():
        try:
            hfrozen = json.loads(haiku_path.read_text(encoding="utf-8"))
            h_cfg, h_res = _parse_inference(runs_dir, hfrozen["inference"])
            if all(item.is_file() for item in h_res):
                haiku_cfg, haiku_ckpts = h_cfg, h_res
                haiku_t1 = float(hfrozen["val"]["thr_at_1"])
                haiku_t5 = float(hfrozen["val"]["thr_at_5"])
        except (OSError, KeyError, TypeError, ValueError):
            haiku_cfg = None
    return VersionState(
        id=version,
        config=config,
        fast_config=fast_config,
        frozen_utc=frozen.get("frozen_utc"),
        git_head=frozen.get("git_head"),
        thr_at_1=thr_at_1,
        thr_at_5=thr_at_5,
        fast_thr_at_1=fast_thr_1,
        fast_thr_at_5=fast_thr_5,
        config_path=path,
        checkpoints=resolved,
        fast_checkpoints=fast_resolved,
        haiku_config=haiku_cfg,
        haiku_checkpoints=haiku_ckpts,
        haiku_thr_at_1=haiku_t1,
        haiku_thr_at_5=haiku_t5,
        haiku_config_path=haiku_path if haiku_cfg is not None else None,
    )


def scan_versions(
    runs_dir: Path, weights_dir: Path
) -> tuple[dict[LiveVersion, VersionState], str | None]:
    states: dict[LiveVersion, VersionState] = {}
    errors: list[str] = []
    for version in VERSION_ORDER:
        path = runs_dir / VERSION_DIRS[version] / "frozen_operating_points.json"
        if not path.is_file():
            continue
        try:
            states[version] = _load_version(runs_dir, weights_dir, version, path)
        except (OSError, KeyError, TypeError, ValueError) as error:
            errors.append(f"invalid frozen operating points at {path}: {error}")
    if states:
        return states, None
    if errors:
        return states, errors[0]
    v3_path = runs_dir / VERSION_DIRS["v3"] / "frozen_operating_points.json"
    return states, f"missing frozen operating points at {v3_path}"


def _add_versioned_checkpoint(
    entries: dict[str, tuple[Path, str, str]],
    prefix: str,
    ckpt: Path,
    kind: str,
) -> None:
    if kind == "convnext":
        key = f"{prefix}_convnext_s"
        if key not in entries:
            entries[key] = (
                ckpt,
                f"patchguard_{prefix}_convnext_small.pt",
                f"{prefix} ConvNeXt-S (Cascade #1, No YOLO)",
            )
    else:
        key = f"{prefix}_swinv2_t"
        if key not in entries:
            entries[key] = (
                ckpt,
                f"patchguard_{prefix}_swinv2_t.pt",
                f"{prefix} SwinV2-T (Cascade #2, No YOLO)",
            )


def _append_foureyes_downloads(
    entries: dict[str, tuple[Path, str, str]],
    runs_dir: Path,
    state: VersionState,
) -> None:
    prefix = state.id
    opus_name, fable_name = VERSION_DOWNLOAD_NAMES[prefix]
    haiku_name = HAIKU_DOWNLOAD_NAMES.get(prefix)
    if state.haiku_checkpoints and haiku_name:
        h_exports = runs_dir / f"{VERSION_DIRS[prefix]}_haiku" / "exports"
        folded = h_exports / "last_ema_512_folded.pt"
        ts_h = h_exports / "last_ema_512_folded_ts.pt"
        entries[f"foureyes_{prefix}_haiku"] = (
            folded if folded.is_file() else state.haiku_checkpoints[0],
            f"{haiku_name}.pt",
            f"{haiku_name} (BN-Folded, No YOLO)",
        )
        if ts_h.is_file():
            entries[f"foureyes_{prefix}_haiku_ts"] = (
                ts_h,
                f"{haiku_name}_ts.pt",
                f"{haiku_name} TorchScript (ANE/CoreML)",
            )
    if state.fast_checkpoints:
        entries[f"foureyes_{prefix}_fast"] = (
            state.fast_checkpoints[0],
            f"{opus_name}.pt",
            f"{opus_name} (No YOLO)",
        )
    ts_path = runs_dir / VERSION_DIRS[prefix] / "exports" / "last_ema_512.pt"
    if ts_path.is_file():
        entries[f"foureyes_{prefix}_fast_ts"] = (
            ts_path,
            f"{opus_name}_ts.pt",
            f"{opus_name} TorchScript (ANE/CoreML)",
        )
    bundled_fable = runs_dir / VERSION_DIRS[prefix] / "exports" / f"{fable_name}.pt"
    if bundled_fable.is_file():
        entries[f"foureyes_{prefix}_fable"] = (
            bundled_fable,
            f"{fable_name}.pt",
            f"{fable_name} (Single Bundle, No YOLO)",
        )
    fable_ts = bundled_fable.with_name(f"{fable_name}_ts.pt")
    if fable_ts.is_file():
        entries[f"foureyes_{prefix}_fable_ts"] = (
            fable_ts,
            f"{fable_name}_ts.pt",
            f"{fable_name} Fused TorchScript (ANE/CoreML)",
        )
    roles = ("primary", "secondary")
    parts = ("p1", "p2")
    parts_of = [c for c in state.checkpoints if c.resolve() != bundled_fable.resolve()]
    for idx, ckpt in enumerate(parts_of[:2]):
        role = roles[idx]
        part = parts[idx]
        entries[f"foureyes_{prefix}_cascade_{role}"] = (
            ckpt,
            f"{fable_name}_{part}.pt",
            f"{fable_name} ({part}, No YOLO)",
        )
    entries[f"foureyes_{prefix}_config"] = (
        state.config_path,
        f"{prefix}_operating_points.json",
        f"{prefix} Operating Points JSON",
    )


def _append_versioned_downloads(
    entries: dict[str, tuple[Path, str, str]],
    runs_dir: Path,
    state: VersionState,
) -> None:
    if state.id != "v4":
        _append_foureyes_downloads(entries, runs_dir, state)
        return
    prefix = state.id
    opus_name, _ = VERSION_DOWNLOAD_NAMES[prefix]
    if state.fast_checkpoints:
        entries[f"{prefix}_fast_convnext_t"] = (
            state.fast_checkpoints[0],
            f"{opus_name}.pt",
            f"{opus_name} (No YOLO)",
        )
    ts_path = runs_dir / VERSION_DIRS[prefix] / "exports" / "last_ema_512.pt"
    if ts_path.is_file():
        entries[f"{prefix}_fast_torchscript"] = (
            ts_path,
            f"patchguard_{prefix}_fast_512_torchscript.pt",
            f"{prefix} Fast 512 TorchScript (ANE/CoreML Ready)",
        )
    matched: set[Path] = set()
    for ckpt in state.checkpoints:
        lower = str(ckpt).lower()
        if "convnext" in lower and f"{prefix}_convnext_s" not in entries:
            _add_versioned_checkpoint(entries, prefix, ckpt, "convnext")
            matched.add(ckpt)
        elif "swinv2" in lower and f"{prefix}_swinv2_t" not in entries:
            _add_versioned_checkpoint(entries, prefix, ckpt, "swinv2")
            matched.add(ckpt)
    for ckpt in state.checkpoints:
        if ckpt in matched:
            continue
        kind = "convnext" if f"{prefix}_convnext_s" not in entries else "swinv2"
        _add_versioned_checkpoint(entries, prefix, ckpt, kind)
    entries[f"{prefix}_config"] = (
        state.config_path,
        f"defense_{prefix}_operating_points.json",
        f"{prefix} Operating Points JSON",
    )


def _append_v3_downloads(
    entries: dict[str, tuple[Path, str, str]], weights_dir: Path, state: VersionState
) -> None:
    ordered = sorted(state.checkpoints, key=lambda p: 0 if "convnext" in str(p).lower() else 1)
    for idx, ckpt in enumerate(ordered):
        lower = str(ckpt).lower()
        if "convnext" in lower and "convnext" not in entries:
            entries["convnext"] = (
                ckpt,
                "patchguard_v3_convnext_small.pt",
                "v3 ConvNeXt-S (Fast & Cascade #2)",
            )
        elif "swinv2" in lower and "swinv2" not in entries:
            entries["swinv2"] = (
                ckpt,
                "patchguard_v3_swinv2_t.pt",
                "v3 SwinV2-T (Cascade #1)",
            )
        else:
            key = f"ckpt_{idx}"
            entries[key] = (ckpt, f"{ckpt.parent.name}_{ckpt.name}", ckpt.parent.name)
    entries["yolo11n"] = (
        weights_dir / render.YOLO_WEIGHTS,
        render.YOLO_WEIGHTS,
        "YOLO11n (v3 Anomaly / Live Overlay)",
    )
    entries["config"] = (
        state.config_path,
        "frozen_operating_points.json",
        "v3 Operating Points JSON",
    )


def build_downloads(
    runs_dir: Path, weights_dir: Path, states: dict[LiveVersion, VersionState]
) -> dict[str, tuple[Path, str, str]]:
    entries: dict[str, tuple[Path, str, str]] = {}
    for version in VERSION_ORDER:
        if version == "v3":
            continue
        state = states.get(version)
        if state is not None:
            _append_versioned_downloads(entries, runs_dir, state)
    v3_state = states.get("v3")
    if v3_state is not None:
        _append_v3_downloads(entries, weights_dir, v3_state)
    return entries
