"""Defense v11 multimodal patch segmenter: RGB FPN + supervised YOLO11n + FP32-safe Forensics.

Supports:
- Warm-starting RGB FPN weights from frozen v6 checkpoints (`r11a_soup_a50`, `r11b_soup_a50`).
- SwinV2 FP16-safe attention (`eps=1e-4` under FP16 so 512/576/640 are finite on MPS/ANE).
- Independent auxiliary logits (`rgb_logits`, `yolo_logits`, `forensic_logits`) supervision.
- Single-file cascade bundles compatible with `V3DetectorEngine` and shared `V11YoloExtractor`.
"""

from __future__ import annotations

import types
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from yolo_patch_forge.defense.detectors.segnet import _MEAN, _STD
from yolo_patch_forge.defense.detectors.segnet_v3 import _FPN
from yolo_patch_forge.defense.detectors.v11_evidence import (
    BoundedEvidenceFusion,
    V11ForensicBranch,
    V11YoloBranch,
)
from yolo_patch_forge.defense.detectors.v11_yolo_features import (
    YOLO_WEIGHTS,
    V11YoloExtractor,
    V11YoloRaw,
)

V11SegArch = Literal["convnext_tiny_fpn", "convnext_small_fpn", "swinv2_t_fpn"]


def patch_swinv2_fp16_safe(module: nn.Module, fp16_eps: float = 1e-4) -> int:
    """Fix torchvision SwinV2 ShiftedWindowAttentionV2 FP16 NaN at 576/640 padded windows.

    Torchvision's `shifted_window_attention` calls `F.normalize(q/k, dim=-1)` whose default
    `eps=1e-12` underflows to 0.0 in FP16 on zero-padded window tokens -> 0/0 = NaN.
    Wrapping `forward` on SwinV2 attention modules to compute attention in FP32 when input is FP16
    guarantees bit-finite outputs across 512, 576, and 640 on MPS/CoreML with negligible overhead.
    """
    patched = 0
    for m in module.modules():
        if m.__class__.__name__ == "ShiftedWindowAttentionV2" and not getattr(
            m, "_v11_fp16_safe", False
        ):
            cls_forward = type(m).forward

            def _safe_forward(self_mod: nn.Module, x: Tensor, _cls_fwd=cls_forward) -> Tensor:
                if x.dtype == torch.float16:
                    with torch.autocast(x.device.type, enabled=False):
                        return _cls_fwd(self_mod, x.float()).to(torch.float16)
                return _cls_fwd(self_mod, x)

            m.forward = types.MethodType(_safe_forward, m)  # type: ignore[method-assign]
            m._v11_fp16_safe = True  # type: ignore[attr-defined]
            patched += 1
    return patched


@dataclass
class V11Outputs:
    logits: Tensor
    rgb_logits: Tensor
    yolo_logits: Tensor | None = None
    forensic_logits: Tensor | None = None


class PatchSegNetV11(nn.Module):
    """RGB in [0, 1] -> full-res patch logits with supervised YOLO11n + Forensics fusion."""

    mean: Tensor
    std: Tensor

    def __init__(
        self,
        arch: V11SegArch = "convnext_small_fpn",
        pretrained_backbone: bool = True,
        *,
        use_v11_yolo: bool = True,
        use_v11_forensics: bool = True,
        fusion_bound: float = 4.0,
        neg_residual_scale: float = 1.0,
        yolo_weights: Path = YOLO_WEIGHTS,
    ) -> None:
        super().__init__()
        self.arch: V11SegArch = arch
        self.use_v11_yolo = bool(use_v11_yolo)
        self.use_v11_forensics = bool(use_v11_forensics)
        self.fusion_bound = float(fusion_bound)
        self.neg_residual_scale = float(neg_residual_scale)
        self.yolo_weights = Path(yolo_weights)

        self.net = _FPN(arch, pretrained_backbone)
        if arch == "swinv2_t_fpn":
            patch_swinv2_fp16_safe(self.net)

        self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1), persistent=False)

        self.yolo_branch = V11YoloBranch() if self.use_v11_yolo else None
        self.forensic_branch = V11ForensicBranch() if self.use_v11_forensics else None
        self.v11_yolo_extractor: V11YoloExtractor | None = None

        fusion_ch = 1
        if self.use_v11_yolo:
            fusion_ch += V11YoloBranch.out_channels + 1
        if self.use_v11_forensics:
            fusion_ch += V11ForensicBranch.out_channels + 1
        self.fusion = (
            BoundedEvidenceFusion(
                fusion_ch, bound=self.fusion_bound, neg_scale=self.neg_residual_scale
            )
            if (self.use_v11_yolo or self.use_v11_forensics)
            else None
        )

    def backbone_parameters(self) -> Iterator[nn.Parameter]:
        return self.net.get_submodule("backbone").parameters()

    def rgb_parameters(self) -> Iterator[nn.Parameter]:
        return self.net.parameters()

    def evidence_parameters(self) -> Iterator[nn.Parameter]:
        rgb_ids = {id(p) for p in self.net.parameters()}
        return (p for p in self.parameters() if id(p) not in rgb_ids)

    def decoder_parameters(self) -> Iterator[nn.Parameter]:
        bb_ids = {id(p) for p in self.backbone_parameters()}
        return (p for p in self.parameters() if id(p) not in bb_ids)

    def _get_yolo(self, images: Tensor, *, use_cache: bool = True) -> V11YoloRaw:
        if self.v11_yolo_extractor is None:
            self.v11_yolo_extractor = V11YoloExtractor(self.yolo_weights)
        if not use_cache:
            return self.v11_yolo_extractor(images, use_cache=False)
        return self.v11_yolo_extractor(images)

    def forward_with_aux(
        self,
        images: Tensor,
        *,
        rgb_images: Tensor | None = None,
        yolo_raw: V11YoloRaw | None = None,
        forensic_raw: Tensor | None = None,
        skip_yolo: bool = False,
        yolo_drop_mask: Tensor | None = None,
        forensic_drop_mask: Tensor | None = None,
        rgb_bypass_mask: Tensor | None = None,
        return_aux: bool = True,
    ) -> V11Outputs:
        h, w = images.shape[-2:]
        rgb_in = images if rgb_images is None else rgb_images
        x = (rgb_in - self.mean) / self.std
        padded = False
        if self.arch == "swinv2_t_fpn" and (h % 32 or w % 32):
            x = F.pad(x, (0, -w % 32, 0, -h % 32))
            padded = True
        rgb_s2 = self.net(x)
        need_rgb_full = (
            return_aux
            or rgb_bypass_mask is not None
            or self.fusion is None
            or (skip_yolo and not self.use_v11_forensics)
            or padded
        )
        rgb_full = (
            F.interpolate(rgb_s2, size=x.shape[-2:], mode="bilinear", align_corners=False)[
                ..., :h, :w
            ]
            if need_rgb_full
            else rgb_s2
        )
        if self.fusion is None or (skip_yolo and not self.use_v11_forensics):
            return V11Outputs(logits=rgb_full, rgb_logits=rgb_full)

        s4_h, s4_w = max(1, (h + 3) // 4), max(1, (w + 3) // 4)
        rgb_for_s4 = rgb_full if padded else rgb_s2
        rgb_s4 = F.interpolate(rgb_for_s4, size=(s4_h, s4_w), mode="bilinear", align_corners=False)

        evidence_feats: list[Tensor] = []
        yolo_full: Tensor | None = None
        for_full: Tensor | None = None

        if self.yolo_branch is not None:
            if skip_yolo:
                z_feat = rgb_s4.new_zeros((len(images), V11YoloBranch.out_channels, s4_h, s4_w))
                z_aux = rgb_s4.new_zeros((len(images), 1, s4_h, s4_w))
                evidence_feats.extend([z_feat, z_aux])
            else:
                raw = yolo_raw if yolo_raw is not None else self._get_yolo(images)
                y_feat, y_aux = self.yolo_branch(raw)
                if yolo_drop_mask is not None:
                    dm = yolo_drop_mask.to(y_feat.dtype)
                    y_feat = y_feat * dm
                    y_aux_f = y_aux * dm
                else:
                    y_aux_f = y_aux
                if return_aux:
                    yolo_full = F.interpolate(
                        y_aux, size=(h, w), mode="bilinear", align_corners=False
                    )
                evidence_feats.extend([y_feat, torch.tanh(y_aux_f / 4.0)])

        if self.forensic_branch is not None:
            f_feat, f_aux = self.forensic_branch(
                images, drop_mask=forensic_drop_mask, raw_forensics=forensic_raw
            )
            if return_aux:
                for_full = F.interpolate(f_aux, size=(h, w), mode="bilinear", align_corners=False)
            evidence_feats.extend([f_feat, torch.tanh(f_aux / 4.0)])

        fused_s4 = self.fusion(rgb_s4, evidence_feats)
        logits = F.interpolate(fused_s4, size=(h, w), mode="bilinear", align_corners=False)
        if rgb_bypass_mask is not None:
            bm = rgb_bypass_mask.to(logits.dtype)
            logits = logits * (1.0 - bm) + rgb_full * bm
        return V11Outputs(
            logits=logits,
            rgb_logits=rgb_full,
            yolo_logits=yolo_full,
            forensic_logits=for_full,
        )

    def forward(
        self,
        images: Tensor,
        *,
        skip_yolo: bool = False,
        yolo_raw: V11YoloRaw | None = None,
        forensic_raw: Tensor | None = None,
    ) -> Tensor:
        return self.forward_with_aux(
            images,
            skip_yolo=skip_yolo,
            yolo_raw=yolo_raw,
            forensic_raw=forensic_raw,
            return_aux=False,
        ).logits


def warm_start_rgb_from_checkpoint(model: PatchSegNetV11, ckpt_path: Path) -> int:
    """Load matching `net.*` RGB FPN weights from a v3/v6/v8 checkpoint into PatchSegNetV11."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    src = payload.get("state_dict", payload)
    dst = model.state_dict()
    matched = {
        k: v
        for k, v in src.items()
        if k.startswith("net.") and k in dst and dst[k].shape == v.shape
    }
    if not matched:
        raise ValueError(f"no matching net.* keys found in {ckpt_path} for arch {model.arch}")
    dst.update(matched)
    model.load_state_dict(dst)
    return len(matched)


def warm_start_full_from_checkpoint(model: PatchSegNetV11, ckpt_path: Path) -> int:
    """Load full matching v11 state (RGB + YOLO + Forensics + Fusion), keeping integer buffers."""
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    src = payload.get("state_dict", payload)
    dst = model.state_dict()
    matched = {
        k: v
        for k, v in src.items()
        if k in dst and dst[k].shape == v.shape and dst[k].is_floating_point()
    }
    if not matched:
        raise ValueError(f"no matching keys found in {ckpt_path} for arch {model.arch}")
    dst.update(matched)
    model.load_state_dict(dst)
    return len(matched)


def v11_checkpoint_payload(
    model: PatchSegNetV11, extra_meta: dict[str, object] | None = None
) -> dict:
    return {
        **(extra_meta or {}),
        "v11": True,
        "arch": model.arch,
        "use_v11_yolo": model.use_v11_yolo,
        "use_v11_forensics": model.use_v11_forensics,
        "fusion_bound": model.fusion_bound,
        "neg_residual_scale": model.neg_residual_scale,
        "state_dict": model.state_dict(),
    }


def save_v11_checkpoint(
    path: Path, model: PatchSegNetV11, extra_meta: dict[str, object] | None = None
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(v11_checkpoint_payload(model, extra_meta), path)


def build_v11_from_payload(payload: dict, device: str) -> PatchSegNetV11:
    model = PatchSegNetV11(
        arch=payload["arch"],
        pretrained_backbone=False,
        use_v11_yolo=bool(payload.get("use_v11_yolo", True)),
        use_v11_forensics=bool(payload.get("use_v11_forensics", True)),
        fusion_bound=float(payload.get("fusion_bound", 4.0)),
        neg_residual_scale=float(payload.get("neg_residual_scale", 1.0)),
    )
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval()


def load_v11_checkpoint(path: Path, device: str = "cpu") -> PatchSegNetV11:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not payload.get("v11"):
        raise ValueError(f"{path} is not a v11 checkpoint")
    return build_v11_from_payload(payload, device)
