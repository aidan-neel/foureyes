"""Pure-PyTorch human-parsing upper-garment segmentation and mask caching."""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from yolo_patch_forge.photoreal.coco_photos import FniPhotoRecord
from yolo_patch_forge.photoreal.photo_analysis import rasterize_coco_polygons

DEFAULT_PARSING_WEIGHTS_DIR = Path("runs/photoreal/parsing_cache/weights")
DEFAULT_PARSING_CACHE_DIR = Path("runs/photoreal/parsing_cache/masks")

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_MODEL_REPOS = {
    "b2": ("segformer_b2_clothes", "mattmdjaga/segformer_b2_clothes"),
    "b3": ("segformer-b3-fashion", "sayeed99/segformer-b3-fashion"),
}
_HIDDEN_SIZES = (64, 128, 320, 512)
_NUM_HEADS = (1, 2, 5, 8)
_PATCH_SIZES = (7, 3, 3, 3)
_STRIDES = (4, 2, 2, 2)
_SR_RATIOS = (8, 4, 2, 1)
_MLP_RATIOS = (4, 4, 4, 4)
_STAGE_CFG = tuple(zip(_NUM_HEADS, _SR_RATIOS, _MLP_RATIOS, strict=True))
_DECODER_HIDDEN_SIZE = 768
_B2_UPPER_IDS = (4, 7)
_B2_OCCLUDE_IDS = (2, 11, 14, 15, 16, 17)
_B2_BOUNDARY_IDS = (1, 3, 5, 6, 8, 9, 10, 12, 13)
_B2_FALLBACK_EXCLUDE_IDS = (1, 2, 5, 6, 8, 11, 14, 15, 16, 17)
_B3_EXCLUDE_IDS = (7, 8, 9, 17, 20, 25, 26, 28, 29, 30, 34, 36, 44)
_B3_THIN_IDS = (17, 36)
_B3_ZIPPER_PROB_MIN = 0.02
_B3_COARSE_FALLBACK_IDS = (17, 25, 26, 20, 7, 8)


class OverlapPatchEmbedding(nn.Module):
    def __init__(self, in_channels: int, hidden_size: int, patch_size: int, stride: int) -> None:
        super().__init__()
        padding = patch_size // 2
        self.proj = nn.Conv2d(in_channels, hidden_size, patch_size, stride=stride, padding=padding)
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        height, width = x.shape[-2:]
        return self.layer_norm(x.flatten(2).transpose(1, 2)), height, width


class AttentionBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, sr_ratio: int) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.sr_ratio = sr_ratio
        self.self = nn.ModuleDict(
            {
                "query": nn.Linear(hidden_size, hidden_size),
                "key": nn.Linear(hidden_size, hidden_size),
                "value": nn.Linear(hidden_size, hidden_size),
            }
        )
        if sr_ratio > 1:
            self.self["sr"] = nn.Conv2d(hidden_size, hidden_size, sr_ratio, stride=sr_ratio)
            self.self["layer_norm"] = nn.LayerNorm(hidden_size)
        self.output = nn.ModuleDict({"dense": nn.Linear(hidden_size, hidden_size)})

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, seq_len, channels = x.shape
        q = self.self["query"](x)
        query = q.view(batch, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        if self.sr_ratio > 1:
            reduced = x.permute(0, 2, 1).reshape(batch, channels, height, width)
            reduced = self.self["sr"](reduced).reshape(batch, channels, -1).permute(0, 2, 1)
            x = self.self["layer_norm"](reduced)
        key = self.self["key"](x).view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        value = self.self["value"](x).view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(query, key.transpose(-1, -2)) / (self.head_dim**0.5)
        probs = F.softmax(scores.float(), dim=-1).to(value.dtype)
        context = torch.matmul(probs, value).permute(0, 2, 1, 3).contiguous()
        return self.output["dense"](context.view(batch, seq_len, channels))


class DepthwiseConv(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(hidden_size, hidden_size, 3, padding=1, groups=hidden_size)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, _, channels = x.shape
        x = x.transpose(1, 2).view(batch, channels, height, width)
        return self.dwconv(x).flatten(2).transpose(1, 2)


class MixFFN(nn.Module):
    def __init__(self, hidden_size: int, mlp_ratio: int) -> None:
        super().__init__()
        expanded = hidden_size * mlp_ratio
        self.dense1 = nn.Linear(hidden_size, expanded)
        self.dwconv = DepthwiseConv(expanded)
        self.dense2 = nn.Linear(expanded, hidden_size)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = self.dwconv(self.dense1(x), height, width)
        return self.dense2(F.gelu(x))


class EncoderLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, sr_ratio: int, mlp_ratio: int) -> None:
        super().__init__()
        self.layer_norm_1 = nn.LayerNorm(hidden_size)
        self.attention = AttentionBlock(hidden_size, num_heads, sr_ratio)
        self.layer_norm_2 = nn.LayerNorm(hidden_size)
        self.mlp = MixFFN(hidden_size, mlp_ratio)

    def forward(self, x: torch.Tensor, height: int, width: int) -> torch.Tensor:
        x = x + self.attention(self.layer_norm_1(x), height, width)
        return x + self.mlp(self.layer_norm_2(x), height, width)


class SegFormerEncoder(nn.Module):
    def __init__(self, depths: tuple[int, ...]) -> None:
        super().__init__()
        patches, blocks = [], []
        for stage, depth in enumerate(depths):
            hidden = _HIDDEN_SIZES[stage]
            in_channels = 3 if stage == 0 else _HIDDEN_SIZES[stage - 1]
            patches.append(
                OverlapPatchEmbedding(in_channels, hidden, _PATCH_SIZES[stage], _STRIDES[stage])
            )
            layers = [EncoderLayer(hidden, *_STAGE_CFG[stage]) for _ in range(depth)]
            blocks.append(nn.ModuleList(layers))
        self.patch_embeddings = nn.ModuleList(patches)
        self.block = nn.ModuleList(blocks)
        self.layer_norm = nn.ModuleList(nn.LayerNorm(size) for size in _HIDDEN_SIZES)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = []
        for stage in range(4):
            x, height, width = self.patch_embeddings[stage](x)
            for block in cast(nn.ModuleList, self.block[stage]):
                x = block(x, height, width)
            x = self.layer_norm[stage](x)
            x = x.reshape(x.shape[0], height, width, -1).permute(0, 3, 1, 2).contiguous()
            features.append(x)
        return features


class LinearProjection(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(input_dim, _DECODER_HIDDEN_SIZE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x.flatten(2).transpose(1, 2))


class DecodeHead(nn.Module):
    def __init__(self, num_labels: int) -> None:
        super().__init__()
        self.linear_c = nn.ModuleList(LinearProjection(size) for size in _HIDDEN_SIZES)
        self.linear_fuse = nn.Conv2d(_DECODER_HIDDEN_SIZE * 4, _DECODER_HIDDEN_SIZE, 1, bias=False)
        self.batch_norm = nn.BatchNorm2d(_DECODER_HIDDEN_SIZE)
        self.classifier = nn.Conv2d(_DECODER_HIDDEN_SIZE, num_labels, 1)

    def forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        target_size = features[0].shape[-2:]
        projected = []
        for feature, linear in zip(features, self.linear_c, strict=True):
            batch, _, height, width = feature.shape
            x = linear(feature).permute(0, 2, 1).reshape(batch, -1, height, width)
            x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
            projected.append(x)
        x = self.linear_fuse(torch.cat(projected[::-1], dim=1))
        return self.classifier(F.relu(self.batch_norm(x)))


class SegFormerBackbone(nn.Module):
    def __init__(self, depths: tuple[int, ...]) -> None:
        super().__init__()
        self.encoder = SegFormerEncoder(depths)


class SegFormerForSemanticSegmentation(nn.Module):
    def __init__(self, depths: tuple[int, ...], num_labels: int) -> None:
        super().__init__()
        self.segformer = SegFormerBackbone(depths)
        self.decode_head = DecodeHead(num_labels)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.decode_head(self.segformer.encoder(pixel_values))


def _download_file(url: str, output_path: Path) -> None:
    if output_path.exists() and output_path.stat().st_size > 0:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with urllib.request.urlopen(url, timeout=120) as response, tmp_path.open("wb") as handle:
        while chunk := response.read(1024 * 1024):
            handle.write(chunk)
    tmp_path.replace(output_path)


def _load_segformer(
    kind: str, weights_dir: Path, device: torch.device, dtype: torch.dtype
) -> SegFormerForSemanticSegmentation:
    slug, repo = _MODEL_REPOS[kind]
    config_path = weights_dir / slug / "config.json"
    weights_path = weights_dir / slug / "pytorch_model.bin"
    base_url = f"https://huggingface.co/{repo}/resolve/main"
    _download_file(f"{base_url}/config.json", config_path)
    _download_file(f"{base_url}/pytorch_model.bin", weights_path)
    config = json.loads(config_path.read_text("utf-8"))
    depths = tuple(int(x) for x in config["depths"])
    num_labels = int(config.get("num_labels", len(config["id2label"])))
    model = SegFormerForSemanticSegmentation(depths, num_labels)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device=device, dtype=dtype).eval().requires_grad_(False)


def _dilate(mask: np.ndarray, pixels: int) -> np.ndarray:
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    kernel = np.ones((3, 3), dtype=np.uint8)
    return cv2.dilate(mask.astype(np.uint8), kernel, iterations=max(1, pixels)) > 0


def _exclusion(
    class_map: np.ndarray, ids: tuple[int, ...], thin_ids: tuple[int, ...] = ()
) -> np.ndarray:
    normal_ids = tuple(class_id for class_id in ids if class_id not in thin_ids)
    normal = _dilate(np.isin(class_map, normal_ids), 1)
    return normal | _dilate(np.isin(class_map, thin_ids), 2)


def _read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


class GarmentParser:
    def __init__(
        self,
        device: str = "cuda",
        weights_dir: Path = DEFAULT_PARSING_WEIGHTS_DIR,
        use_fashion_refine: bool = True,
    ) -> None:
        use_cpu = device == "cuda" and not torch.cuda.is_available()
        self.device = torch.device("cpu" if use_cpu else device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.weights_dir = Path(weights_dir)
        self.use_fashion_refine = use_fashion_refine
        self._models: dict[str, SegFormerForSemanticSegmentation] = {}

    def _model(self, kind: str) -> SegFormerForSemanticSegmentation:
        if kind not in self._models:
            self._models[kind] = _load_segformer(kind, self.weights_dir, self.device, self.dtype)
        return self._models[kind]

    def _predict(self, kind: str, rgb_crop: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        crop_h, crop_w = rgb_crop.shape[:2]
        resized = cv2.resize(rgb_crop, (512, 512), interpolation=cv2.INTER_LINEAR)
        normalized = (resized.astype(np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
        x = torch.from_numpy(normalized.transpose(2, 0, 1)[None]).to(self.device, self.dtype)
        with torch.inference_mode():
            logits = F.interpolate(
                self._model(kind)(x), size=(512, 512), mode="bilinear", align_corners=False
            )
            cls_512 = logits.argmax(dim=1)[0].byte().cpu().numpy()
            zip_512 = (
                F.softmax(logits.float(), dim=1)[0, 36].cpu().numpy() if kind == "b3" else None
            )
        classes = cv2.resize(cls_512, (crop_w, crop_h), interpolation=cv2.INTER_NEAREST)
        zip_prob = (
            cv2.resize(zip_512, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR)
            if zip_512 is not None
            else None
        )
        return classes, zip_prob

    @staticmethod
    def _crop_box(person_mask: np.ndarray) -> tuple[int, int, int, int]:
        height, width = person_mask.shape
        ys, xs = np.where(person_mask > 0.5)
        if len(xs) == 0:
            return 0, 0, width, height
        x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
        pad_x, pad_y = int(round((x1 - x0) * 0.15)), int(round((y1 - y0) * 0.15))
        return (
            max(0, x0 - pad_x),
            max(0, y0 - pad_y),
            min(width, x1 + pad_x),
            min(height, y1 + pad_y),
        )

    @staticmethod
    def _torso_mask(
        shape: tuple[int, int], quad: np.ndarray | None, x0: int, y0: int
    ) -> np.ndarray | None:
        if quad is None:
            return None
        mask = np.zeros(shape, dtype=np.uint8)
        shifted = np.round(quad - np.array([[x0, y0]], dtype=np.float32)).astype(np.int32)
        cv2.fillPoly(mask, [shifted], 1)
        return mask > 0

    @staticmethod
    def _soft_erode(mask: np.ndarray, margin_px: float) -> np.ndarray:
        if not mask.any():
            return np.zeros(mask.shape, dtype=np.float32)
        distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3)
        return np.clip(distance - margin_px, 0.0, 1.0).astype(np.float32)

    def parse_upper_garment_mask(
        self,
        rgb_u8: np.ndarray,
        person_mask: np.ndarray,
        torso_quad: np.ndarray | None = None,
        *,
        seam_margin_px: float = 3.0,
    ) -> np.ndarray:
        if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
            raise ValueError("rgb_u8 must have shape (H, W, 3)")
        if person_mask.shape != rgb_u8.shape[:2]:
            raise ValueError("person_mask must have shape (H, W) matching rgb_u8")
        quad = (
            None if torso_quad is None else np.asarray(torso_quad, dtype=np.float32).reshape(4, 2)
        )
        x0, y0, x1, y1 = self._crop_box(person_mask)
        rgb_crop = rgb_u8[y0:y1, x0:x1]
        person_crop = person_mask[y0:y1, x0:x1] > 0.5
        b2_cls, _ = self._predict("b2", rgb_crop)
        upper_b2 = np.isin(b2_cls, _B2_UPPER_IDS) & person_crop
        torso = self._torso_mask(person_crop.shape, quad, x0, y0)

        refined = upper_b2
        if self.use_fashion_refine:
            b3_cls, b3_zip = self._predict("b3", rgb_crop)
            fine = _exclusion(b3_cls, _B3_EXCLUDE_IDS, _B3_THIN_IDS)
            if b3_zip is not None:
                fine |= _dilate(b3_zip > _B3_ZIPPER_PROB_MIN, 2)
            refined = upper_b2 & ~fine
            if torso is not None:
                initial = int((upper_b2 & torso).sum())
                remaining = int((refined & torso).sum())
                if initial > 0 and remaining < initial * 0.30:
                    coarse = _exclusion(b3_cls, _B3_COARSE_FALLBACK_IDS, _B3_THIN_IDS)
                    refined = upper_b2 & ~coarse

        occlude = _exclusion(b2_cls, _B2_OCCLUDE_IDS, _B2_OCCLUDE_IDS)
        occlude |= _exclusion(b2_cls, _B2_BOUNDARY_IDS)
        garment = refined & ~occlude
        if torso is not None:
            torso_area = int(torso.sum())
            upper_area = int((upper_b2 & torso).sum())
            if torso_area > 0 and upper_area < torso_area * 0.10:
                fallback = _exclusion(b2_cls, _B2_FALLBACK_EXCLUDE_IDS, _B2_FALLBACK_EXCLUDE_IDS)
                garment = person_crop & ~fallback

        scale = max(rgb_u8.shape[:2]) / 640.0
        soft_crop = self._soft_erode(garment, max(0.0, seam_margin_px * scale))
        output = np.zeros(person_mask.shape, dtype=np.float32)
        output[y0:y1, x0:x1] = soft_crop
        return output

    @staticmethod
    def precompute_garment_masks(
        records: Sequence[FniPhotoRecord],
        coco_dir: Path,
        cache_dir: Path = DEFAULT_PARSING_CACHE_DIR,
        *,
        device: str = "cuda",
        force: bool = False,
    ) -> dict[int, Path]:
        parser = GarmentParser(device=device)
        cache_dir.mkdir(parents=True, exist_ok=True)
        outputs: dict[int, Path] = {}
        for record in records:
            output_path = cache_dir / f"coco_{record.image_id}.png"
            cached = load_cached_garment_mask(
                record.image_id, record.height, record.width, cache_dir
            )
            if cached is None or force:
                rgb = _read_rgb(Path(coco_dir) / "images" / record.file_name)
                person = rasterize_coco_polygons(record.segmentation, record.height, record.width)
                quad = np.asarray(record.torso_quad, dtype=np.float32)
                mask = parser.parse_upper_garment_mask(rgb, person, quad)
                encoded = (mask * 255).round().clip(0, 255).astype(np.uint8)
                Image.fromarray(encoded, mode="L").save(output_path)
            outputs[record.image_id] = output_path
        return outputs


def precompute_garment_masks(
    records: Sequence[FniPhotoRecord],
    coco_dir: Path,
    cache_dir: Path = DEFAULT_PARSING_CACHE_DIR,
    *,
    device: str = "cuda",
    force: bool = False,
) -> dict[int, Path]:
    return GarmentParser.precompute_garment_masks(
        records, coco_dir, cache_dir, device=device, force=force
    )


def load_cached_garment_mask(
    image_id: int,
    orig_h: int,
    orig_w: int,
    cache_dir: Path = DEFAULT_PARSING_CACHE_DIR,
) -> np.ndarray | None:
    path = Path(cache_dir) / f"coco_{image_id}.png"
    if not path.exists():
        return None
    try:
        with Image.open(path) as image:
            arr = np.asarray(image.convert("L"), dtype=np.uint8)
    except (OSError, ValueError):
        return None
    if arr.shape != (orig_h, orig_w):
        return None
    return arr.astype(np.float32) / 255.0
