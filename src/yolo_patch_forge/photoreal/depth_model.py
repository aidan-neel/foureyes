"""Pure-PyTorch Depth Anything V2 metric depth inference with an optional disk cache."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

DEFAULT_DEPTH_WEIGHTS = Path(
    "runs/photoreal/depth_cache/depth_anything_v2_metric_hypersim_vits.pth"
)
DEFAULT_DEPTH_CACHE_DIR = Path("runs/photoreal/depth_cache/maps")

_PATCH_SIZE = 14
_EMBED_DIM = 384
_NUM_HEADS = 6
_DEPTH = 12
_FEATURES = 64
_OUT_CHANNELS = (48, 96, 192, 384)
_INTERMEDIATE_LAYERS = (2, 5, 8, 11)
_MAX_DEPTH_M = 20.0
_IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)
_IMAGENET_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = nn.Linear(_EMBED_DIM, _EMBED_DIM * 3, bias=True)
        self.proj = nn.Linear(_EMBED_DIM, _EMBED_DIM, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        batch, tokens, channels = x.shape
        head_dim = channels // _NUM_HEADS
        qkv = self.qkv(x).reshape(batch, tokens, 3, _NUM_HEADS, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).reshape(batch, tokens, channels)

        return self.proj(attended)


class _Mlp(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(_EMBED_DIM, _EMBED_DIM * 4, bias=True)
        self.fc2 = nn.Linear(_EMBED_DIM * 4, _EMBED_DIM, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _LayerScale(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(_EMBED_DIM))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


class _TransformerBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(_EMBED_DIM, eps=1e-6)
        self.attn = _Attention()
        self.ls1 = _LayerScale()
        self.norm2 = nn.LayerNorm(_EMBED_DIM, eps=1e-6)
        self.mlp = _Mlp()
        self.ls2 = _LayerScale()

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))

        return x


class _PatchEmbed(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, _EMBED_DIM, kernel_size=_PATCH_SIZE, stride=_PATCH_SIZE)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _DinoVisionTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        num_patches = (518 // _PATCH_SIZE) ** 2
        self.cls_token = nn.Parameter(torch.zeros(1, 1, _EMBED_DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, _EMBED_DIM))
        self.mask_token = nn.Parameter(torch.zeros(1, _EMBED_DIM))
        self.patch_embed = _PatchEmbed()
        self.blocks = nn.ModuleList(_TransformerBlock() for _ in range(_DEPTH))
        self.norm = nn.LayerNorm(_EMBED_DIM, eps=1e-6)

    def _interpolate_pos_encoding(self, tokens: Tensor, height: int, width: int) -> Tensor:
        token_count = tokens.shape[1] - 1
        trained_count = self.pos_embed.shape[1] - 1

        if token_count == trained_count and width == height:
            return self.pos_embed

        patch_h = height // _PATCH_SIZE
        patch_w = width // _PATCH_SIZE
        side = int(trained_count**0.5)
        pos_embed = self.pos_embed.float()
        scales = ((patch_h + 0.1) / side, (patch_w + 0.1) / side)
        grid = pos_embed[:, 1:].reshape(1, side, side, _EMBED_DIM).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, scale_factor=scales, mode="bicubic", antialias=False)

        if grid.shape[-2:] != (patch_h, patch_w):
            raise ValueError(f"bad positional grid shape {tuple(grid.shape[-2:])}")

        patch_pos_embed = grid.permute(0, 2, 3, 1).reshape(1, -1, _EMBED_DIM)

        return torch.cat((pos_embed[:, :1], patch_pos_embed), dim=1).to(tokens.dtype)

    def _prepare_tokens(self, x: Tensor) -> Tensor:
        height, width = x.shape[-2:]
        tokens = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat((cls_tokens, tokens), dim=1)

        return tokens + self._interpolate_pos_encoding(tokens, height, width)

    def intermediate_features(self, x: Tensor) -> list[Tensor]:
        patch_h, patch_w = x.shape[-2] // _PATCH_SIZE, x.shape[-1] // _PATCH_SIZE
        tokens = self._prepare_tokens(x)
        features = []

        for index, block in enumerate(self.blocks):
            tokens = block(tokens)
            if index in _INTERMEDIATE_LAYERS:
                normed = self.norm(tokens)[:, 1:]
                feature_map = normed.permute(0, 2, 1).reshape(
                    tokens.shape[0], _EMBED_DIM, patch_h, patch_w
                )
                features.append(feature_map)

        return features


class _ResidualConvUnit(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(_FEATURES, _FEATURES, kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(_FEATURES, _FEATURES, kernel_size=3, padding=1, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        out = self.conv1(F.relu(x))
        out = self.conv2(F.relu(out))

        return out + x


class _FeatureFusionBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.out_conv = nn.Conv2d(_FEATURES, _FEATURES, kernel_size=1, bias=True)
        self.resConfUnit1 = _ResidualConvUnit()
        self.resConfUnit2 = _ResidualConvUnit()

    def forward(
        self, x: Tensor, residual: Tensor | None = None, size: tuple[int, int] | None = None
    ) -> Tensor:
        output = x

        if residual is not None:
            output = output + self.resConfUnit1(residual)

        output = self.resConfUnit2(output)

        if size is None:
            output = F.interpolate(output, scale_factor=2, mode="bilinear", align_corners=True)
        else:
            output = F.interpolate(output, size=size, mode="bilinear", align_corners=True)

        return self.out_conv(output)


class _Scratch(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer1_rn = nn.Conv2d(_OUT_CHANNELS[0], _FEATURES, 3, padding=1, bias=False)
        self.layer2_rn = nn.Conv2d(_OUT_CHANNELS[1], _FEATURES, 3, padding=1, bias=False)
        self.layer3_rn = nn.Conv2d(_OUT_CHANNELS[2], _FEATURES, 3, padding=1, bias=False)
        self.layer4_rn = nn.Conv2d(_OUT_CHANNELS[3], _FEATURES, 3, padding=1, bias=False)
        self.refinenet1 = _FeatureFusionBlock()
        self.refinenet2 = _FeatureFusionBlock()
        self.refinenet3 = _FeatureFusionBlock()
        self.refinenet4 = _FeatureFusionBlock()
        self.output_conv1 = nn.Conv2d(_FEATURES, _FEATURES // 2, kernel_size=3, padding=1)
        self.output_conv2 = nn.Sequential(
            nn.Conv2d(_FEATURES // 2, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid(),
        )


class _DPTHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projects = nn.ModuleList(
            nn.Conv2d(_EMBED_DIM, out_channels, kernel_size=1) for out_channels in _OUT_CHANNELS
        )
        self.resize_layers = nn.ModuleList(
            (
                nn.ConvTranspose2d(_OUT_CHANNELS[0], _OUT_CHANNELS[0], kernel_size=4, stride=4),
                nn.ConvTranspose2d(_OUT_CHANNELS[1], _OUT_CHANNELS[1], kernel_size=2, stride=2),
                nn.Identity(),
                nn.Conv2d(_OUT_CHANNELS[3], _OUT_CHANNELS[3], kernel_size=3, stride=2, padding=1),
            )
        )
        self.scratch = _Scratch()

    def forward(self, features: list[Tensor], patch_h: int, patch_w: int) -> Tensor:
        layers = []

        for index, feature_map in enumerate(features):
            projected = self.projects[index](feature_map)
            layers.append(self.resize_layers[index](projected))

        layer_1, layer_2, layer_3, layer_4 = layers
        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)
        path_4 = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        path_3 = self.scratch.refinenet3(path_4, layer_3_rn, size=layer_2_rn.shape[2:])
        path_2 = self.scratch.refinenet2(path_3, layer_2_rn, size=layer_1_rn.shape[2:])
        path_1 = self.scratch.refinenet1(path_2, layer_1_rn)
        out = self.scratch.output_conv1(path_1)
        out = F.interpolate(
            out,
            size=(patch_h * _PATCH_SIZE, patch_w * _PATCH_SIZE),
            mode="bilinear",
            align_corners=True,
        )

        return self.scratch.output_conv2(out)


class DepthAnythingV2MetricSmall(nn.Module):
    """Depth Anything V2 Metric Hypersim Small, returning metric depth in meters."""

    def __init__(self) -> None:
        super().__init__()
        self.pretrained = _DinoVisionTransformer()
        self.depth_head = _DPTHead()

    def forward(self, x: Tensor) -> Tensor:
        patch_h, patch_w = x.shape[-2] // _PATCH_SIZE, x.shape[-1] // _PATCH_SIZE
        features = self.pretrained.intermediate_features(x)
        depth = self.depth_head(features, patch_h, patch_w) * _MAX_DEPTH_M

        return depth.squeeze(1)


class MetricDepthEstimator:
    """Lazy metric-depth predictor with optional float16 `.npy` caching."""

    def __init__(
        self,
        weights_path: Path = DEFAULT_DEPTH_WEIGHTS,
        device: str = "cuda",
        cache_dir: Path | None = DEFAULT_DEPTH_CACHE_DIR,
        input_size: int = 518,
    ) -> None:
        if input_size <= 0:
            raise ValueError(f"input_size must be positive, got {input_size}")

        self.weights_path = Path(weights_path)
        self.device = torch.device(device)
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.input_size = input_size
        self._model: DepthAnythingV2MetricSmall | None = None

    def _load_model(self) -> DepthAnythingV2MetricSmall:
        if self._model is not None:
            return self._model
        if not self.weights_path.is_file():
            raise FileNotFoundError(f"depth weights not found: {self.weights_path}")

        state_dict: dict[str, Tensor] = torch.load(
            self.weights_path,
            map_location="cpu",
            weights_only=True,
        )
        model = DepthAnythingV2MetricSmall()
        model.load_state_dict(state_dict, strict=True)
        model.requires_grad_(False)
        model = model.to(self.device).eval()
        self._model = model

        return model

    def _cache_path(self, cache_key: str) -> Path:
        if not cache_key or cache_key in {".", ".."} or Path(cache_key).name != cache_key:
            raise ValueError(f"cache_key must be a plain file-name stem, got {cache_key!r}")
        if self.cache_dir is None:
            raise ValueError("cache_key was provided but cache_dir is None")

        return self.cache_dir / f"{cache_key}.npy"

    def _resize_input(self, rgb_u8: np.ndarray) -> np.ndarray:
        height, width = rgb_u8.shape[:2]
        scale = max(self.input_size / height, self.input_size / width)

        def constrain_to_multiple(value: float) -> int:
            resized = int(np.round(value / _PATCH_SIZE) * _PATCH_SIZE)

            if resized < self.input_size:
                resized = int(np.ceil(value / _PATCH_SIZE) * _PATCH_SIZE)

            return resized

        resized_h = constrain_to_multiple(scale * height)
        resized_w = constrain_to_multiple(scale * width)
        image = rgb_u8.astype(np.float32) / 255.0

        return cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_CUBIC)

    def _preprocess(self, rgb_u8: np.ndarray) -> Tensor:
        resized = self._resize_input(rgb_u8)
        normalized = (resized - _IMAGENET_MEAN) / _IMAGENET_STD
        chw = np.ascontiguousarray(normalized.transpose(2, 0, 1), dtype=np.float32)

        return torch.from_numpy(chw).unsqueeze(0).to(self.device)

    def predict_depth_m(self, rgb_u8: np.ndarray, *, cache_key: str | None = None) -> np.ndarray:
        """Predict an `(H, W)` float32 metric-depth map in meters for an RGB uint8 image."""
        if not isinstance(rgb_u8, np.ndarray) or rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
            raise ValueError("rgb_u8 must be an ndarray of shape (height, width, 3)")
        if rgb_u8.dtype != np.uint8:
            raise ValueError(f"rgb_u8 must have dtype uint8, got {rgb_u8.dtype}")
        if rgb_u8.shape[0] == 0 or rgb_u8.shape[1] == 0:
            raise ValueError("rgb_u8 height and width must be nonzero")

        height, width = rgb_u8.shape[:2]
        cache_path = self._cache_path(cache_key) if cache_key is not None else None

        if cache_path is not None and cache_path.is_file():
            cached = np.load(cache_path)
            if cached.shape == (height, width):
                return cached.astype(np.float32)

        model = self._load_model()
        image = self._preprocess(rgb_u8)

        with torch.inference_mode():
            depth = model(image)
            depth = F.interpolate(
                depth[:, None],
                size=(height, width),
                mode="bilinear",
                align_corners=True,
            )[0, 0]

        depth_np = depth.detach().float().cpu().numpy().astype(np.float32, copy=False)

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, depth_np.astype(np.float16))

        return depth_np

    def close(self) -> None:
        """Release the model and any cached GPU memory it owned."""
        self._model = None

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
