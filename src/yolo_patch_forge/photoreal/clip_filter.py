"""Pure-PyTorch CLIP ViT-L/14 scorer and real printed-shirt torso crop miner (zero network)."""

from __future__ import annotations

import json
import re
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from pydantic import BaseModel, ConfigDict

from yolo_patch_forge.photoreal.photo_analysis import (
    compute_torso_patch_quad,
    photo_color_and_shirt_luma,
)

HF_CACHE_ROOT = Path.home() / ".cache" / "huggingface" / "hub"
CLIP_SNAPSHOT_GLOB = "models--openai--clip-vit-large-patch14/snapshots/*"
_CONTEXT, _SOT, _EOT = 77, 49406, 49407
_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
_NP_DTYPES = {"F32": np.float32, "F16": np.float16, "I64": np.int64}
_PRETOKENIZE = re.compile(
    r"<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[^\W\d_]+|\d|[^\s\w]+"
)
_PROMPTS = """a close-up of a graphic t-shirt with a printed image or logo on the chest
a person wearing a printed graphic t-shirt with colorful artwork on the front
a shirt with a large printed graphic design on the fabric
a person wearing a plain solid color t-shirt with no print or logo
a blank plain cotton shirt with no graphic or text
a striped or plaid button-down shirt with no printed graphic""".splitlines()
Box4 = tuple[float, float, float, float]
Window = tuple[int, int, int, int]


def load_safetensors_pure(path: Path) -> dict[str, torch.Tensor]:
    """Read a `.safetensors` checkpoint into torch tensors without the `safetensors` package."""
    blob = Path(path).read_bytes()
    header_len = int.from_bytes(blob[:8], "little")
    header = json.loads(blob[8 : 8 + header_len])
    base, tensors = 8 + header_len, {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        raw = blob[base + start : base + end]
        if info["dtype"] == "BF16":
            bits = np.frombuffer(raw, np.uint16).copy()
            tensors[name] = torch.from_numpy(bits).view(torch.bfloat16).reshape(info["shape"])
        else:
            array = np.frombuffer(raw, _NP_DTYPES[info["dtype"]]).copy()
            tensors[name] = torch.from_numpy(array).reshape(info["shape"])
    return tensors


def _bytes_to_unicode() -> dict[int, str]:
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    extras = [byte for byte in range(256) if byte not in printable]
    codepoints = printable + [256 + index for index in range(len(extras))]
    return dict(zip(printable + extras, map(chr, codepoints), strict=True))


class _ClipTokenizer:
    """OpenAI CLIP byte-level BPE tokenizer: lowercase, whitespace-split, no prefix space."""

    def __init__(self, vocab: dict[str, int], merges: Sequence[str]) -> None:
        self._vocab, self._byte_encoder = vocab, _bytes_to_unicode()
        self._ranks = {tuple(line.split()): rank for rank, line in enumerate(merges) if line}

    def _bpe(self, token: str) -> tuple[str, ...]:
        word = (*token[:-1], token[-1] + "</w>")
        while len(word) > 1:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            pair = min(pairs, key=lambda item: self._ranks.get(item, np.inf))
            if pair not in self._ranks:
                break
            word = tuple(" ".join(word).replace(f"{pair[0]} {pair[1]}", "".join(pair)).split())
        return word

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for match in _PRETOKENIZE.findall(re.sub(r"\s+", " ", text).strip().lower()):
            token = "".join(self._byte_encoder[byte] for byte in match.encode("utf-8"))
            ids.extend(self._vocab[piece] for piece in self._bpe(token))
        return ids

    def context(self, texts: Sequence[str]) -> torch.Tensor:
        rows = [self.encode(text)[: _CONTEXT - 2] for text in texts]
        rows = [row + [_EOT] * (_CONTEXT - 1 - len(row)) for row in rows]
        return torch.tensor([[_SOT, *row] for row in rows], dtype=torch.long)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int, *, causal: bool) -> None:
        super().__init__()
        self.heads, self.causal = heads, causal
        self.k_proj, self.v_proj = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.q_proj, self.out_proj = nn.Linear(dim, dim), nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        view = (*x.shape[:2], self.heads, -1)
        query, key, value = (
            proj(x).view(view).transpose(1, 2) for proj in (self.q_proj, self.k_proj, self.v_proj)
        )
        pooled = F.scaled_dot_product_attention(query, key, value, is_causal=self.causal)
        return self.out_proj(pooled.transpose(1, 2).reshape(*x.shape[:2], -1))


class _Mlp(nn.Module):
    def __init__(self, dim: int, intermediate: int) -> None:
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, intermediate), nn.Linear(intermediate, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.fc1(x)
        return self.fc2(hidden * torch.sigmoid(1.702 * hidden))


class _EncoderLayer(nn.Module):
    def __init__(self, dim: int, heads: int, intermediate: int, *, causal: bool) -> None:
        super().__init__()
        self.layer_norm1, self.layer_norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.self_attn = _Attention(dim, heads, causal=causal)
        self.mlp = _Mlp(dim, intermediate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x))
        return x + self.mlp(self.layer_norm2(x))


class _Encoder(nn.Module):
    def __init__(self, dim: int, heads: int, mid: int, depth: int, causal: bool) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            _EncoderLayer(dim, heads, mid, causal=causal) for _ in range(depth)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class _VisionEmbeddings(nn.Module):
    position_ids: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.class_embedding = nn.Parameter(torch.zeros(1024))
        self.patch_embedding = nn.Conv2d(3, 1024, 14, 14, bias=False)
        self.position_embedding = nn.Embedding(257, 1024)
        self.register_buffer("position_ids", torch.arange(257)[None])

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        patches = self.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        class_token = self.class_embedding.expand(patches.shape[0], 1, -1)
        return torch.cat((class_token, patches), 1) + self.position_embedding(self.position_ids)


class _TextEmbeddings(nn.Module):
    position_ids: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(49408, 768)
        self.position_embedding = nn.Embedding(_CONTEXT, 768)
        self.register_buffer("position_ids", torch.arange(_CONTEXT)[None])

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.token_embedding(input_ids) + self.position_embedding(self.position_ids)


class _VisionTower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embeddings = _VisionEmbeddings()
        self.pre_layrnorm = nn.LayerNorm(1024)
        self.encoder = _Encoder(1024, 16, 4096, 24, causal=False)
        self.post_layernorm = nn.LayerNorm(1024)


class _TextTower(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embeddings = _TextEmbeddings()
        self.encoder = _Encoder(768, 12, 3072, 12, causal=True)
        self.final_layer_norm = nn.LayerNorm(768)


class _ClipModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.vision_model = _VisionTower()
        self.text_model = _TextTower()
        self.visual_projection = nn.Linear(1024, 768, bias=False)
        self.text_projection = nn.Linear(768, 768, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(0.0))


def _resolve_snapshot(snapshot_dir: Path | None) -> Path | None:
    root = Path(snapshot_dir) if snapshot_dir else HF_CACHE_ROOT
    found = [root] if snapshot_dir else sorted(root.glob(CLIP_SNAPSHOT_GLOB))
    return next((p for p in reversed(found) if (p / "model.safetensors").is_file()), None)


class PureClipScorer:
    """CLIP ViT-L/14 encoder loaded from a local snapshot with `strict=True` weight loading."""

    def __init__(self, snapshot_dir: Path | None = None, *, device: str = "cuda") -> None:
        snapshot = _resolve_snapshot(snapshot_dir)
        if snapshot is None:
            raise FileNotFoundError(f"no cached CLIP snapshot under {CLIP_SNAPSHOT_GLOB}")
        gpu = device.startswith("cuda") and torch.cuda.is_available()
        self.device = torch.device(device if gpu or device == "cpu" else "cpu")
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        weights = load_safetensors_pure(snapshot / "model.safetensors")
        self.model = _ClipModel()
        self.model.load_state_dict(weights, strict=True)
        del weights
        self.model = self.model.to(dtype=self.dtype).to(self.device).eval()
        merges = (snapshot / "merges.txt").read_text(encoding="utf-8").splitlines()
        vocab = json.loads((snapshot / "vocab.json").read_text(encoding="utf-8"))
        self.tokenizer = _ClipTokenizer(vocab, [line for line in merges if line[0:1] != "#"])

    def encode_texts(self, prompts: Sequence[str]) -> torch.Tensor:
        """Return L2-normalized `(P, 768)` embeddings for `prompts`."""
        ids = self.tokenizer.context(prompts).to(self.device)
        tower = self.model.text_model
        with torch.inference_mode():
            hidden = tower.final_layer_norm(tower.encoder(tower.embeddings(ids)))
            rows = torch.arange(hidden.shape[0], device=hidden.device)
            features = self.model.text_projection(hidden[rows, ids.argmax(dim=-1)])
        return F.normalize(features.float(), dim=-1)

    def encode_images(self, crops_rgb_u8: Sequence[np.ndarray], batch_size: int = 16):
        """Return L2-normalized `(N, 768)` embeddings for RGB uint8 crops."""
        tower, chunks = self.model.vision_model, []
        with torch.inference_mode():
            for start in range(0, len(crops_rgb_u8), batch_size):
                crops = crops_rgb_u8[start : start + batch_size]
                square = [cv2.resize(c, (224, 224), interpolation=cv2.INTER_CUBIC) for c in crops]
                scaled = np.stack(square).astype(np.float32) / 255.0
                pixels = ((scaled - _CLIP_MEAN) / _CLIP_STD).transpose(0, 3, 1, 2)
                batch = torch.from_numpy(pixels).to(self.device, self.dtype)
                hidden = tower.encoder(tower.pre_layrnorm(tower.embeddings(batch)))
                chunks.append(self.model.visual_projection(tower.post_layernorm(hidden)[:, 0]))
        if not chunks:
            return torch.zeros((0, 768), device=self.device, dtype=torch.float32)
        return F.normalize(torch.cat(chunks).float(), dim=-1)

    def score_graphic_tee(self, crops_rgb_u8: Sequence[np.ndarray], batch_size: int = 16):
        """Return `p_graphic` in `[0, 1]` per crop from a positive/negative prompt ensemble."""
        images = self.encode_images(crops_rgb_u8, batch_size)
        scale = self.model.logit_scale.detach().exp().item()
        logits = scale * images @ self.encode_texts(_PROMPTS).T
        pair = torch.stack((logits[:, :3].mean(1), logits[:, 3:].mean(1)), 1)
        return F.softmax(pair, dim=1)[:, 0].cpu().numpy().astype(np.float32)


class PrintedShirtRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    image_id: int
    file_name: str
    crop_path: str
    clip_score: float
    texture_score: float
    combined_score: float
    torso_box_xyxy: Box4


class _Candidate(NamedTuple):
    image_id: int
    file_name: str
    window: Window
    torso_box: Box4
    texture_score: float


def _load_rgb(path: Path, window: Window | None = None) -> np.ndarray:
    with Image.open(path) as image:
        rgb_u8 = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return rgb_u8[window[1] : window[3], window[0] : window[2]] if window else rgb_u8


def _realism_square_window(box: Box4, width: int, height: int, expand: float = 0.30) -> Window:
    x1, y1, x2, y2 = box
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    side = min(max(x2 - x1, y2 - y1) * (1.0 + expand), float(width), float(height))
    x0 = round(max(0.0, min(cx - 0.5 * side, width - side)))
    y0 = round(max(0.0, min(cy - 0.5 * side, height - side)))
    return x0, y0, x0 + round(side), y0 + round(side)


def _texture_score(crop_rgb_u8: np.ndarray) -> float:
    margin = max(1, min(crop_rgb_u8.shape[:2]) // 10)
    roi = crop_rgb_u8[margin:-margin, margin:-margin]
    chroma = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)[..., 1].astype(np.float32)
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    chroma_term = 1.0 - np.exp(-(float(chroma.mean()) + float(chroma.std())) / 40.0)
    edge_mean = float(np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3)).mean())
    return float(np.clip(0.55 * chroma_term + 0.45 * (1.0 - np.exp(-edge_mean / 0.18)), 0, 1))


def _largest_upright_quad(
    anns: Sequence[dict[str, Any]], width: int, height: int
) -> np.ndarray | None:
    best: tuple[float, np.ndarray] | None = None
    for ann in anns:
        keypoints = np.asarray(ann["keypoints"], dtype=np.float32).reshape(17, 3)
        crowd = ann.get("iscrowd", 0) or not isinstance(ann.get("segmentation"), list)
        shown = min(float(keypoints[i, 2]) for i in (5, 6, 11, 12)) >= 2.0
        if crowd or not shown or float(ann["bbox"][3]) / float(height) < 0.30:
            continue
        area = float(ann["bbox"][2]) * float(ann["bbox"][3])
        if best is None or area > best[0]:
            best = (area, compute_torso_patch_quad(keypoints, width, height, width_frac=1.12))
    return None if best is None else best[1]


def _candidate_rows(coco_dir: Path, excluded_image_ids: set[int]) -> list[_Candidate]:
    with zipfile.ZipFile(coco_dir / "annotations_trainval2017.zip") as archive:
        doc = json.loads(archive.read("annotations/person_keypoints_val2017.json"))
    images = {int(image["id"]): image for image in doc["images"]}
    grouped: dict[int, list[dict[str, Any]]] = {}
    for ann in doc["annotations"]:
        grouped.setdefault(int(ann["image_id"]), []).append(ann)

    rows: list[_Candidate] = []
    for image_id, anns in sorted(grouped.items()):
        image = images.get(image_id)
        if image is None or image_id in excluded_image_ids:
            continue
        width, height = int(image["width"]), int(image["height"])
        path = coco_dir / "images" / str(image["file_name"])
        quad = _largest_upright_quad(anns, width, height) if path.is_file() else None
        if quad is None or min(width, height) < 300:
            continue
        low, high = quad.min(axis=0), quad.max(axis=0)
        box = (float(low[0]), float(low[1]), float(high[0]), float(high[1]))
        window = _realism_square_window(box, width, height)
        rgb_u8 = _load_rgb(path)
        if window[2] - window[0] < 48 or photo_color_and_shirt_luma(rgb_u8, quad)[0] < 4.0:
            continue
        texture = _texture_score(rgb_u8[window[1] : window[3], window[0] : window[2]])
        rows.append(_Candidate(image_id, str(image["file_name"]), window, box, texture))
    return rows


def mine_real_printed_shirts(
    coco_dir: Path,
    excluded_image_ids: set[int],
    out_dir: Path,
    *,
    target_count: int = 128,
    device: str = "cuda",
    use_clip: bool = True,
) -> list[PrintedShirtRecord]:
    """Mine, score, and save real printed-shirt torso crops from unused COCO val2017 images.

    Crops reuse `realism_eval`'s `expand=0.30` square window so real and composited shirts share one
    framing; `use_clip=False` ranks by texture only and never reads the HuggingFace cache.
    """
    if target_count < 1:
        raise ValueError("target_count must be >= 1")
    rows = _candidate_rows(coco_dir, excluded_image_ids)
    ranked = sorted(rows, key=lambda row: (-row.texture_score, row.image_id))
    if not ranked:
        raise RuntimeError(f"no qualifying torso crops found under {coco_dir}")
    used_clip = use_clip and _resolve_snapshot(None) is not None
    clip_scores: dict[int, float] = {}
    if used_clip:
        shortlist = ranked[:450]
        crops = [_load_rgb(coco_dir / "images" / row.file_name, row.window) for row in shortlist]
        probs = PureClipScorer(device=device).score_graphic_tee(crops)
        clip_scores = {row.image_id: float(p) for row, p in zip(shortlist, probs, strict=True)}

    def _combined(row: _Candidate) -> float:
        if not used_clip:
            return row.texture_score
        return 0.75 * clip_scores.get(row.image_id, 0.0) + 0.25 * row.texture_score

    confident = [row for row in ranked if clip_scores.get(row.image_id, 0.0) >= 0.55]
    pool = confident if used_clip and len(confident) >= target_count else ranked
    chosen = sorted(pool, key=lambda row: (-_combined(row), row.image_id))[:target_count]

    (out_dir / "crops").mkdir(parents=True, exist_ok=True)
    records: list[PrintedShirtRecord] = []
    for row in chosen:
        relative = Path("crops") / f"{row.image_id:012d}.png"
        crop = _load_rgb(coco_dir / "images" / row.file_name, row.window)
        Image.fromarray(crop).save(out_dir / relative)
        x1, y1, x2, y2 = row.torso_box
        records.append(
            PrintedShirtRecord(
                image_id=row.image_id,
                file_name=row.file_name,
                crop_path=relative.as_posix(),
                clip_score=round(clip_scores.get(row.image_id, 0.0), 4),
                texture_score=round(row.texture_score, 4),
                combined_score=round(_combined(row), 4),
                torso_box_xyxy=(round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)),
            )
        )

    manifest: dict[str, Any] = {"coco_dir": str(coco_dir), "target_count": target_count}
    manifest |= {"used_clip": used_clip, "count": len(records)}
    manifest["records"] = [record.model_dump() for record in records]
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return records


def load_printed_shirt_manifest(manifest_path: Path) -> list[PrintedShirtRecord]:
    """Load a mined manifest, resolving relative `crop_path` values against its directory."""
    path = Path(manifest_path)
    records: list[PrintedShirtRecord] = []
    for row in json.loads(path.read_text(encoding="utf-8"))["records"]:
        record = PrintedShirtRecord.model_validate(row)
        crop = Path(record.crop_path)
        if not crop.is_absolute():
            record = record.model_copy(update={"crop_path": str(path.parent / crop)})
        records.append(record)
    return records
