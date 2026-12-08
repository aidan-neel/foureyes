"""Frozen Ultralytics YOLO detectors exposed as differentiable functions of the input image."""

from __future__ import annotations

from pathlib import Path

import torch
from pydantic import BaseModel
from torch import nn
from torchvision.ops import batched_nms
from ultralytics import YOLO

_STRIDE = 32


class Detection(BaseModel):
    """One post-NMS detection in input-image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str


class DifferentiableYOLO:
    """A frozen YOLO detector whose raw outputs carry gradients back to the images."""

    def __init__(
        self,
        model_name: str = "yolo11n.pt",
        weights_dir: Path | None = None,
        device: str = "cuda",
    ) -> None:
        source = model_name
        if weights_dir is not None:
            weights_path = weights_dir / model_name
            if not weights_path.is_file():
                raise FileNotFoundError(
                    f"YOLO weights not found at {weights_path}; place {model_name} in {weights_dir}"
                )
            source = str(weights_path)

        yolo = YOLO(source)
        net = yolo.model
        if not isinstance(net, nn.Module):
            raise TypeError(f"{source} did not load as a PyTorch module; use a .pt checkpoint")

        self.model_name = model_name
        self.device = device
        self.class_names: dict[int, str] = dict(yolo.names)
        self.net = net.float().to(device).eval()
        self.net.requires_grad_(False)

    def forward_raw(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(boxes_xyxy (B, N, 4), class_probs (B, N, C))` before NMS.

        `images` is `(B, 3, H, W)` float32 in `[0, 1]` on the model's device.
        """
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"images must be (B, 3, H, W), got {tuple(images.shape)}")
        if images.shape[2] % _STRIDE or images.shape[3] % _STRIDE:
            raise ValueError(
                f"image height and width must be multiples of {_STRIDE}, "
                f"got {tuple(images.shape[2:])}"
            )

        output = self.net(images)
        preds = output[0] if isinstance(output, tuple | list) else output

        expected_channels = 4 + len(self.class_names)
        if preds.ndim != 3 or preds.shape[1] != expected_channels:
            raise ValueError(
                f"{self.model_name} returned shape {tuple(preds.shape)}, expected "
                f"(B, {expected_channels}, N); use a non-end2end detection model"
            )

        preds = preds.transpose(1, 2)
        center, size = preds[..., 0:2], preds[..., 2:4]
        boxes_xyxy = torch.cat((center - size / 2, center + size / 2), dim=-1)

        return boxes_xyxy, preds[..., 4:]

    def predict_nms(
        self,
        images: torch.Tensor,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> list[list[Detection]]:
        """Detect objects per image with class-aware NMS, sorted by descending confidence."""
        with torch.no_grad():
            boxes, probs = self.forward_raw(images)
            return [
                self._suppress(image_boxes, image_probs, conf_threshold, iou_threshold)
                for image_boxes, image_probs in zip(boxes, probs, strict=True)
            ]

    def _suppress(
        self,
        boxes: torch.Tensor,
        probs: torch.Tensor,
        conf_threshold: float,
        iou_threshold: float,
    ) -> list[Detection]:
        scores, class_ids = probs.max(dim=-1)
        confident = scores >= conf_threshold
        boxes, scores, class_ids = boxes[confident], scores[confident], class_ids[confident]
        keep = batched_nms(boxes, scores, class_ids, iou_threshold)

        return [
            Detection(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                confidence=score,
                class_id=class_id,
                class_name=self.class_names[class_id],
            )
            for (x1, y1, x2, y2), score, class_id in zip(
                boxes[keep].tolist(),
                scores[keep].tolist(),
                class_ids[keep].tolist(),
                strict=True,
            )
        ]


class YOLOEnsemble:
    """Several frozen detectors evaluated on the same image batch."""

    def __init__(
        self,
        model_names: list[str],
        weights_dir: Path | None = None,
        device: str = "cuda",
    ) -> None:
        if not model_names:
            raise ValueError("model_names must contain at least one YOLO model name")

        self.models: list[DifferentiableYOLO] = [
            DifferentiableYOLO(name, weights_dir=weights_dir, device=device) for name in model_names
        ]

    def forward_all(self, images: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return `forward_raw` outputs in the order the models were given."""
        return [model.forward_raw(images) for model in self.models]

    def predict_nms_all(
        self,
        images: torch.Tensor,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ) -> dict[str, list[list[Detection]]]:
        """Return `predict_nms` outputs keyed by model name."""
        return {
            model.model_name: model.predict_nms(images, conf_threshold, iou_threshold)
            for model in self.models
        }
