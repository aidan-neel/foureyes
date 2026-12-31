"""Shared fakes for the web tests: a scripted detector backend and tiny images."""

from pathlib import Path

import torch
from PIL import Image

from yolo_patch_forge.models.yolo_adapter import Detection
from yolo_patch_forge.web.photoreal_tester import Scene

TARGET = (10.0, 10.0, 40.0, 50.0)
BANNER = (20.0, 20.0, 40.0, 40.0)
VALID = (0, 8, 64, 56)


def det(box: tuple[float, float, float, float], conf: float, cls: int = 0) -> Detection:
    x1, y1, x2, y2 = box
    return Detection(x1=x1, y1=y1, x2=x2, y2=y2, confidence=conf, class_id=cls, class_name="person")


class FakeBackend:
    """Records what the engine asks for and returns scripted detections per model."""

    def __init__(self):
        self.loaded = False
        self.device = "cuda"
        self.oom_on: set[str] = set()
        self.composed: list[tuple[object, object, str]] = []
        self.unloads = 0
        self.capped = False
        self.detections = {
            "yolo11n.pt": [[det(TARGET, 0.9), det(BANNER, 0.3, cls=2)], []],
            "yolov8n.pt": [[det(TARGET, 0.9)], [det(TARGET, 0.5)]],
            "yolo11m.pt": [[], [det(BANNER, 0.7)]],
        }

    def unload(self):
        self.unloads += 1
        was_loaded, self.loaded = self.loaded, False
        return was_loaded

    def pick_device(self):
        self.capped = True
        return self.device

    def release_budget(self):
        self.capped = False

    def compose(self, patch, photo, device, deadline):
        if device in self.oom_on:
            raise torch.OutOfMemoryError("CUDA out of memory")
        self.composed.append((patch, photo, device))
        fni = patch.objective == "fni"
        return Scene(
            frames=torch.full((2, 3, 64, 64), 0.5),
            valid_rect=VALID,
            target_box=TARGET if fni else None,
            patch_box=None if fni else BANNER,
            drape_id="torso_00" if fni else "hang2_00",
        )

    def detect(self, model, frames, conf_threshold, device):
        self.loaded = True
        return self.detections[model]


def png(path: Path, size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (120, 80, 40)).save(path)
