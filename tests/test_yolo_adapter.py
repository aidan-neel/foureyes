from pathlib import Path

import pytest
import torch
from ultralytics.utils import ASSETS

from yolo_patch_forge.data.datasets import load_image_tensor
from yolo_patch_forge.models import Detection, DifferentiableYOLO, YOLOEnsemble

WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "weights"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def detector() -> DifferentiableYOLO:
    return DifferentiableYOLO("yolo11n.pt", weights_dir=WEIGHTS_DIR, device=DEVICE)


@pytest.fixture(scope="module")
def street_image() -> torch.Tensor:
    return load_image_tensor(ASSETS / "bus.jpg", device=DEVICE)[0]


def test_parameters_are_frozen_in_eval_mode(detector: DifferentiableYOLO) -> None:
    assert not detector.net.training
    assert not any(parameter.requires_grad for parameter in detector.net.parameters())
    assert detector.class_names[0] == "person"


def test_forward_raw_returns_boxes_and_probabilities(detector: DifferentiableYOLO) -> None:
    boxes, probs = detector.forward_raw(torch.rand(1, 3, 640, 640, device=DEVICE))

    assert boxes.shape == (1, 8400, 4)
    assert probs.shape == (1, 8400, 80)
    assert bool((boxes[..., 2:] >= boxes[..., :2]).all())
    assert float(probs.min()) >= 0.0
    assert float(probs.max()) <= 1.0


def test_forward_raw_propagates_gradients_into_images_after_no_grad_inference(
    detector: DifferentiableYOLO,
) -> None:
    images = torch.rand(1, 3, 640, 640, device=DEVICE, requires_grad=True)
    detector.predict_nms(images)

    boxes, probs = detector.forward_raw(images)
    (probs[..., 0].sum() + boxes.mean()).backward()

    assert images.grad is not None
    assert bool(torch.isfinite(images.grad).all())
    assert float(images.grad.abs().sum()) > 0.0


@pytest.mark.parametrize("shape", [(3, 640, 640), (1, 1, 640, 640), (1, 3, 630, 640)])
def test_forward_raw_rejects_unsupported_shapes(
    detector: DifferentiableYOLO, shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="must be"):
        detector.forward_raw(torch.zeros(shape, device=DEVICE))


def test_predict_nms_returns_sorted_detections_per_image(
    detector: DifferentiableYOLO, street_image: torch.Tensor
) -> None:
    batch = torch.cat((street_image, torch.zeros_like(street_image)))

    street, blank = detector.predict_nms(batch)

    assert blank == []
    assert all(isinstance(detection, Detection) for detection in street)
    assert {"person", "bus"} <= {detection.class_name for detection in street}
    confidences = [detection.confidence for detection in street]
    assert confidences == sorted(confidences, reverse=True)
    assert min(confidences) >= 0.25


def test_missing_weights_raise_without_downloading(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="YOLO weights not found"):
        DifferentiableYOLO("yolo11n.pt", weights_dir=tmp_path, device="cpu")


def test_ensemble_runs_every_model(street_image: torch.Tensor) -> None:
    names = ["yolo11n.pt", "yolov8n.pt"]
    ensemble = YOLOEnsemble(names, weights_dir=WEIGHTS_DIR, device=DEVICE)

    outputs = ensemble.forward_all(street_image)
    detections = ensemble.predict_nms_all(street_image)

    assert [model.model_name for model in ensemble.models] == names
    assert [(boxes.shape, probs.shape) for boxes, probs in outputs] == [
        ((1, 8400, 4), (1, 8400, 80))
    ] * 2
    assert list(detections) == names
    assert all(per_image[0] for per_image in detections.values())
