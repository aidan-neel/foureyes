"""Train the reconstruction signal on clean and seen benign train images only."""

import argparse
import json
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from yolo_patch_forge.defense.detectors.v3_recon_ae import (
    AE_CHECKPOINT,
    CleanReconAE,
    ReconAEExtractor,
    mask_blocks,
    raw_residual,
    reconstruction_loss,
    residual_magnitudes,
)
from yolo_patch_forge.defense.metrics import auroc
from yolo_patch_forge.defense.v3_schema import (
    V3_CACHE_DIR,
    V3SampleRecord,
    load_v3_sample,
    read_v3_fit_index,
)


class Frames(Dataset):
    def __init__(self, records: list[V3SampleRecord], cache: Path) -> None:
        self.records = records
        self.cache = cache

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Tensor:
        image = load_v3_sample(self.records[index], self.cache).image

        return torch.from_numpy(image).permute(2, 0, 1)


def clean_train(cache: Path) -> Frames:
    records = [r for r in read_v3_fit_index("train", cache) if r.label == 0]
    if not records or any(
        r.suite != "train" or r.kind == "patch" or r.is_unseen_benign or r.patch_key
        for r in records
    ):
        raise ValueError("rebuild train with clean frames and seen benign prints only")

    assert not any(r.label == 1 for r in records)

    return Frames(records, cache)


def _batch(batch: Tensor, device: torch.device) -> Tensor:
    return batch.to(device, memory_format=torch.channels_last).float() / 255


@torch.no_grad()
def _calibrate(model: CleanReconAE, train: DataLoader, device: torch.device) -> None:
    model.eval()
    samples = []

    for batch in train:
        images = _batch(batch, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            errors = residual_magnitudes(images, model(images))

        samples.append(raw_residual(errors)[:, :, ::8, ::8].flatten())
        if len(samples) * len(batch) >= 512:
            break

    model.residual_scale.copy_(torch.quantile(torch.cat(samples), 0.99).clamp_min(1e-4))


def _validate(model: CleanReconAE, val: Frames, loader: DataLoader, device: torch.device) -> dict:
    extractor = ReconAEExtractor(model=model)
    scores = [extractor.ae_anomaly_score(_batch(batch, device)).cpu() for batch in loader]
    pairs = list(zip(val.records, torch.cat(scores).tolist(), strict=True))
    results = {}

    for domain in ["pooled", *sorted({r.domain for r in val.records if r.label})]:
        rows = [(r.label, s) for r, s in pairs if domain == "pooled" or r.domain == domain]
        if all(label for label, _ in rows):
            rows.extend((0, s) for r, s in pairs if r.domain == "clean_coco" and not r.label)

        results[domain] = auroc([s for _, s in rows], [label for label, _ in rows])

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=V3_CACHE_DIR)
    parser.add_argument("--output", type=Path, default=AE_CHECKPOINT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("use positive epochs and batch size, and nonnegative worker count")

    torch.manual_seed(7)
    device = torch.device(args.device)
    train = clean_train(args.cache_dir)
    val = Frames(read_v3_fit_index("val", args.cache_dir), args.cache_dir)
    if any(r.suite != "val" for r in val.records) or {r.label for r in val.records} != {0, 1}:
        parser.error("val needs both classes and only validation records")

    loader = DataLoader(train, args.batch_size, shuffle=True, num_workers=args.num_workers)
    validation = DataLoader(val, args.batch_size, num_workers=args.num_workers)
    model = CleanReconAE().to(device)
    torch.nn.utils.convert_conv2d_weight_memory_format(model, torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train().requires_grad_(True)
        total = torch.zeros((), device=device)

        for step, batch in enumerate(loader):
            images = _batch(batch, device)
            corrupted = mask_blocks(images, block=16 if step % 2 else 32)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                reconstruction = model(corrupted)

            loss = reconstruction_loss(reconstruction, images)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)

        _calibrate(model, loader, device)
        scores = _validate(model, val, validation, device)
        metrics = {"epoch": epoch, "loss": total.item() / len(train), "val_auroc": scores}
        print(json.dumps(metrics, allow_nan=False), flush=True)

        if scores["pooled"] > best:
            best = scores["pooled"]
            torch.save({**metrics, "state_dict": model.state_dict()}, args.output)


if __name__ == "__main__":
    main()
