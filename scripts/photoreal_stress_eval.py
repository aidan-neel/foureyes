"""Score a photoreal poster patch across val-only multi-axis stress conditions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from yolo_patch_forge.photoreal.board_size import parse_board_sizes_cm
from yolo_patch_forge.photoreal.config import PhotoSplitConfig
from yolo_patch_forge.photoreal.stress_eval import evaluate_stress, validate_split


def _parse_conditions(values: list[str] | None) -> tuple[str, ...] | None:
    names: list[str] = []
    for value in values or ():
        for part in value.split(","):
            text = part.strip()
            if text and text not in names:
                names.append(text)

    return tuple(names) or None


def _fmt(value: object) -> str:
    assert isinstance(value, int | float)

    return f"{float(value):.4f}"


def _row(
    condition: str, label: str, metrics: dict[str, object], columns: list[tuple[str, str]]
) -> str:
    cells = " | ".join(_fmt(metrics[key]) for key, _ in columns)
    return f"| {condition} | {label} | {cells} |"


def _emit_table(
    title: str,
    conditions: dict[str, dict[str, object]],
    columns: list[tuple[str, str]],
    held_out_model: object,
) -> None:
    headers = " | ".join(name for _, name in columns)
    aligns = "|".join("---" for _ in columns)
    print(f"\n## {title}")
    print(f"| condition | arm | {headers} |")
    print(f"|---|---|{aligns}|")
    for condition, arms in conditions.items():
        ensemble = arms["ensemble"]
        held_out = arms["held_out"]
        assert isinstance(ensemble, dict)
        print(_row(condition, "ensemble", ensemble, columns))
        if held_out is not None:
            assert isinstance(held_out, dict)
            print(_row(condition, f"held_out ({held_out_model})", held_out, columns))


def _print_summary(report: dict[str, object]) -> None:
    objective = str(report["objective"])
    split = str(report["split"])
    image_count_value = report["image_count"]
    assert isinstance(image_count_value, int)
    image_count = image_count_value
    held_out_model = report["held_out_model"]
    sizes = report["sizes"]
    assert isinstance(sizes, dict)
    if objective == "fni":
        columns = [
            ("gt_conf_mean", "gt_conf"),
            ("conf_drop", "drop_same"),
            ("conf_drop_vs_clean_baseline", "drop_base"),
            ("conf_drop_beyond_gray", "drop_gray"),
            ("recall_025", "r@.25"),
            ("recall_050", "r@.50"),
            ("new_board_fp", "new_board_fp"),
        ]
    else:
        columns = [
            ("hallucination_rate_025", "hallu@.25"),
            ("mean_on_cloth_conf", "cloth_conf"),
            ("mean_person_boxes", "boxes"),
        ]
    for size_key, block in sizes.items():
        assert isinstance(block, dict)
        conditions = block["conditions"]
        assert isinstance(conditions, dict)
        title = f"{objective.upper()} {split} | {size_key} cm | n={image_count}"
        _emit_table(title, conditions, columns, held_out_model)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch", type=Path, required=True)
    parser.add_argument("--split", default="fni_val")
    parser.add_argument("--split-path", type=Path, default=Path("runs/photoreal/splits.json"))
    parser.add_argument("--coco-dir", type=Path, default=PhotoSplitConfig().coco_dir)
    parser.add_argument("--drapes-dir", type=Path, default=Path("runs/photoreal/drapes"))
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sizes", nargs="+", action="extend", metavar="CM")
    parser.add_argument("--conditions", nargs="+", action="extend", metavar="CONDITION")
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--exclude-held-out", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    try:
        validate_split(args.split)
    except ValueError as exc:
        parser.error(str(exc))
    sizes_cm = parse_board_sizes_cm(args.sizes) if args.sizes else None
    conditions = _parse_conditions(args.conditions)
    try:
        report = evaluate_stress(
            args.patch,
            args.split,
            split_path=args.split_path,
            coco_dir=args.coco_dir,
            drapes_dir=args.drapes_dir,
            weights_dir=args.weights_dir,
            device=args.device,
            sizes_cm=sizes_cm,
            conditions=conditions,
            max_images=args.max_images,
            exclude_held_out=args.exclude_held_out,
        )
    except ValueError as exc:
        parser.error(str(exc))
    _print_summary(report)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nJSON: {args.json_out}\nwall: {report['elapsed_s']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
