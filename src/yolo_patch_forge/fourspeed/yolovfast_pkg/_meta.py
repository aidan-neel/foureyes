"""Versioned raw-head contract shared by export and the NumPy runtime."""

import json

FILENAME = "yolovfast_meta.json"


def validate(meta):
    if not isinstance(meta, dict) or meta.get("format_version") != 2:
        raise ValueError("Expected yolovfast metadata version 2")
    for key in ("imgsz", "nc", "reg_max"):
        if type(meta.get(key)) is not int or meta[key] < 1:
            raise ValueError(f"Invalid {key}")
    strides = meta.get("strides")
    size = meta["imgsz"]
    if (
        not isinstance(strides, list)
        or not strides
        or any(type(s) is not int or s <= 0 or size % s for s in strides)
    ):
        raise ValueError("imgsz must be divisible by every detection stride")
    if meta.get("grid_sizes") != [size // s for s in strides]:
        raise ValueError("Invalid grid_sizes")
    names = meta.get("names")
    if (
        not isinstance(names, list)
        or len(names) != meta["nc"]
        or not all(isinstance(name, str) for name in names)
    ):
        raise ValueError("Expected one name per class")
    for key in ("end2end", "agnostic_nms"):
        if not isinstance(meta.get(key), bool):
            raise ValueError(f"Invalid {key}")
    if (
        not isinstance(meta.get("model_name"), str)
        or not isinstance(meta.get("tanh_modules"), list)
        or any(type(i) is not int or i < 0 for i in meta["tanh_modules"])
    ):
        raise ValueError("Invalid model_name or tanh_modules")
    return meta


def output_shapes(meta):
    return [
        (1, channels, side, side)
        for channels in (4 * meta["reg_max"], meta["nc"], 1)
        for side in meta["grid_sizes"]
    ]


def load(path, size, shapes, default_names):
    file = path / FILENAME
    if file.exists():
        meta = validate(json.loads(file.read_text()))
    else:
        nl = len(shapes) // 3
        if not nl or any(min(shape) <= 0 for shape in shapes):
            raise ValueError("Missing static YOLO output shapes")
        sides = [shape[-1] for shape in shapes[:nl]]
        nc = shapes[nl][1]
        reg_max = shapes[0][1] // 4
        meta = validate(
            dict(
                format_version=2,
                model_name=path.stem,
                imgsz=size,
                nc=nc,
                reg_max=reg_max,
                end2end=reg_max == 1,
                strides=[size // s for s in sides],
                grid_sizes=sides,
                names=list(default_names)
                if nc == len(default_names)
                else list(map(str, range(nc))),
                agnostic_nms=False,
                tanh_modules=[],
            )
        )
    if size != meta["imgsz"] or shapes != output_shapes(meta):
        raise ValueError("Core ML input/output shapes disagree with yolovfast metadata")
    return meta
