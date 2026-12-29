"""Smoke-test automatic backend selection from a trusted Foureyes or yolovfast release ZIP."""

import argparse
import hashlib
import importlib
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np


def check_contents(z):
    names = set(z.namelist())
    packages = [p for p in ("foureyes", "yolovfast") if f"{p}/__init__.py" in names]
    if len(packages) != 1:
        raise ValueError("Expected one package per ZIP")
    pkg = packages[0]
    root = f"{pkg}/_models"
    required = [f"{pkg}/_coreml.py", f"{pkg}/_torch.py"]
    if pkg == "foureyes":
        stages = json.loads(z.read(f"{root}/foureyes_meta.json"))["stages"]
        if [s["name"] for s in stages] != ["primary", "secondary"]:
            raise ValueError("Expected the flagship cascade")
        for stage in stages:
            name = stage["name"]
            required.append(f"{root}/{name}.ts")
            files = stage.get("files", {}) | stage.get("split_files", {})
            if stage.get("layout") == "standalone" and not files:
                raise ValueError(f"Missing Core ML stages for {name}")
            for part in files.values() or [f"{name}.mlmodelc"]:
                required.extend(
                    [f"{root}/{part}/coremldata.bin", f"{root}/{part}/weights/weight.bin"]
                )
    else:
        required.extend(
            [f"{root}/yolo11s.torch/model.ts", f"{root}/yolo11s_ane.mlmodelc/weights/weight.bin"]
        )
        apple = {
            Path(p).parent.stem.removesuffix("_ane")
            for p in names
            if p.endswith(".mlmodelc/coremldata.bin")
        }
        torch = {Path(p).parent.stem for p in names if p.endswith(".torch/model.ts")}
        if apple != torch or "yolo11s" not in apple:
            raise ValueError("Every yolovfast model needs both Core ML and TorchScript")
    for path in required:
        if path not in names or not z.getinfo(path).file_size:
            raise ValueError(f"Missing or empty {path}")
    if any(p.endswith((".dylib", ".so", ".dll", ".metallib")) for p in names):
        raise ValueError("Unexpected native library")
    return pkg


def check(path, expected):
    with tempfile.TemporaryDirectory() as tmp, path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
        with zipfile.ZipFile(f) as z:
            name = check_contents(z)
            z.extractall(tmp)
        sys.path.insert(0, tmp)
        try:
            pkg = importlib.import_module(name)
            if Path(pkg.__file__).resolve().parent != (Path(tmp) / name).resolve():
                raise RuntimeError("Expected to import the extracted release")
            frame = np.full((480, 640, 3), 114, dtype=np.uint8)
            with pkg.Guard() if name == "foureyes" else pkg.speedup() as model:
                if model.backend != expected:
                    raise RuntimeError(f"Expected {expected}, selected {model.backend}")
                result = model(frame)
                if name == "foureyes":
                    if not np.isfinite(result.score) or result.mask.shape != frame.shape[:2]:
                        raise RuntimeError("Invalid Foureyes output")
                elif result.ndim != 2 or result.shape[1] != 6 or not np.isfinite(result).all():
                    raise RuntimeError("Invalid yolovfast output")
        finally:
            sys.path.pop(0)
    print(json.dumps(dict(package=name, backend=expected, sha256=digest)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--expect", required=True, choices=("coreml", "cuda", "cpu"))
    args = parser.parse_args()
    check(args.archive, args.expect)
