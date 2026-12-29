"""Portable export and release defaults for both vendored packages."""

import json
import zipfile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from yolo_patch_forge.defense.foureyes_pkg import export as eyes_export
from yolo_patch_forge.defense.foureyes_pkg import export_model, guard
from yolo_patch_forge.fourspeed.yolovfast_pkg import detector
from yolo_patch_forge.fourspeed.yolovfast_pkg import export as yolo_export
from yolo_patch_forge.fourspeed.yolovfast_pkg.export import export_weights as original_export


@pytest.mark.parametrize(
    "mac,cuda,expected", [(True, False, "coreml"), (False, True, "cuda"), (False, False, "cpu")]
)
def test_automatic_backend_for_both_packages(monkeypatch, tmp_path, mac, cuda, expected):
    monkeypatch.setattr(guard, "sys", SimpleNamespace(platform="darwin" if mac else "linux"))
    monkeypatch.setattr(
        guard, "platform", SimpleNamespace(machine=lambda: "arm64" if mac else "x86_64")
    )
    monkeypatch.setattr(detector, "_is_apple_silicon", lambda: mac)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    (tmp_path / "primary_full.mlmodelc").mkdir()
    (tmp_path / "primary.ts").touch()
    assert guard._select_backend("auto", tmp_path) == expected
    assert detector._select_backend("auto", None) == expected
    for backend in ("coreml", "cuda", "cpu"):
        assert guard._select_backend(backend, tmp_path) == backend
        assert detector._select_backend(backend, None) == backend


def test_incomplete_foureyes_zip_on_linux(monkeypatch, tmp_path):
    monkeypatch.setattr(guard, "sys", SimpleNamespace(platform="linux"))
    (tmp_path / "primary.mlmodelc").mkdir()
    with pytest.raises(FileNotFoundError, match="primary.ts"):
        guard._select_backend("auto", tmp_path)


@pytest.mark.parametrize("target", ["auto", "both", "coreml", "torch"])
def test_foureyes_portable_export(tmp_path, monkeypatch, target):
    monkeypatch.delenv("FOUREYES_EXPORT_OPT", raising=False)
    monkeypatch.setattr(eyes_export, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(eyes_export, "platform", SimpleNamespace(machine=lambda: "arm64"))
    monkeypatch.setattr(eyes_export, "_digest", lambda p: eyes_export.SHA256["v6_haiku"])
    monkeypatch.setattr(
        eyes_export,
        "load_v3_models",
        lambda *_: [SimpleNamespace(mean=torch.ones(3), std=torch.ones(3))],
    )
    monkeypatch.setattr(eyes_export, "fold_bn_eval", lambda model: model)

    def core(model, det, name, spec, compress, dest, opt):
        (dest / f"{name}.mlmodelc").mkdir()
        return {"name": name, "layout": "standalone"}

    def ts(model, det, name, spec, dest):
        (dest / f"{name}.ts").touch()
        return {"name": name}

    monkeypatch.setattr(eyes_export, "_compile_coreml", core)
    monkeypatch.setattr(eyes_export, "_compile_torch", ts)
    path = export_model("model.pt", tmp_path / "eyes", target=target)
    assert (path / "primary.ts").exists() == (target != "coreml")
    assert (path / "primary.mlmodelc").exists() == (target != "torch")
    meta = json.loads((path / "foureyes_meta.json").read_text())
    assert ("layout" in meta["stages"][0]) == (target != "torch")


@pytest.mark.parametrize("target", ["auto", "both"])
def test_yolovfast_portable_export(tmp_path, monkeypatch, target):
    monkeypatch.setattr(yolo_export, "_is_apple_silicon", lambda: True)

    def compile_one(model, path, *, target, **options):
        path.mkdir(parents=True)
        (path / ("coremldata.bin" if target == "coreml" else "model.ts")).touch()

    monkeypatch.setattr(yolo_export, "export_weights", compile_one)
    pt = tmp_path / "tiny.pt"
    pt.touch()
    path = original_export(pt, target=target)
    for backend, suffix in (("coreml", ".mlmodelc"), ("cuda", ".torch"), ("cpu", ".torch")):
        assert detector._resolve_model(path, None, backend) == (path / ("model" + suffix)).resolve()
    with pytest.raises(FileExistsError):
        original_export(pt, path, target="both")


def test_yolovfast_failed_second_export_preserves_destination(tmp_path, monkeypatch):
    monkeypatch.setattr(yolo_export, "_is_apple_silicon", lambda: True)

    def compile_one(model, path, *, target, **options):
        if target == "torch":
            raise ValueError("invalid model")
        path.mkdir(parents=True)

    monkeypatch.setattr(yolo_export, "export_weights", compile_one)
    pt = tmp_path / "tiny.pt"
    pt.touch()
    dest = tmp_path / "portable"
    with pytest.raises(ValueError, match="invalid model"):
        original_export(pt, dest, target="both")
    assert not dest.exists()


@pytest.mark.parametrize("pkg", ["foureyes", "yolovfast"])
@pytest.mark.parametrize("missing", ["coreml", "torch", None])
def test_release_rejects_single_platform_archives(pkg, missing, tmp_path):
    spec = spec_from_file_location("release_check", Path("scripts/check_release_backends.py"))
    release = module_from_spec(spec)
    spec.loader.exec_module(release)
    root = f"{pkg}/_models"
    with zipfile.ZipFile(tmp_path / "pkg.zip", "w") as z:
        for name in ("__init__", "_coreml", "_torch"):
            z.writestr(f"{pkg}/{name}.py", "test")
        if pkg == "foureyes":
            models = ["primary", "secondary"]
            z.writestr(
                f"{root}/foureyes_meta.json", json.dumps({"stages": [{"name": n} for n in models]})
            )
        else:
            models = ["yolo11s"]
        for n in models:
            if missing != "coreml":
                stem = n if pkg == "foureyes" else n + "_ane"
                for marker in ("weights/weight.bin", "coremldata.bin"):
                    z.writestr(f"{root}/{stem}.mlmodelc/{marker}", b"test")
            if missing != "torch":
                path = n + ".ts" if pkg == "foureyes" else n + ".torch/model.ts"
                z.writestr(f"{root}/{path}", b"test")
        if missing:
            with pytest.raises(ValueError):
                release.check_contents(z)
        else:
            assert release.check_contents(z) == pkg
