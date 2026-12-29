"""CPU parity for the fixed-shape Core ML export path and bridge contracts."""

import ast
import ctypes
import inspect
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from yolo_patch_forge.defense.detectors.segnet_v3 import load_v3_models
from yolo_patch_forge.defense.detectors.v7_fpn_collapse import collapse_fpn_eval
from yolo_patch_forge.defense.detectors.v11_yolo_features import (
    YOLO_WEIGHTS,
    _load_v11_yolo_detector,
)
from yolo_patch_forge.defense.foureyes_pkg import export
from yolo_patch_forge.defense.foureyes_pkg._export_opt import (
    ExportOpt,
    _late_mlp,
    _SecondaryBackbone,
    _SecondaryHead,
)
from yolo_patch_forge.defense.foureyes_pkg.export import EVIDENCE, _Stage

BUNDLE = Path("runs/defense_v13/v13_fable.pt")
if not BUNDLE.is_file():
    BUNDLE = BUNDLE.parent / "exports" / BUNDLE.name
SPEC = (
    "r6,r7,r8,r9,r10_broadcast,r11_gn=explicit,r11_roi,r12,r13_stats,"
    "r13_forensics=fp32_moments,r14_rgb_fp16,r15_split,r17_lut8"
)
OPT = ExportOpt.from_spec(SPEC)
BRIDGE = Path(export.__file__).with_name("_coreml.py")


def test_export_options(monkeypatch):
    monkeypatch.delenv("FOUREYES_EXPORT_OPT", raising=False)
    assert ExportOpt.from_spec("") == ExportOpt()
    expected = ExportOpt(
        r6_convnext_1x1=True,
        r7_convnext_norm_stem_fpn=True,
        r8_standalone=True,
        r9_swin_ane=True,
        r10_swin_broadcast=True,
        r11_groupnorm="explicit",
        r11_roi_prune=True,
        r12_yolo_ane=True,
        r13_ane_stats=True,
        r13_ane_forensics="fp32_moments",
        r14_rgb_fp16=True,
        r15_split_secondary=True,
        r17_compress="lut8_late",
    )
    assert expected == OPT == ExportOpt(**OPT.to_dict())
    monkeypatch.setenv("FOUREYES_EXPORT_OPT", SPEC)
    assert ExportOpt.from_spec() == OPT
    assert ExportOpt.from_spec("baseline") == ExportOpt()
    default = ExportOpt.from_spec(export.DEFAULT_FOUREYES_V1_SPEC)
    assert default.r16_hetero == "2" and default.r17_compress == "none"
    assert default.r14_in_graph_resize and default.split_secondary
    assert ExportOpt.from_spec("r17_w8").r17_compress == "w8_late"
    variant = ExportOpt.from_spec(
        "r10_split_heads,r12_tanh_silu,r11_gn=instance_norm,r13_forensics=fp16_moments_r4"
    )
    assert variant.r10_swin_split_heads and variant.r12_yolo_tanh_silu
    assert variant.r11_groupnorm == "instance_norm"
    assert variant.r13_ane_forensics == "fp16_moments_r4"
    for invalid in ("r5", "r6=0", "r11_gn", "r11_gn=foo", "r17_w8,r17_lut8", "r13_forensics=x"):
        with pytest.raises(ValueError):
            ExportOpt.from_spec(invalid)


@pytest.fixture(scope="module")
def frozen():
    if not BUNDLE.is_file() or not YOLO_WEIGHTS.is_file():
        pytest.skip("Frozen v13 Fable and YOLO11n weights required")
    assert export._digest(BUNDLE) == export.SHA256["v13_fable"]
    assert export._digest(YOLO_WEIGHTS) == export.SHA256["yolo11n"]
    previous = torch.get_num_threads()
    torch.set_num_threads(min(4, previous))
    try:
        with torch.no_grad():
            primary, secondary = map(collapse_fpn_eval, load_v3_models([BUNDLE], "cpu"))
            yield primary, secondary, _load_v11_yolo_detector(YOLO_WEIGHTS).eval()
    finally:
        torch.set_num_threads(previous)


def _rgb(side):
    return torch.rand(1, 3, side, side, generator=torch.Generator().manual_seed(13))


@pytest.fixture(scope="module")
def primary_outputs(frozen):
    primary, _, detector = frozen
    return _Stage(primary, detector, True, False).eval()(_rgb(576))


def _trace(module, inputs):
    traced = torch.jit.trace(module.eval(), inputs, check_trace=False)
    assert "aten::new_zeros" not in str(traced.inlined_graph)
    return traced


def _compare(name, actual, expected, threshold=2e-4):
    assert actual.shape == expected.shape
    error = (actual - expected).abs().max().item()
    print(f"{name} max_abs_diff={error!r}")
    assert error < threshold


@pytest.mark.parametrize("roi", [False, True])
def test_primary(frozen, primary_outputs, roi):
    primary, _, detector = frozen
    size = 320 if roi else 576
    inputs = (_rgb(size),)
    stage = _Stage(primary, detector, not roi, roi, size, opt=OPT)
    assert stage.model is not primary and stage.detector is not detector
    actual = _trace(stage, inputs)(*inputs)
    if roi:
        expected = _Stage(primary, None, False, True, size).eval()(*inputs)
        _compare("primary roi", actual, expected)
    else:
        for name, value, expected in zip(
            ("logits_s4", *EVIDENCE), actual, primary_outputs, strict=True
        ):
            _compare(f"primary full {name}", value, expected)


@pytest.mark.parametrize("roi", [False, True])
def test_secondary(frozen, primary_outputs, roi):
    _, secondary, _ = frozen
    size = 320 if roi else 576
    inputs = (_rgb(size),) if roi else (_rgb(size), *primary_outputs[1:])
    base = _Stage(secondary, None, False, roi, size, opt=ExportOpt()).eval()
    expected = base(*inputs)
    stage = _Stage(secondary, None, False, roi, size, opt=OPT)
    actual = _trace(stage, inputs)(*inputs)
    _compare(f"secondary {size}", actual, expected)


def test_split_secondary(frozen, primary_outputs):
    _, secondary, _ = frozen
    stage = _Stage(secondary, None, False, False, opt=OPT).eval()
    rgb, shared = _rgb(576), primary_outputs[1:]
    expected = stage(rgb, *shared)
    backbone = _trace(_SecondaryBackbone(stage.model), (rgb,))
    inputs = (backbone(rgb), *shared)
    head = _trace(_SecondaryHead(stage.model), inputs)
    assert [a.name for a in head.forward.schema.arguments[1:]] == ["coarse_s4", *EVIDENCE]
    _compare("split secondary", head(*inputs), expected, 1e-4)


def test_imports_and_signature():
    tree = ast.parse(BRIDGE.read_text())
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add((node.module or "").split(".")[0])
    assert imports <= sys.stdlib_module_names | {"numpy"}
    init = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    )
    assert [a.arg for a in init.args.args] == ["self", "path", "function", "fast", "shared"]
    assert [a.arg for a in init.args.kwonlyargs] == ["gpu", "compute_units", "iosurface"]


@pytest.fixture
def bridge():
    spec = spec_from_file_location("test_bridge", BRIDGE)
    module = module_from_spec(spec)
    with patch.object(ctypes, "CDLL"), patch.object(ctypes, "CFUNCTYPE"):
        spec.loader.exec_module(module)
    return module


def test_compute_units_and_standalone(bridge, monkeypatch):
    assert bridge._unit_choices(None, False) == (2, 1)
    assert bridge._unit_choices(None, True) == (1,)
    for i, names in enumerate((("cpu",), ("gpu", "cpu_and_gpu"), ("all",), ("ne", "cpu_and_ne"))):
        for value in (i, *names):
            assert bridge._unit_choices(value, True) == (i,)
    for bad in ("ane", 4, False):
        with pytest.raises(ValueError):
            bridge._unit_choices(bad, False)
    assert inspect.signature(bridge.Model).parameters["function"].default == "full"
    method = Mock()
    monkeypatch.setattr(bridge, "method", method)
    monkeypatch.setattr(bridge.Model, "_buffers", Mock(return_value=(1, {})))
    monkeypatch.setattr(bridge.platform, "mac_ver", lambda: ("15.0", "", ""))
    monkeypatch.setenv("FOUREYES_IOSURFACE", "1")
    model = bridge.Model(Path("."), None, compute_units="cpu")
    assert model.iosurface and model.units == 0
    assert "setFunctionName:" not in [c.args[0] for c in method.call_args_list]
    model.close()


@pytest.mark.parametrize("failure", ["create", "lock", "init", None])
def test_iosurface_allocation(bridge, monkeypatch, failure):
    lib = Mock()

    def create(allocator, width, height, kind, attrs, out):
        assert (width, height, kind) == (18, 256 * 18, 0x4C303068)
        if failure == "create":
            return -1
        out._obj.value = 123
        return 0

    lib.CVPixelBufferCreate.side_effect = create
    lib.CVPixelBufferLockBaseAddress.return_value = -1 if failure == "lock" else 0
    monkeypatch.setattr(bridge, "_corevideo", lambda: (lib, 1))
    monkeypatch.setattr(
        bridge,
        "send",
        lambda receiver, selector, *args: (
            None if selector == "initWithPixelBuffer:shape:" and failure == "init" else 42
        ),
    )
    method = Mock()
    method.return_value.return_value = 99
    monkeypatch.setattr(bridge, "method", method)
    model = bridge.Model.__new__(bridge.Model)
    model.iosurface, model.pixel_buffers, model.owned = True, [], []
    assert model._allocate(1, (1, 256, 18, 18), 65552) == (99 if failure else 42)
    if not failure:
        lib.CVPixelBufferRelease.assert_not_called()
    model.close()
    model.close()
    assert lib.CVPixelBufferUnlockBaseAddress.call_count == int(failure in (None, "init"))
    assert lib.CVPixelBufferRelease.call_count == int(failure != "create")


def test_late_mlp_only():
    def selected(shape, op_type="conv"):
        op = SimpleNamespace(op_type=op_type, params_name_mapping={"weight": "w"})
        return _late_mlp("w", SimpleNamespace(val=SimpleNamespace(shape=shape), child_ops=[op]))

    assert selected((384, 1536, 1, 1)) and selected((3072, 768, 1, 1))
    assert not selected((3072, 768, 1, 1), "linear")
    for pair in ((768, 192), (384, 384), (1152, 384), (96, 768), (64, 32)):
        assert not selected((*pair, 1, 1))
    assert not selected((1536, 384, 3, 3))


@pytest.mark.parametrize("spec", ["baseline", "r8", "r8,r15_split"])
def test_layout(spec, monkeypatch, tmp_path):
    ct = Mock()
    monkeypatch.setitem(sys.modules, "coremltools", ct)
    monkeypatch.setattr(export, "convert", Mock())
    compile_package = Mock(
        side_effect=lambda package, target: package.with_suffix(".mlmodelc").name
    )
    monkeypatch.setattr(export, "_compile", compile_package)
    stub = Mock(spec=export.PatchSegNetV11)
    stage = Mock(share=False, model=stub)
    monkeypatch.setattr(export, "_Stage", Mock(return_value=stage))
    monkeypatch.setattr(export, "_SecondaryBackbone", Mock())
    monkeypatch.setattr(export, "_SecondaryHead", Mock())
    opt = ExportOpt.from_spec(spec)
    meta = export._compile_coreml(
        stub, None, "secondary", export.MODEL_SPECS["v13_fable"], "fp16", tmp_path, opt
    )
    assert meta["functions"] == ["full", "roi"]
    if spec == "baseline":
        assert "layout" not in meta and "files" not in meta
        ct.utils.save_multifunction.assert_called_once()
        assert compile_package.call_args.args[0].name == "secondary.mlpackage"
        return
    ct.utils.save_multifunction.assert_not_called()
    assert meta["layout"] == "standalone"
    assert meta["files"]["roi"] == "secondary_roi.mlmodelc"
    if opt.r15_split_secondary:
        assert meta["split_files"] == {
            "backbone": "secondary_backbone_full.mlmodelc",
            "head": "secondary_head_full.mlmodelc",
        }
        assert list(export.convert.call_args_list[1].args[1]) == ["coarse_s4", *EVIDENCE]
    else:
        assert meta["files"]["full"] == "secondary_full.mlmodelc"


def test_mixed_precision(monkeypatch):
    scope = SimpleNamespace(ScopeSource=SimpleNamespace(TORCHSCRIPT_MODULE_TYPE="modules"))
    monkeypatch.setitem(sys.modules, "coremltools.converters.mil.mil.scope", scope)

    def fp16(opt, *modules):
        return export._half_precision(SimpleNamespace(scopes={"modules": modules}), opt)

    assert not fp16(ExportOpt(), "_Statistics")
    assert not fp16(ExportOpt(), "SafeForensicBranch")
    assert not fp16(OPT, "ForensicDiscrepancyBranch")
    assert fp16(OPT, "_Statistics") and fp16(OPT, "ANEStatistics")
    assert fp16(OPT, "ANESafeForensicBranch")
    assert not fp16(OPT, "ANESafeForensicBranch", "_FP32Moments")
    for mode in ("fp16_moments", "fp16_moments_r4"):
        assert fp16(ExportOpt(r13_ane_forensics=mode), "ANESafeForensicBranch", "_Moments")
