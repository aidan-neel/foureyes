#!/bin/bash
# Package the verified flagship Foureyes bundle into a reproducible archive.
set -euo pipefail
export LC_ALL=C COPYFILE_DISABLE=1 TZ=UTC
cd "$(dirname "$0")/.."
src=src/yolo_patch_forge/defense/foureyes_pkg
runs=runs/fourspeed
model=${1-foureyes_v1}
if [[ $# -gt 1 || "$model" != foureyes_v1 ]]; then
  echo "Usage: $0 [foureyes_v1]" >&2
  exit 2
fi
bundle=$runs/foureyes_models/$model
parity=$runs/foureyes_eval/$model/fp16.json
stage=$(mktemp -d "$runs/.foureyes.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
out=$stage/foureyes
mkdir "$out"
cp "$src/"*.py "$src/USAGE.md" "$out/"
cp -R "$bundle" "$out/_models"
python3 - "$out/_models" "$parity" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root, report = map(Path, sys.argv[1:])
public = report.parent.name
source = "v13_fable"
stages = ["primary", "secondary"]
meta = json.loads((root / "foureyes_meta.json").read_text())
expected_ml = []
for stage in meta["stages"]:
    if stage.get("layout") == "standalone":
        expected_ml.extend(stage.get("files", {}).values())
        expected_ml.extend(stage.get("split_files", {}).values())
    else:
        expected_ml.append(f"{stage['name']}.mlmodelc")
if (
    meta["model"] != public
    or meta["label"] != public
    or meta["source_tier"] != source
    or meta["compression"] != "fp16"
    or [s["name"] for s in meta["stages"]] != stages
    or sorted(p.name for p in root.glob("*.mlmodelc")) != sorted(expected_ml)
    or sorted(p.stem for p in root.glob("*.ts")) != stages
):
    raise SystemExit("Unexpected model, precision, or missing Core ML / TorchScript stage")
for ml_name in expected_ml:
    model = root / ml_name
    if not all((model / f).is_file() for f in ("coremldata.bin", "model.mil", "weights/weight.bin")):
        raise SystemExit(f"Incomplete model {model}")
    if "constexpr_blockwise_shift_scale" in (model / "model.mil").read_text():
        raise SystemExit("Quantized weights are not approved")
for name in stages:
    ts_file = root / f"{name}.ts"
    if not ts_file.is_file() or ts_file.stat().st_size < 1_000_000:
        raise SystemExit(f"Incomplete TorchScript stage {ts_file}")
data = json.loads(report.read_text())
actual = {}
for path in root.rglob("*"):
    if path.is_file() and path.suffix != ".ts":
        with path.open("rb") as stream:
            actual[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
if data["model"] != public or data["source_tier"] != source or actual != data["sha256"]:
    raise SystemExit("Bundle has changed since parity evaluation")
for group, minimum in (("clean", 200), ("stress", 41), ("edge", 6), ("all", 247)):
    stats = data[group]
    if (
        stats["count"] < minimum
        or stats["thr_at_5"]
        or stats["thr_at_1"]
        or not 0.97 <= stats["min_iou"] <= 1
        or stats["box_count_errors"]
        or not 0 <= stats["max"] <= 0.25
        or not 0 <= stats["mean"] <= 0.05
    ):
        raise SystemExit(f"Failed parity on {group}")
PY
if [[ -n "$(find "$out" -type l)" ]] || grep -ralF '/Users/' "$out" || grep -ralF '/home/' "$out"; then
  echo "Unexpected local paths or symlinks" >&2
  exit 1
fi
python3 - "$out" <<'PY'
import sys, zipfile
from pathlib import Path

for ts in Path(sys.argv[1]).rglob("*.ts"):
    with zipfile.ZipFile(ts) as zf:
        for name in zf.namelist():
            if name.endswith(".debug_pkl"):
                raise SystemExit(f"Unstripped debug entry {name} in {ts}")
            data = zf.read(name)
            if b"/Users/" in data or b"/home/" in data:
                raise SystemExit(f"Local path leaked in {ts}:{name}")
PY
types=$(find "$out" -type f -exec file {} +)
if grep -Eq 'Mach-O|ELF |PE32|\.(so|dylib|metallib|pt|mlpackage):' <<< "$types"; then
  echo "Unexpected native binary or training artifact" >&2
  exit 1
fi
python3 - "$stage" <<'PY'
import sys, zipfile
from pathlib import Path

stage = Path(sys.argv[1])
archive = stage / "foureyes.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
    for path in sorted((stage / "foureyes").rglob("*")):
        if path.is_file():
            info = zipfile.ZipInfo(str(path.relative_to(stage)), date_time=(2000, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = (path.stat().st_mode & 0xFFFF) << 16
            zf.writestr(info, path.read_bytes())
with zipfile.ZipFile(archive) as zf:
    bad = zf.testzip()
    if bad is not None:
        raise SystemExit(f"Corrupt zip entry: {bad}")
PY
mv "$stage/foureyes.zip" "$runs/$model.zip"
cp "$runs/$model.zip" "$runs/foureyes.zip"
if command -v shasum >/dev/null 2>&1; then
  shasum -a 256 "$runs/$model.zip"
else
  sha256sum "$runs/$model.zip"
fi
