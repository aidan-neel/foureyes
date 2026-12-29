#!/bin/bash
# Package the verified flagship only. W8 and other tiers are evaluation artifacts.
set -euo pipefail
export LC_ALL=C COPYFILE_DISABLE=1 TZ=UTC
cd "$(dirname "$0")/.."
src=src/yolo_patch_forge/defense/foureyes_pkg
runs=runs/fourspeed
bundle=$runs/foureyes_models/v13_fable_fp16
parity=$runs/foureyes_eval/v13_fable/fp16.json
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

root, report = map(Path,sys.argv[1:])
meta = json.loads((root / "foureyes_meta.json").read_text())
if meta["tier"] != "v13_fable" or meta["compression"] != "fp16":
    raise SystemExit("Only the verified FP16 flagship can be packaged")
for name in ("primary", "secondary"):
    model = root / f"{name}.mlmodelc"
    if not all((model / file).is_file() for file in ("coremldata.bin","model.mil","weights/weight.bin")):
        raise SystemExit(f"Incomplete model {model}")
    if "constexpr_blockwise_shift_scale" in (model / "model.mil").read_text():
        raise SystemExit("Quantized weights are not approved")
data = json.loads(report.read_text())
actual = {}
for path in root.rglob("*"):
    if path.is_file():
        with path.open("rb") as stream:
            actual[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
if actual != data["sha256"]:
    raise SystemExit("Bundle has changed since parity evaluation")
for group, minimum in (("clean",200),("stress",32),("edge",6)):
    stats = data[group]
    if (stats["count"] < minimum or stats["thr_at_5"] or stats["thr_at_1"]
        or stats["min_iou"] < 0.97 or stats["box_count_errors"]
        or stats["max"] > 0.25 or stats["mean"] > 0.05):
        raise SystemExit(f"Failed parity on {group}")
PY
if [[ -n "$(find "$out" -type l)" ]] || grep -ralF '/Users/' "$out"; then
  echo "Unexpected local paths or symlinks" >&2
  exit 1
fi
types=$(find "$out" -type f -exec file {} +)
if grep -Eq 'Mach-O|ELF |PE32|\.(so|dylib|metallib|pt|mlpackage):' <<< "$types"; then
  echo "Unexpected native binary or training artifact" >&2
  exit 1
fi
(
  cd "$stage"
  find foureyes -exec touch -t 200001010000 {} +
  find foureyes -type f | sort | zip -Xq foureyes.zip -@
  unzip -tq foureyes.zip
)
mv "$stage/foureyes.zip" "$runs/foureyes.zip"
shasum -a 256 "$runs/foureyes.zip"
