#!/bin/bash
set -euo pipefail
export LC_ALL=C COPYFILE_DISABLE=1 TZ=UTC
if [[ "$(uname -s)" == "Darwin" ]]; then
  export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
  export MACOSX_DEPLOYMENT_TARGET=15.0
fi
cd "$(dirname "$0")/.."
src=src/yolo_patch_forge/fourspeed
runs=runs/fourspeed
coreml_model=$runs/models/yolo11s_ane.mlmodelc
torch_model=$runs/models/yolo11s.torch
if [[ ! -f "$coreml_model/weights/weight.bin" ]]; then
  echo "Missing $coreml_model. Export with --target coreml first." >&2
  exit 1
fi
if [[ ! -f "$torch_model/model.ts" || ! -f "$torch_model/yolovfast_meta.json" ]]; then
  echo "Missing $torch_model. Export with --target torch first." >&2
  exit 1
fi
stage=$(mktemp -d "$runs/.yolovfast.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
out=$stage/yolovfast
mkdir -p "$out/_models"
cp "$src/yolovfast_pkg/"{__init__.py,_coreml.py,_cuda.py,_kernels.py,_layout.py,_leaky.py,_metal.py,_point.py,_projection.py,_raw.py,_spatial.py,_tf32.py,_tiles.py,_torch.py,_transpose.py,_uses.py,detector.py,export.py,USAGE.md} "$out/"
for bundle in "$coreml_model" "$torch_model" "$@"; do
  bundle=${bundle%/}
  name=${bundle##*/}
  if [[ "$name" == *.mlmodelc && -f "$bundle/coremldata.bin" && ! -e "$out/_models/$name" ]]; then
    cp -R "$bundle" "$out/_models/$name"
  elif [[ "$name" == *.torch && -f "$bundle/model.ts" && -f "$bundle/yolovfast_meta.json" && ! -e "$out/_models/$name" ]]; then
    cp -R "$bundle" "$out/_models/$name"
  else
    echo "Expected a valid .mlmodelc or .torch bundle with a unique name: $bundle" >&2
    exit 1
  fi
done
find "$out" -name __pycache__ -prune -exec rm -rf {} +
find "$out" -name .DS_Store -delete

types=$(find "$out" -type f -exec file {} +)
if grep -Eq 'Mach-O|ELF |PE32' <<< "$types" ||
   [[ -n "$(find "$out" -type f \( -perm /111 -o -name '*.so' -o -name '*.dylib' -o -name '*.metallib' \) 2>/dev/null || find "$out" -type f \( -perm +111 -o -name '*.so' -o -name '*.dylib' -o -name '*.metallib' \))" ]]; then
  echo "Unexpected executable or native library" >&2
  exit 1
fi
if grep -ralF '/Users/' "$out" || grep -ralF '/home/' "$out" || [[ -n "$(find "$out" -type l)" ]]; then
  echo "Nonportable bundle contents" >&2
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
(
  cd "$stage"
  find yolovfast -exec touch -t 200001010000 {} +
  find yolovfast -type f | sort | zip -Xq yolovfast.zip -@
)
if [[ -e "$runs/yolovfast" ]]; then
  mv "$runs/yolovfast" "$stage/previous"
fi
mv "$out" "$runs/"
mv "$stage/yolovfast.zip" "$runs/"
ls -lh "$runs/yolovfast.zip"
if command -v shasum >/dev/null 2>&1; then
  shasum -a 256 "$runs/yolovfast.zip"
else
  sha256sum "$runs/yolovfast.zip"
fi
