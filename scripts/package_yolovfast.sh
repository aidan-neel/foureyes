#!/bin/bash
set -euo pipefail
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export MACOSX_DEPLOYMENT_TARGET=15.0 LC_ALL=C COPYFILE_DISABLE=1 TZ=UTC
cd "$(dirname "$0")/.."
src=src/yolo_patch_forge/fourspeed
runs=runs/fourspeed
model=$runs/models/yolo11s_ane.mlmodelc
if [[ ! -f "$model/weights/weight.bin" ]]; then
  echo "Missing $model. Run python -m yolo_patch_forge.fourspeed.yolovfast_pkg.export $runs/yolo11s.pt --out $model first." >&2
  exit 1
fi
stage=$(mktemp -d "$runs/.yolovfast.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
out=$stage/yolovfast
mkdir -p "$out/_models"
cp "$src/yolovfast_pkg/"{__init__.py,_coreml.py,detector.py,export.py,USAGE.md} "$out/"
for bundle in "$model" "$@"; do
  bundle=${bundle%/}
  name=${bundle##*/}
  if [[ "$name" != *.mlmodelc || ! -f "$bundle/coremldata.bin" || -e "$out/_models/$name" ]]; then
    echo "Expected a compiled .mlmodelc with a unique name: $bundle" >&2
    exit 1
  fi
  cp -R "$bundle" "$out/_models/$name"
done
find "$out" -name __pycache__ -prune -exec rm -rf {} +
find "$out" -name .DS_Store -delete

types=$(find "$out" -type f -exec file {} +)
if grep -Eq 'Mach-O|ELF |PE32' <<< "$types" ||
   [[ -n "$(find "$out" -type f \( -perm +111 -o -name '*.so' -o -name '*.dylib' -o -name '*.metallib' \))" ]]; then
  echo "Unexpected executable or native library" >&2
  exit 1
fi
if grep -ralF '/Users/' "$out" || [[ -n "$(find "$out" -type l)" ]]; then
  echo "Nonportable bundle contents" >&2
  exit 1
fi
sizes=$(find "$out" -type f -exec stat -f '%z %N' {} + | sort -nr)
largest=$(head -1 <<< "$sizes")
echo "Largest file: $largest"
if (( $# == 0 && ${largest%% *} >= 25000000 )); then
  echo "Package file exceeds size limit" >&2
  exit 1
fi
awk '{sum+=$1} END {print "Folder:",sum,"bytes"}' <<< "$sizes"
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
stat -f '%N %z bytes' "$runs/yolovfast.zip"
shasum -a 256 "$runs/yolovfast.zip"
