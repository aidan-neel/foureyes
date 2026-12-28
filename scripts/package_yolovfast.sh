#!/bin/bash
set -euo pipefail
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export MACOSX_DEPLOYMENT_TARGET=15.0 LC_ALL=C COPYFILE_DISABLE=1 TZ=UTC
cd "$(dirname "$0")/.."
src=src/yolo_patch_forge/fourspeed
native=$src/native_metal
runs=runs/fourspeed
model=$runs/coreml/yolo11s_r8_b1.mlmodelc
if [[ ! -f "$model/weights/weight.bin" ]]; then
  echo "Missing $model. Compile the R8 batch-one model first." >&2
  exit 1
fi
stage=$(mktemp -d "$runs/.yolovfast.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
out=$stage/yolovfast
mkdir -p "$out/_bin" "$out/_models"
cp "$src/yolovfast_pkg/"{__init__.py,detector.py,export.py,USAGE.md} "$out/"
cp -R "$model" "$out/_models/yolo11s_ane.mlmodelc"
find "$out" -name __pycache__ -prune -exec rm -rf {} +
find "$out" -name .DS_Store -delete

lib=$out/_bin/fourspeed_metal.dylib
xcrun clang++ -arch arm64 -Werror -std=c++17 -O3 -ffp-contract=off -fobjc-arc \
  -dynamiclib -install_name @rpath/fourspeed_metal.dylib -Wl,-dead_strip \
  -Wl,-exported_symbol,_fs_coreml_create -Wl,-exported_symbol,_fs_coreml_destroy \
  -Wl,-exported_symbol,_fs_coreml_last_error -Wl,-exported_symbol,_fs_coreml_detect \
  -I"$native" "$src/yolovfast_pkg/ane_engine.mm" "$native/"{coreml_engine,prepost}.mm \
  -framework CoreML -framework CoreVideo -framework Accelerate \
  -framework Foundation -framework Metal -o "$lib"
codesign --force --sign - "$lib"
codesign --verify --strict "$lib"
otool -D "$lib" | grep -Fx '@rpath/fourspeed_metal.dylib'
if grep -ralF '/Users/' "$out" || [[ -n "$(find "$out" -type l)" ]]; then
  echo "Nonportable bundle contents" >&2
  exit 1
fi
sizes=$(find "$out" -type f -exec stat -f '%z %N' {} + | sort -nr)
largest=$(head -1 <<< "$sizes")
echo "Largest file: $largest"
if (( ${largest%% *} >= 25000000 )); then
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
