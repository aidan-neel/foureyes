#!/bin/bash
set -euo pipefail
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer LC_ALL=C
export MACOSX_DEPLOYMENT_TARGET=15.0
cd "$(dirname "$0")/.."
src=src/yolo_patch_forge/fourspeed
native=$src/native_metal
runs=runs/fourspeed
name=fourspeed-yolo11s-macos-arm64
stage=$(mktemp -d "$runs/.package.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
out=$stage/$name
mkdir -p "$out/models"

# Set BUS_JPG to use a local copy of Ultralytics' sample.
if [[ -n "${BUS_JPG:-}" ]]; then
  cp "$BUS_JPG" "$out/sample_bus.jpg"
else
  curl -fsSL https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg \
    -o "$out/sample_bus.jpg"
fi
echo "c02019c4979c191eb739ddd944445ef408dad5679acab6fd520ef9d434bfbc63  $out/sample_bus.jpg" |
  shasum -a 256 -c -
for b in 1 8; do
  cp -R "$runs/coreml/yolo11s_r8_b$b.mlmodelc" "$out/models/yolo11s_r8_ane_b$b.mlmodelc"
done
cp "$runs/fourspeed_ir_v2.bin" "$out/models/"
sed -E 's|("weights_file": *")[^"]+"|\1fourspeed_ir_v2.bin"|' \
  "$runs/fourspeed_ir_v2.json" > "$out/models/fourspeed_ir_v2.json"
cp "$src/standalone_mac.py" "$out/fourspeed_mac.py"

bash "$native/build.sh"
cp "$native/build/fourspeed.metallib" "$out/kernels.metallib"
cp "$native/build/fourspeed_metal.dylib" "$out/"
xcrun clang++ -std=c++17 -arch arm64 -O3 -Wall -Wextra -Werror "$native/cli.cpp" \
  "$out/fourspeed_metal.dylib" -Wl,-rpath,@executable_path \
  -framework ImageIO -framework CoreGraphics -framework CoreFoundation -o "$out/fourspeed_bench"
for file in fourspeed_metal.dylib kernels.metallib fourspeed_bench; do
  codesign --force --sign - "$out/$file"
  codesign --verify --strict "$out/$file"
done

cat > "$out/USAGE.txt" <<'USAGE'
FourSpeed YOLO11s Round 8 | Apple Silicon, macOS 15 or later
Extract the whole folder and open Terminal here. No installs required.
If macOS blocks a browser download, verify its SHA-256 and source first.
Only for a trusted copy, from inside this extracted folder, run
  xattr -dr com.apple.quarantine .

  ./fourspeed_bench
  ./fourspeed_bench --b8
  ./fourspeed_bench --backend ane --image sample_bus.jpg --conf 0.25 --iou 0.45
  ./fourspeed_bench --backend metal --image /path/to/photo.png

ANE uses Core ML automatic placement. Metal uses MPSGraph on the GPU.
Benchmark times cover 100 calls after 20 warmups. E2E starts with decoded RGB.
Use --bench --image PATH to benchmark another image. Add --bgr for packed BGR.
Image coordinates use the stored pixels, ignoring EXIF rotation.
The sample image is bus.jpg from Ultralytics.

Optional arm64 Python with NumPy for arrays
  from fourspeed_mac import FourSpeedDetector
  with FourSpeedDetector(backend="ane") as det:
      boxes = det.detect_rgb(rgb_u8)
      boxes = det(rgb_u8)
      view = det.detect_bgr(opencv_frame, copy=False)

Use one detector per thread. Packed H x W x 3 uint8 RGB or BGR needs no copy.
Strided inputs are packed automatically. Results default to independent copies.
With copy=False, consume the view before the next detection. max_det defaults
to 300 (range 1 to 8400). Output is N x 6 float32 with pixel corners
x1, y1, x2, y2, confidence and zero-based COCO class ID.
  python3 fourspeed_mac.py --bench
  python3 fourspeed_mac.py --image sample_bus.jpg
USAGE

if grep -ralF '/Users/' "$out" || find "$out" -type l | grep -q .; then
  echo "Nonportable bundle contents" >&2
  exit 1
fi
# Preserve the shader's extended-attribute signature for Finder extraction.
ditto -ck --sequesterRsrc --keepParent "$out" "$stage/$name.zip"
if [[ -e "$runs/$name" ]]; then
  mv "$runs/$name" "$stage/previous"
fi
mv "$out" "$runs/$name"
mv "$stage/$name.zip" "$runs/$name.zip"
stat -f '%N %z bytes' "$runs/$name.zip"
shasum -a 256 "$runs/$name.zip"
