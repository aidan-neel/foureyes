#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
mkdir -p build
xcrun metal -std=metal3.0 -fno-fast-math -c kernels.metal -o build/kernels.air
xcrun metallib build/kernels.air -o build/fourspeed.metallib
xcrun clang++ -arch arm64 -Werror -std=c++17 -O3 -ffp-contract=off -fobjc-arc \
  -dynamiclib -install_name @rpath/fourspeed_metal.dylib \
  engine.mm coreml_engine.mm prepost.mm mpsgraph_engine.mm ../native/ir.cpp \
  -framework MetalPerformanceShadersGraph -framework MetalPerformanceShaders \
  -framework CoreML -framework CoreVideo -framework IOSurface -framework Accelerate \
  -framework Foundation -framework Metal \
  -o build/fourspeed_metal.dylib
