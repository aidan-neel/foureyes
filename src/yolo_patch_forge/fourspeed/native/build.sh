#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "$0")"
export TMPDIR="$PWD"
packages="$(realpath ../../../../.venv/lib/python3.12/site-packages)"
cu="$packages/nvidia/cu13"
dn="$packages/nvidia/cudnn"
g++ -std=c++20 -O3 -fPIC -shared -Wall -Wextra -Wno-deprecated-declarations \
  -I"$cu/include" -I"$dn/include" -I"$packages/triton/backends/nvidia/include" \
  -DCUDA_HEADERS="\"$cu/include\"" -DCRT_HEADERS="\"$packages/triton/backends/nvidia/include\"" \
  api.cpp ir.cpp arena.cpp nvrtc_kernels.cpp cudnn_ops.cpp autotune.cpp executor.cpp \
  -L"$cu/lib" -L"$dn/lib" -Wl,--disable-new-dtags,-rpath,"$cu/lib:$dn/lib" -Wl,-z,defs \
  -l:libcublas.so.13 -l:libcudnn.so.9 -l:libnvrtc.so.13 -l:libcudart.so.13 -lcuda -o fourspeed_engine.so
