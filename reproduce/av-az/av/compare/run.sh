#!/usr/bin/env bash
# Run from the private AU scratch directory with its prepared libraries and model.
set -euo pipefail
tool_dir=$(cd "$(dirname "$0")" && pwd -P)
python3 -B - <<'PY'
import hashlib
with open('batch/compact.gguf','rb') as f:
    if hashlib.file_digest(f,'sha256').hexdigest()!='7ae21aae2c78d694f09d062935c9907e25e9da45c77a27840226e204686cb68d':
        raise ValueError('unexpected model')
PY
build_dir=$(mktemp -d)
trap 'rm -f "$build_dir/av"; rmdir "$build_dir"' EXIT
flags=(-Iinclude -Ikit/code -Iref/code -Iref/compact/code -O3 -std=c++17 -Wno-deprecated-declarations -pthread)
libs=(-Lbatch/lib -lllama -lggml -lggml-base)
if [[ $(uname) == Darwin ]]; then
    cxx=clang++
    flags+=(-mcpu=apple-m1)
    libs+=(-lggml-cpu -Wl,-rpath,"$PWD/batch/lib")
else
    cxx=g++
    flags+=(-mcpu=cortex-a72 -DATLAS_AU2_A72)
    export LD_LIBRARY_PATH="$PWD/batch/lib"
    libs+=(-l:libggml-cpu-armv8.0_1.so)
fi
"$cxx" "${flags[@]}" "$tool_dir/src/compare.cpp" "${libs[@]}" -o "$build_dir/av"
cd batch
"$build_dir/av"
