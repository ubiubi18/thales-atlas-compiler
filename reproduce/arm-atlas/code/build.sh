#!/usr/bin/env bash
# Run in a scratch directory with kit, ref, include and lib as described in README.
set -euo pipefail
mkdir -p bin raw
flags=(-std=c++17 -O3 -Wall -Wextra -Wno-unused-function -Wno-deprecated-declarations -pthread -Iinclude -Iref/code -Iref/compact/code)
libs=(-L./lib -lllama -lggml -lggml-base)
if [[ $(uname -s) = Darwin ]]; then
    cxx=${CXX:-clang++}
    flags+=(-mcpu=apple-m1)
    if [[ ${MATCHED:-0} = 1 ]]; then
        libs=(-L./matched -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,@executable_path/../matched)
    else
        libs+=(-lggml-cpu -Wl,-rpath,@executable_path/../lib)
    fi
else
    cxx=${CXX:-g++}
    flags+=(-mcpu=cortex-a72)
    libs+=(-l:libggml-cpu-armv8.0_1.so '-Wl,-rpath,$ORIGIN/../lib')
    export LD_LIBRARY_PATH="$PWD/lib"
fi
"$cxx" "${flags[@]}" "kit/code/$1.cpp" "${libs[@]}" -o "bin/$1" "${@:2}"
