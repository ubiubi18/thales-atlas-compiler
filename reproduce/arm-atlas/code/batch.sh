#!/usr/bin/env bash
set -euo pipefail
flags=(-Iinclude -Iref/code -Iref/compact/code -O3 -std=c++17 -Wall -Wextra -Wno-unused-function -Wno-deprecated-declarations -pthread)
libs=(-Lbatch/lib -lllama -lggml -lggml-base)
if [[ $(uname) = Darwin ]]; then
    cxx=clang++
    flags+=(-mcpu=apple-m1)
    libs+=(-lggml-cpu -Wl,-rpath,@executable_path/../lib)
else
    cxx=g++
    export LD_LIBRARY_PATH="$PWD/batch/lib"
    flags+=(-mcpu=cortex-a72)
    libs+=(-l:libggml-cpu-armv8.0_1.so)
fi
src=batch
case "${1:-}" in
    --greedy) src=greedy; shift ;;
    --four) src=four; shift ;;
    --local) src=local_worker; shift ;;
    --local-bench) src=local_bench; shift ;;
esac
"$cxx" "${flags[@]}" "kit/code/$src.cpp" "${libs[@]}" -o "batch/bin/$src"
if [[ "$src" != local_worker ]]; then (cd batch && "bin/$src" "$@"); fi
