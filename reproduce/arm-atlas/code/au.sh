#!/usr/bin/env bash
# Use only the private backend made with au_backend.py and batch_backend.sh.
set -euo pipefail
mode=${1:?expected screen, live, capacity, worker, as-head or as-head64}
shift
case "$mode" in
    screen|live|capacity|worker|as-head|as-head64) ;;
    *) echo "expected screen, live, capacity, worker, as-head or as-head64" >&2; exit 2 ;;
esac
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
if [[ $mode == worker ]]; then
    "$cxx" "${flags[@]}" -DATLAS_AU_HEAD kit/code/local_worker.cpp "${libs[@]}" -o batch/bin/au_worker
    exit 0
fi
source_file="au_$mode.cpp"
if [[ $mode == as-head* ]]; then source_file=as_head.cpp; fi
if [[ $mode == as-head64 ]]; then flags+=(-DAS_HEAD_PILOT); fi
"$cxx" "${flags[@]}" "kit/code/$source_file" "${libs[@]}" -o "batch/bin/au_$mode"
cd batch
exec "bin/au_$mode" "$@"
