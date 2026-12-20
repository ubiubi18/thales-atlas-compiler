#!/usr/bin/env bash
# Use the private AU backend, including both existing callbacks.
set -euo pipefail
case "${1:-}" in
    screen|live|worker|session|boundary) target=$1; shift ;;
    *) echo "expected screen, live, session, boundary or worker" >&2; exit 2 ;;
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
if [[ $target == worker ]]; then
    "$cxx" "${flags[@]}" -DATLAS_AU_HEAD -DATLAS_AU2 kit/code/local_worker.cpp "${libs[@]}" -o batch/bin/au2_worker
    exit 0
fi
"$cxx" "${flags[@]}" "kit/code/au2_$target.cpp" "${libs[@]}" -o "batch/bin/au2_$target"
cd batch
exec "bin/au2_$target" "$@"
