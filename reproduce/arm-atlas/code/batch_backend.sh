#!/usr/bin/env bash
set -euo pipefail
if [[ ! -d al-src/ggml ]]; then
    pin=ef5421c58de4dc8a16d43b920701f5e83589621c
    mkdir -p al-src
    if [[ ! -d local-src/.git ]]; then
        git init -q local-src
        git -C local-src fetch -q --depth 1 https://github.com/ggml-org/llama.cpp.git "$pin"
    fi
    git -C local-src archive "$pin" ggml | tar xf - -C al-src
fi
python3 kit/code/batch_backend.py
opts=(-DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=ON -DGGML_METAL=OFF -DCMAKE_BUILD_TYPE=Release)
jobs=4
if [[ $(uname) = Darwin ]]; then
    opts+=(-DGGML_NATIVE=ON -DGGML_ACCELERATE=ON)
else
    jobs=2
    opts+=(-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8-a -DGGML_BACKEND_DL=ON)
fi
cat >al-src/CMakeLists.txt <<'CMAKE'
cmake_minimum_required(VERSION 3.18)
project(AtlasBatch C CXX ASM)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
add_subdirectory(ggml)
CMAKE
cmake -S al-src -B al-cpu "${opts[@]}"
cmake --build al-cpu --target ggml-cpu --parallel "$jobs"
mkdir -p batch/lib batch/bin
for f in lib/libggml-base* lib/libggml.* lib/libllama.*; do
    if [[ -f $f ]]; then ln -sfn "../../$f" batch/lib/; fi
done
ln -sfn ../compact.gguf batch/compact.gguf
if [[ $(uname) = Darwin ]]; then
    for f in al-cpu/bin/libggml-cpu*.dylib; do cp -L "$f" "batch/lib/$(basename "$f")"; done
else
    cp al-cpu/bin/libggml-cpu.so batch/lib/libggml-cpu-armv8.0_1.so
fi
