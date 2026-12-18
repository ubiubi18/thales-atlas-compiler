#!/bin/bash
set -euo pipefail
export VECLIB_MAXIMUM_THREADS=1
base="${1:-.}"
hf="${HF_DIR:-hf}"
data="${TINY_DIR:-data}"
lib="$(cd "$hf/engine/llama-b13467" && pwd)"
flags=(-O3 -std=c++17 -Wall -Wextra -framework Accelerate)
clang++ "${flags[@]}" src/build.cpp -o build
./build 6 "$base/cache/table.dat" "$data/tokenizer.bin" "$base/cache/F32" "$base/cache/F32" models/F-Learned.tac > results/fit_build.log
clang++ "${flags[@]}" -Wno-deprecated-declarations -I"$hf/include" src/measure.cpp -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o measure
models=("$hf"/stories15M.F32.gguf "$base"/models/{C-Thales,C-Uniform,C-Grid}.tac models/F-Learned.tac)
./measure "$data/holdout.txt" 32 5 results/fit "${models[@]}" 2> results/fit.log
./measure "$base/cache/fresh.txt" 64 0 results/fit_fresh "${models[@]}" 2> results/fit_fresh.log
cat results/fit_build.log results/fit.csv results/fit_fresh.csv
