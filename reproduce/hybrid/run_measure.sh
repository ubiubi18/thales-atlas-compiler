#!/bin/bash
set -eu
hf="${HF_DIR:-hf}"
data="${TINY_DIR:-data}"
lib="$(cd "$hf/engine/llama-b13467" && pwd)"
clang++ -O3 -std=c++17 -Wall -Wextra -Wno-deprecated-declarations -I"$hf/include" src/measure.cpp -framework Accelerate -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o measure
export VECLIB_MAXIMUM_THREADS=1
models=("$hf"/stories15M.{F32,Q8_0,Q4_0,Q6_K}.gguf models/{Shared-F32,A-Q8,B-Q4,C-Thales,C-Uniform,C-Grid}.tac)
./measure "$data/holdout.txt" 32 5 results/holdout "${models[@]}" 2> results/timed.log
./measure cache/fresh.txt 64 0 results/fresh "${models[@]}" 2> results/fresh.log
