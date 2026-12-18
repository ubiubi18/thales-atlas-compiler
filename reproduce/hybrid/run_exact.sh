#!/bin/bash
set -eu
hf="${HF_DIR:-hf}"
data="${TINY_DIR:-data}"
lib="$(cd "$hf/engine/llama-b13467" && pwd)"
export VECLIB_MAXIMUM_THREADS=1
flags=(-DTAC_EXACT -O3 -std=c++17 -Wall -Wextra -framework Accelerate)
bash build_exact.sh
clang++ "${flags[@]}" src/infer.cpp -o infer_exact
clang++ "${flags[@]}" -Wno-deprecated-declarations -I"$hf/include" src/measure.cpp -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o measure_exact
models=("$hf"/stories15M.{F32,Q8_0,Q4_0}.gguf models/{A-Exact,B-Exact}.tac)
./measure_exact "$data/holdout.txt" 32 5 results/strict "${models[@]}" 2> results/strict.log
./measure_exact cache/fresh.txt 64 0 results/strict_fresh "${models[@]}" 2> results/strict_fresh.log
