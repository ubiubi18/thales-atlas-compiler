#!/bin/bash
set -euo pipefail
data="${TINY_DIR:-data}"
flags=(-DTAC_EXACT -O3 -std=c++17 -Wall -Wextra -framework Accelerate)
clang++ "${flags[@]}" src/exact_table.cpp -o exact_table
./exact_table "$data/stories15M.bin" cache/exact.dat
clang++ "${flags[@]}" src/build.cpp -o pack_exact
./pack_exact 1 cache/exact.dat "$data/tokenizer.bin" cache/Q8_0 cache/F32 models/A-Exact.tac > results/strict_build.log
./pack_exact 2 cache/exact.dat "$data/tokenizer.bin" cache/Q4_0 cache/F32 models/B-Exact.tac >> results/strict_build.log
clang++ "${flags[@]}" src/exact_check.cpp -o exact_check
./exact_check "$data/stories15M.bin" > results/strict_check.log
