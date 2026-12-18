#!/bin/bash
set -euo pipefail
export VECLIB_MAXIMUM_THREADS=1
flags=(-DTAC_EXACT -O3 -std=c++17 -Wall -Wextra -framework Accelerate -lz)
clang++ "${flags[@]}" src/compact.cpp -o compact
clang++ "${flags[@]}" src/live.cpp -o live
base="${1:-.}"
data="${TINY_DIR:-data}"
python3 src/pack.py "$base/models"
./live "$base/models" "$data/holdout.txt" "$base/cache/fresh.txt" > results/live_check.csv
cat results/live_check.csv results/live.csv
