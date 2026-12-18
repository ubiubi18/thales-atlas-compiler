#!/bin/bash
set -euo pipefail
data="${TINY_DIR:-data}"
clang++ -O3 -std=c++17 -Wall -Wextra src/refine.cpp -lz -o refine
./refine stories15M "$data/stories15M.bin" 28 32000 288 F32
python3 src/pack.py models
clang++ -DTAC_EXACT -O3 -std=c++17 -Wall -Wextra -framework Accelerate -lz src/compact.cpp -o compact
