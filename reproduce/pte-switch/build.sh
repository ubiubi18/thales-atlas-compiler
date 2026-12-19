#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
flags=(-std=c++20 -Wall -Wextra -O3)
gcc -O3 -Wall -Wextra -c code/libpte_mmu.c -o upstream.o
g++ "${flags[@]}" -ffp-contract=off code/ranks.cpp -o ranks
g++ "${flags[@]}" code/pack.cpp -lz -o pack
g++ "${flags[@]}" -march=armv8-a+simd code/linux.cpp upstream.o -lz -o linux_bench
