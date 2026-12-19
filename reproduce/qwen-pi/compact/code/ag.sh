#!/bin/bash
set -euo pipefail
export LD_LIBRARY_PATH="$PWD/lib"
flags=(-Iinclude -Iref -O3 -mcpu=cortex-a72 -std=c++17 -Wall -Wextra -Wno-deprecated-declarations)
libs=(-L./lib -lllama -lggml -lggml-base)
both=(-DWITH_Q6 -DOPSQR_NEON -Wl,--export-dynamic-symbol=ggml_vec_dot_q4_K_q8_K -Wl,--export-dynamic-symbol=ggml_vec_dot_q6_K_q8_K)
sha256sum -c compact.sha256
vcgencmd get_throttled
if [[ "${1:-}" != --reuse ]]; then
    g++ "${flags[@]}" ref/runner.cpp "${libs[@]}" -o stock
    g++ "${flags[@]}" "${both[@]}" ref/runner.cpp "${libs[@]}" -o both
fi
g++ "${flags[@]}" code/micro.cpp "${libs[@]}" -l:libggml-cpu-armv8.0_1.so -o micro
for name in runner complete; do
    g++ "${flags[@]}" "${both[@]}" -Wl,--export-dynamic-symbol=ggml_vec_dot_iq4_xs_q8_K code/"$name".cpp "${libs[@]}" -o iq-"$name"
done
./micro >results/ag-micro.tsv
python3 ref/rotation.py compact/stock compact/both compact/iq-runner >results/ag.tsv
vcgencmd get_throttled
./iq-complete compact.gguf "The sun was" >example.txt
wc -c example.txt
