#!/bin/bash
set -euo pipefail
flags=(-Iinclude -O3 -mcpu=cortex-a72 -std=c++17 -Wall -Wextra -Wno-deprecated-declarations)
libs=(-L"$PWD/lib" -Wl,-rpath,"$PWD/lib" -lllama -lggml -lggml-base)
g++ "${flags[@]}" code/micro.cpp "${libs[@]}" -l:libggml-cpu-armv8.0_1.so -o micro
g++ "${flags[@]}" code/runner.cpp "${libs[@]}" -o stock
g++ "${flags[@]}" -DOPSQR_NEON code/runner.cpp "${libs[@]}" -Wl,--export-dynamic-symbol=ggml_vec_dot_q4_K_q8_K -o neon
g++ "${flags[@]}" code/complete.cpp "${libs[@]}" -Wl,--export-dynamic-symbol=ggml_vec_dot_q4_K_q8_K -o complete
both=(-DOPSQR_NEON -DWITH_Q6 -Wl,--export-dynamic-symbol=ggml_vec_dot_q4_K_q8_K -Wl,--export-dynamic-symbol=ggml_vec_dot_q6_K_q8_K)
g++ "${flags[@]}" "${both[@]}" code/runner.cpp "${libs[@]}" -o both
g++ "${flags[@]}" code/probe.cpp "${libs[@]}" -l:libggml-cpu-armv8.0_1.so -o probe
g++ "${flags[@]}" -DOPSQR_NEON -DWITH_HEAD code/runner.cpp "${libs[@]}" -Wl,--export-dynamic-symbol=ggml_vec_dot_q4_K_q8_K -o head4
g++ "${flags[@]}" "${both[@]}" -DWITH_HEAD code/runner.cpp "${libs[@]}" -o head6
g++ "${flags[@]}" code/replay.cpp "${libs[@]}" -l:libggml-cpu-armv8.0_1.so -o replay
g++ "${flags[@]}" "${both[@]}" code/complete.cpp "${libs[@]}" -o complete-both
g++ "${flags[@]}" "${both[@]}" -DWITH_HEAD code/complete.cpp "${libs[@]}" -o complete-head6
