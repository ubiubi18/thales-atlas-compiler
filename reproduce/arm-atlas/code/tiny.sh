#!/usr/bin/env bash
set -euo pipefail
mkdir -p bin raw
if [[ $(uname) = Darwin ]]; then
    cxx=clang++
    cpu=apple-m1
else
    cxx=g++
    cpu=cortex-a72
fi
"$cxx" -std=c++17 -mcpu="$cpu" -O3 -Wall -Wextra -Werror "kit/code/$1.cpp" -o "bin/$1"
"bin/$1" private/models >"raw/$1.csv"
