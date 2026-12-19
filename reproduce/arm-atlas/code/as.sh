#!/usr/bin/env bash
# Native single-thread CPU check and complete-model timing.
set -euo pipefail
mkdir -p bin raw
if [[ $(uname) = Darwin ]]; then
    cxx=clang++
    cpu=apple-m1
else
    cxx=g++
    cpu=cortex-a72
fi
case "${1:-}" in
    "") target=as_eval; data=as-native ;;
    --match) target=as_match; data=as-match ;;
    *) echo "expected no arguments or --match" >&2; exit 2 ;;
esac
"$cxx" -std=c++17 -mcpu="$cpu" -O3 -Wall -Wextra -Werror "kit/code/$target.cpp" -o "bin/$target"
"bin/$target" private/as >"raw/$data.csv"
