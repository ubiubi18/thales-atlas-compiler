#!/usr/bin/env bash
# Run in the private experiment directory on either little-endian ARM64 host.
set -euo pipefail
mkdir -p bin raw
case "${1:-}" in
    bench|score|compact|generate|output|output-score) action=$1 ;;
    *) echo "expected bench, score, compact, generate, output or output-score" >&2; exit 2 ;;
esac
if [[ $(uname) = Darwin ]]; then
    cxx=clang++
    cpu=apple-m1
else
    cxx=g++
    cpu=cortex-a72
fi
target=as2
args=("$action" private/as2)
if [[ $action == compact || $action == generate ]]; then
    target=as2_compact
    args=(private/as2)
    if [[ $action == generate ]]; then args+=(generate); fi
elif [[ $action == output || $action == output-score ]]; then
    target=as2_output
    if [[ $action == output ]]; then args=(bench private/as2); else args=(score private/as2); fi
fi
"$cxx" -std=c++17 -mcpu="$cpu" -O3 -Wall -Wextra -Werror "kit/code/$target.cpp" -o "bin/$target"
"bin/$target" "${args[@]}" >"raw/as2-$action.csv"
