#!/usr/bin/env bash
# Run in a private scratch directory. The sole argument can override the
# location of the original codec when copying just this test to a second host.
set -euo pipefail
src="$(cd "$(dirname "$0")" && pwd)"
blocks="${1:-$src/../../blocks.cpp}"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) arch=-mcpu=apple-m1; lib=-dynamiclib ;;
  Linux-aarch64) arch=-mcpu=cortex-a72+crc; lib=-shared ;;
  *) echo 'This experiment targets the M1 Max or a 64-bit Pi 4 with CRC32' >&2; exit 1 ;;
esac
grep -q '^int main(' "$blocks"
sed '/^int main(/,$d' "$blocks" > tab1.hpp
flags=(-I. -O3 -std=c++17 "$arch" -fPIC -pthread -Wall -Wextra -Wno-unused-function)
build() {
    local name="$1"
    shift
    "${CXX:-c++}" "${flags[@]}" "$@" "$lib" "$src/decode.cpp" -o "$name.so"
    "${CXX:-c++}" "${flags[@]}" "$@" "$src/check.cpp" -o "check-$name"
    "./check-$name"
}

build tab1
if [[ "${AZ_FOLLOWUP:-0}" == 1 ]]; then
    build small -DAZ_SMALL_LOOKUP
    build loop -DAZ_REFILL_LOOP
    build combined -DAZ_SMALL_LOOKUP -DAZ_REFILL_LOOP
fi
