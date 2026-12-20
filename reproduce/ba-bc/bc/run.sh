#!/usr/bin/env bash
# Run in a private work directory with generated inputs.
set -euo pipefail
tool="$(cd "$(dirname "$0")" && pwd)"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) host=m1; cpu=apple-m1; compiler=clang++; hash=(shasum -a 256) ;;
  Linux-aarch64) host=pi4; cpu=cortex-a72; compiler=g++; hash=(sha256sum) ;;
  *) echo "ARM64 required" >&2; exit 1 ;;
esac
build() {
    "$compiler" -O3 -std=c++17 -ffp-contract=off -Wall -Wextra -mcpu="$cpu" "$tool/$1.cpp" -o "$1"
}
case "${1:-}" in
  check)
    "${hash[@]}" -c inputs.sha256
    build check
    nice -n 10 ./check > "$host-check.csv"
    ;;
  profile)
    [[ "$host" == m1 ]] || { echo "Use the Mac for profiling" >&2; exit 1; }
    "${hash[@]}" -c inputs.sha256
    build profile
    nice -n 10 ./profile > development.csv
    ;;
  primary)
    "${hash[@]}" -c inputs.sha256
    build bench
    nice -n 10 ./bench > "$host-trials.csv"
    mv primary.u32 "$host-primary.u32"
    ;;
  compact)
    "${hash[@]}" -c inputs.sha256
    "${hash[@]}" -c compact.sha256
    build check_compact
    ./check_compact
    mv compact-check.bin "$host-compact-check.bin"
    build follow
    nice -n 10 ./follow > "$host-follow.csv"
    mv follow.u32 "$host-follow.u32"
    ;;
  *) echo "Choose check, profile, primary or compact" >&2; exit 1 ;;
esac
