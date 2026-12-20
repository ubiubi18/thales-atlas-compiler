#!/usr/bin/env bash
# Verify matching private files and time all three AX-compatible checkpoints.
set -euo pipefail
tool="$(cd "$(dirname "$0")" && pwd)"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) host=m1; cpu=apple-m1; compiler=clang++; hash=(shasum -a 256) ;;
  Linux-aarch64) host=pi4; cpu=cortex-a72; compiler=g++; hash=(sha256sum) ;;
  *) echo "ARM64 required" >&2; exit 1 ;;
esac
"${hash[@]}" -c native.sha256
"$compiler" -O3 -std=c++17 -ffp-contract=off -Wall -Wextra -mcpu="$cpu" "$tool/native.cpp" -o native
if [[ ${1:-primary} == tied ]]; then
    "${hash[@]}" -c tied.sha256
    nice -n 10 ./native tied
    mv tied-verify.csv "$host-tied-verify.csv"
    exit 0
fi
nice -n 10 ./native > "$host-cpu.csv"
mv verify.csv "$host-verify.csv"
mv answers.u32 "$host-private.u32"
