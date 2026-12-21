#!/usr/bin/env bash
# Run from a private workspace with frozen inputs and case-specific generated headers.
set -euo pipefail
tool="$(cd "$(dirname "$0")" && pwd)"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) host=m1; cpu=apple-m1; compiler=clang++; hash=(shasum -a 256) ;;
  Linux-aarch64) host=pi4; cpu=cortex-a72; compiler=g++; hash=(sha256sum) ;;
  *) echo "ARM64 required" >&2; exit 1 ;;
esac
tag="$(cat generated/case.txt)"
cold=0
if [[ "$host-$tag" == pi4-b ]]; then cold=${COLD_LAYERS:-8}; fi
[[ "$cold" =~ ^[0-9]+$ && "$cold" -lt 36 ]] || exit 1
compile() {
    "$compiler" -O3 -std=c++17 -ffp-contract=off -Wall -Wextra -mcpu="$cpu" \
        "-DCOLD_LAYERS=$cold" -Igenerated -I"$tool/bd" "$1" -o "$2"
}
case "${1:-}" in
  quality|probe)
    [[ "$2" == atlas_guided || "$2" == tied ]] || exit 1
    "${hash[@]}" -c "$2.sha256"
    compile "$tool/bd/verify.cpp" verify
    if [[ "$1" == probe ]]; then
        nice -n 10 ./verify "$2" probe > "$host-$2-probe-$cold.csv"
    else
        nice -n 10 ./verify "$2" > "$host-$2.csv"
        mv "$2-choices.u32" "$host-$2.u32"
    fi
    ;;
  check)
    "${hash[@]}" -c tied.sha256
    "${hash[@]}" -c develop.sha256
    compile generated/check.cpp check
    nice -n 10 ./check > "$host-check.csv"
    ;;
  profile)
    [[ "$host" == m1 ]] || exit 1
    "${hash[@]}" -c tied.sha256
    "${hash[@]}" -c draft.sha256
    compile generated/profile.cpp profile
    nice -n 10 ./profile > development.csv
    ;;
  run)
    "${hash[@]}" -c tied.sha256
    "${hash[@]}" -c cpu.sha256
    compile generated/check_compact.cpp check_compact
    ./check_compact
    mv compact-check.bin "$host-compact-check.bin"
    compile "$tool/be/bench.cpp" bench
    nice -n 10 ./bench "${2:-0}" "${3:-24}" > "$host-trials.csv"
    mv reply.u32 "$host-reply.u32"
    mv usage.csv "$host-usage.csv"
    ;;
  *) echo 'Use quality, probe, check, profile or run' >&2; exit 1 ;;
esac
