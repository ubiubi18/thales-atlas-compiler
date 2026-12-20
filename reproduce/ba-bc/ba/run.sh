#!/usr/bin/env bash
# Run in the directory containing the private files.
set -euo pipefail
tool="$(cd "$(dirname "$0")" && pwd)"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) host=m1; cpu=apple-m1; compiler=clang++; hash=(shasum -a 256) ;;
  Linux-aarch64) host=pi4; cpu=cortex-a72; compiler=g++; hash=(sha256sum) ;;
  *) echo "ARM64 required" >&2; exit 1 ;;
esac
"$compiler" -O3 -std=c++17 -mcpu="$cpu" -ffp-contract=off -Wall -Wextra "$tool/bench.cpp" -o evaluate
"${hash[@]}" -c inputs.sha256
"${hash[@]}" -c trial.sha256
models=()
while IFS=, read -r file _; do
    if [[ "$file" != model ]]; then models+=("${file%.ba}"); fi
done < models.csv
nice -n 10 ./evaluate "${models[@]}" > "$host-trials.csv"
mv chosen.u16 "$host-chosen.u16"
