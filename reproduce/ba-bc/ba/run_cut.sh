#!/usr/bin/env bash
# Run in the directory containing the private files.
set -euo pipefail
tool="$(cd "$(dirname "$0")" && pwd)"
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) host=m1; cpu=apple-m1; compiler=clang++; hash=(shasum -a 256) ;;
  Linux-aarch64) host=pi4; cpu=cortex-a72; compiler=g++; hash=(sha256sum) ;;
  *) echo "ARM64 required" >&2; exit 1 ;;
esac
"$compiler" -O3 -std=c++17 -mcpu="$cpu" -ffp-contract=off -Wall -Wextra "$tool/cut.cpp" -o cut
"${hash[@]}" -c cut.sha256
nice -n 10 ./cut > "$host-cut.csv"
mv follow-chosen.u16 "$host-follow.u16"

"$compiler" -O3 -DBA_PACK -std=c++17 -mcpu="$cpu" -ffp-contract=off -Wall -Wextra "$tool/cut.cpp" -o packed
nice -n 10 ./packed > "$host-pack.csv"
cmp follow-chosen.u16 "$host-follow.u16"
mv follow-chosen.u16 "$host-pack.u16"
