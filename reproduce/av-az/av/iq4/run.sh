#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/check" "$tmp/corrected.inc"; rmdir "$tmp"' EXIT
python3 -B - "$tmp/corrected.inc" <<'PY'
from pathlib import Path
import sys
src=Path('src/arm.inc').read_text()
patch=Path('candidate.patch').read_text().splitlines()
edits=[(x[1:],y[1:]) for x,y in zip(patch,patch[1:]) if x.startswith('- ') and y.startswith('+ ')]
assert len(edits)==2
for old,new in edits:
    assert src.count(old)==1
    src=src.replace(old,new)
Path(sys.argv[1]).write_text(src)
PY
run_path() {
    "${CXX:-c++}" -std=c++17 -O3 -mcpu="$1" -I"$tmp" tests/check.cpp -o "$tmp/check"
    "$tmp/check"
}
case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) run_path cortex-a72; run_path apple-m1 | tail -n +2 ;;
  Linux-aarch64) run_path cortex-a72 ;;
  *) echo "Use a native ARM64 Mac or AArch64 Linux" >&2; exit 2 ;;
esac
