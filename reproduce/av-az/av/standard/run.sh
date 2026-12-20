#!/usr/bin/env bash
# Run from a fresh directory containing lib, arm.gguf and compact.gguf.
set -euo pipefail
tool=$(cd "$(dirname "$0")" && pwd -P)
case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) host=m1 ;;
    Linux-aarch64) host=pi4; export LD_LIBRARY_PATH="$PWD/lib" ;;
    *) echo "Use a 64-bit ARM Mac or a Raspberry Pi 4 with 64-bit Linux." >&2; exit 2 ;;
esac
out=$1
test ! -e "$out"
mkdir -p "$out"
python3 -B - "$tool/$host.sha256" <<'PY'
from pathlib import Path
import hashlib,sys
for record in Path(sys.argv[1]).read_text().splitlines():
    digest, filename=record.split('  ',1)
    with Path(filename).open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
            raise SystemExit('unexpected file '+filename)
print('Verified pinned GGUFs, launcher and runtime files.')
PY
if [[ $host = pi4 ]]; then
    sed -n '/^Features/{p;q;}' /proc/cpuinfo >"$out/features.txt"
fi
for model in arm compact; do
    echo "$host $model $(date -u +%T)"
    ./lib/llama-bench -m "$model.gguf" -t 1,2,3 -p 512 -n 128 -r 5 \
        -ngl 0 -dev none -nkvo 1 -nopo 1 -o json -oe md \
        >"$out/$model.json" 2>"$out/$model.log"
    python3 -B - "$out/$model.json" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))
assert len(x)==6 and all(len(r['samples_ns'])==5 for r in x)
print('Completed',len(x),'measurements with five repetitions each')
PY
done
echo "complete $(date -u +%T)"
