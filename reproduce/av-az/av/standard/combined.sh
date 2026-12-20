#!/usr/bin/env bash
# Run after run.sh using the same two verified files and the same libraries.
set -euo pipefail
out=$1
test -s "$out/compact.json" && test -s "$out/arm.json"
if [[ $(uname) = Linux ]]; then export LD_LIBRARY_PATH="$PWD/lib"; fi
batch=0
for model in compact arm arm compact; do
    batch=$((batch+1))
    file=$out/combined-$batch-$model
    test ! -e "$file.json"
    echo "start $batch $model $(date -u +%T)"
    ./lib/llama-bench -m "$model.gguf" -t 2 -p 0 -n 0 -pg 64,128 -pg 512,128 -r 3 \
        -ngl 0 -dev none -nkvo 1 -nopo 1 -o json -oe md \
        >"$file.json" 2>"$file.log"
    python3 -B - "$file.json" <<'PY'
import json,sys
x=json.load(open(sys.argv[1]))
assert [(r['n_prompt'],r['n_gen'],len(r['samples_ns'])) for r in x]==[(64,128,3),(512,128,3)]
PY
done
echo "combined complete $(date -u +%T)"
