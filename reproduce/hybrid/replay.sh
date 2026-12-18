#!/bin/bash
# Optional reproduction from the pinned public sources on macOS ARM64.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
mode="${1:---full}"
if [[ "$mode" != --compact && "$mode" != --full ]]; then
    echo "Usage: bash replay.sh [--compact|--full]" >&2
    exit 2
fi
run="$(mktemp -d "$root/replay.XXXXXXXX")"
echo "Local reproduction directory $run"
cp -R "$root/src" "$run/src"
cp "$root"/{run_measure.sh,run_exact.sh,run_fitted.sh,run_live.sh,build_exact.sh,build_compact.sh,Start.command,demo.py} "$run/"
cd "$run"
mkdir cache models results hf data
export TINY_DIR="$run/data"
export HF_DIR="$run/hf"
export VECLIB_MAXIMUM_THREADS=1
(cd data && python3 ../src/prepare.py --download "$mode")
if [[ "$mode" == --full ]]; then
    python3 src/fresh.py data/tokenizer.bin data/holdout.txt > results/selection.txt
    cmp results/selection.txt "$root/results/selection.txt"
fi
python3 - "$mode" <<'PY'
from pathlib import Path
import json, hashlib, subprocess, sys
cfg=json.loads(Path('src/gguf.json').read_text())
for name,digest in cfg['files'].items():
    if sys.argv[1]=='--compact' and 'Q6_K' in name:continue
    url='https://huggingface.co/shibatch/stories-converted/resolve/'+cfg['revision']+'/'+name
    path=Path('hf')/name
    subprocess.run(['curl','-fsSL','--retry','2','--max-time','600',url,'-o',str(path)],check=True)
    if hashlib.file_digest(path.open('rb'),'sha256').hexdigest()!=digest:
        raise RuntimeError(f'Checksum failed: {path}')
PY
python3 src/extract.py hf data/stories15M.bin
if [[ "$mode" == --compact ]]; then
    bash build_exact.sh
    bash build_compact.sh
    echo "Ready for offline use in $run"
    exit 0
fi
flags=(-O3 -std=c++17 -Wall -Wextra -framework Accelerate)
for prog in table build infer; do clang++ "${flags[@]}" "src/$prog.cpp" -o "$prog"; done
./table data/stories15M.bin cache/table.dat
echo '8c7b46936b89feea1076e221a0cacf0208183334d2067ffe46f947eaee3a6892  cache/table.dat' | shasum -a 256 -c -
while read -r mode body name; do
    ./build "$mode" cache/table.dat data/tokenizer.bin "cache/$body" cache/F32 "models/$name.tac"
done > results/build.log <<'MODELS'
1 Q8_0 A-Q8
2 Q4_0 B-Q4
3 F32 C-Thales
4 F32 C-Uniform
5 F32 C-Grid
0 F32 Shared-F32
MODELS
(
    cd hf
    curl -fsSL --max-time 180 https://github.com/ggml-org/llama.cpp/releases/download/b13467/llama-b13467-bin-macos-arm64.tar.gz -o release.tar.gz
    echo '222cafe2982f0f5b51a3337e1fc2b88d4f314cb67a0616746c043ef41032e522  release.tar.gz' | shasum -a 256 -c -
    mkdir engine include
    tar -xzf release.tar.gz -C engine
    for f in include/llama.h ggml/include/ggml{,-alloc,-backend,-cpu,-opt}.h ggml/include/gguf.h; do
        curl -fsSL --max-time 60 "https://raw.githubusercontent.com/ggml-org/llama.cpp/b13467/$f" -o "include/${f##*/}"
    done
    shasum -a 256 -c "$root/headers.sha256"
)
bash run_measure.sh
clang++ "${flags[@]}" src/control.cpp -o control
./control data/stories15M.bin data/holdout.txt > results/control.csv
clang++ "${flags[@]}" src/probe.cpp -o probe
./probe data/stories15M.bin > results/probe.csv
python3 src/summarize.py
bash run_exact.sh
python3 src/fetch_tables.py
python3 - "$root/results/embeddings.json" <<'PY'
import json,sys
assert json.load(open(sys.argv[1]))==json.load(open("results/embeddings.json"))
PY
clang++ -O3 -std=c++17 -Wall -Wextra src/rows.cpp -o rows
python3 src/audit.py data/stories15M.bin
python3 src/groups.py data
cat results/holdout.csv results/fresh.csv results/rows.csv results/strict.csv results/strict_fresh.csv

bash run_fitted.sh
for prog in blocks hierarchy refine; do
    clang++ -O3 -std=c++17 -Wall -Wextra "src/$prog.cpp" -lz -o "$prog"
    python3 src/tables.py "$prog" data cache
done
bash run_live.sh
echo "Results and offline demo in $run"
