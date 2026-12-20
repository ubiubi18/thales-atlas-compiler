#!/usr/bin/env bash
# Build the pinned ggml CPU target twice in a disposable copy. No network access.
set -euo pipefail
test "$#" = 3 || { echo "Usage: bash graph.sh SOURCE.tgz GATE_12.bin NEW_OUTPUT_DIR" >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd -P)
archive=$1
gate=$2
dest=$3
test -f "$archive" && test -f "$gate" && test ! -e "$dest"
mkdir "$dest"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
source_dir=$work/source
build=$work/cpu
mkdir "$source_dir"
rev=590d8533858a8405274d12dac6016f5627b2ac6a
tar -tzf "$archive" | awk -F / -v root="llama.cpp-$rev" '$1!=root || /(^|\/)\.\.(\/|$)/ {bad=1} END{exit bad}'
tar -xzf "$archive" -C "$source_dir" --strip-components=1
python3 -B - "$source_dir" "$gate" <<'PY'
import sys,hashlib
from pathlib import Path
src=Path(sys.argv[1])/'ggml/src/ggml-cpu'
for path,want in [(src/'arch/arm/repack.cpp','d2f82a64ca161a39f38ae69e30d15305d646630846d986689014b692e97bc786'),
                  (src/'repack.cpp','d8ec338fbcbae88fcd62e3c830d9518d9470788572d7bff2f7a4494a21c4cbd0'),
                  (Path(sys.argv[2]),'d39ccadb07836d63a0b55040f37d194fad8b41aba4a07bf467fcd1e6341b8c35')]:
    if hashlib.sha256(path.read_bytes()).hexdigest()!=want:
        raise ValueError(f'wrong input {path.name}')
PY
(cd "$source_dir" && git apply --check "$here/candidate.patch")
cmake -S "$source_dir" -B "$build" \
    -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
    -DGGML_CPU_REPACK=ON -DGGML_CPU_ARM_ARCH=armv8-a \
    -DCMAKE_C_FLAGS=-mcpu=cortex-a72 -DCMAKE_CXX_FLAGS=-mcpu=cortex-a72 \
    -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_OPENMP=OFF -DGGML_METAL=OFF \
    -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF -DGGML_LLAMAFILE=OFF -DGGML_CCACHE=OFF \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_MTMD=OFF -DLLAMA_OPENSSL=OFF
for phase in before after; do
    if [[ $phase == after ]]; then
        (cd "$source_dir" && git apply "$here/candidate.patch")
    fi
    cmake --build "$build" --target ggml -j "${BUILD_JOBS:-2}"
    c++ -mcpu=cortex-a72 -march=armv8-a -O3 -std=c++17 -I"$source_dir/ggml/include" \
        -I"$source_dir/ggml/src" -I"$source_dir/ggml/src/ggml-cpu" "$here/tests/graph.cpp" \
        -L"$build/ggml/src" -lggml -lggml-cpu -lggml-base -pthread -ldl -o "$work/graph"
    "$work/graph" "$gate" >"$dest/graph-$phase.csv"
done
python3 -B "$here/tests/summary.py" "$dest"
