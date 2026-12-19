#!/usr/bin/env bash
# Private benchmark-only backend. No installed or release file is modified.
set -euo pipefail
pin=ef5421c58de4dc8a16d43b920701f5e83589621c
if [[ ! -d local-src/.git ]]; then
    git init -q local-src
    git -C local-src fetch -q --depth 1 https://github.com/ggml-org/llama.cpp.git "$pin"
    git -C local-src checkout -q --detach FETCH_HEAD
fi
[[ "$(git -C local-src rev-parse HEAD)" == "$pin" ]]
python3 - <<'PY'
from pathlib import Path
import subprocess
target='ggml/src/ggml-cpu/ggml-cpu.c'
p=Path('local-src')/target
base=subprocess.check_output(['git','-C','local-src','show','HEAD:'+target]).decode()
marker="static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT]"
assert base.count(marker)==1
source=base.replace(marker,marker.replace("const ",""))+"""
// Benchmark b13467. Only call at startup before constructing the model.
GGML_BACKEND_API void atlas_set_iq(ggml_vec_dot_t fn);
void atlas_set_iq(ggml_vec_dot_t fn) {
    type_traits_cpu[GGML_TYPE_IQ4_XS].vec_dot = fn;
}
"""
assert p.read_text() in (base,source)
p.write_text(source)
PY
cmake -S local-src -B cpu-build -DGGML_METAL=OFF -DGGML_NATIVE=ON -DGGML_ACCELERATE=ON -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build cpu-build --target ggml-cpu --parallel 4
mkdir -p matched
for f in lib/*.dylib; do
    if [[ $(basename "$f") != libggml-cpu* ]]; then ln -sfn "../$f" matched/; fi
done
for f in cpu-build/bin/libggml-cpu*.dylib; do cp -L "$f" "matched/$(basename "$f")"; done
nm -gU matched/libggml-cpu.dylib | grep _atlas_set_iq
