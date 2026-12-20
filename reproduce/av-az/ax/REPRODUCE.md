# Reproduce AX

Use a private working directory on an Apple Silicon Mac with Metal. The portable reader can use the generated files on a 64-bit Pi. The [external materials and notices](NOTICE.md) apply. Keep all work files and downloaded packages outside version control. Allow at least 12 GB of free storage and enough unified memory for several models at once. The measurement Mac has 32 GB. The Pi test needs only three packed models and the small verification arrays.

## Pinned Metal environment

Begin in `reproduce/av-az/ax` in Bash. The recorded Mac used Python 3.13, macOS 27.2.1, MLX and mlx-metal 0.33.0. We imported Z Lab's source tree directly. This small text-only example uses the upstream MLX backend without installing the vision or PyTorch backends.

```bash
set -euo pipefail
TOOL="$PWD"
WORK=$(mktemp -d)
printf 'Private AX files in %s\n' "$WORK"
cd "$WORK"
python3.13 -m venv env
. env/bin/activate
python -m pip install numpy==2.3.5 pyarrow==26.0.1 mlx==0.33.0 mlx-metal==0.33.0 \
  mlx-lm==0.32.2 transformers==5.27.1 tokenizers==0.23.3 rich==15.0.0 \
  safetensors==0.8.0 huggingface-hub==2.8.0
ref=9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1
curl -fsSL "https://codeload.github.com/z-lab/paroquant/tar.gz/$ref" -o paro.tar.gz
echo '9923bebbb4df3563fc3e18959551fc35b8ed34238bbd5c5e39b9220ca084ac87  paro.tar.gz' | shasum -a 256 -c -
mkdir upstream
tar -xzf paro.tar.gz -C upstream --strip-components=1 \
    "paroquant-$ref/paroquant" "paroquant-$ref/pyproject.toml" "paroquant-$ref/LICENSE"
export PYTHONPATH="$WORK/upstream"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false VECLIB_MAXIMUM_THREADS=1
python -B "$TOOL/inputs.py"
```

`inputs.py` uses curl for the pinned model and the validation and test splits. It checks Git blob IDs or SHA-256, tokenizes locally and checks [all window digests](results/inputs.csv). It adds no special tokens. The Hugging Face Python loader uses only the local files. If GitHub regenerates the source archive, verify the pinned tree independently before accepting a new archive digest.

## Conversion, inference and timing

Run these commands from the same directory and shell. Use the intermediate results generated in that directory. The scripts use MLX with its default GPU device. All four initial models come from one conversion. The refinement compares the same two choices at each block for each angle set.

```bash
python -B "$TOOL/convert.py"
python -B "$TOOL/runtime.py"
python -B "$TOOL/quality.py" check
python -B "$TOOL/select_blocks.py"
python -B "$TOOL/runtime.py" --guided
python -B "$TOOL/quality.py" test --guided
python -B "$TOOL/metal.py"
python -B "$TOOL/specialize.py"
python -B "$TOOL/oracle.py"
```

The first evaluation is diagnostic. Only the calibration inputs feed the two conversion scripts. `runtime.py` loads each interchange directory, checks its tensor inventory, writes an MLX cache and compares the cache with the live model. Standard ParoQuant loading of the interchange directory can also be exercised directly after conversion.

```bash
python -B - <<'PY'
from paroquant.inference.backends.mlx.load import load
from paroquant.inference.backends.mlx.modules import RotateQuantizedLinear
m, tokenizer, is_vision = load('atlas_guided', force_text=True)
assert not is_vision
assert sum(isinstance(x, RotateQuantizedLinear) for _,x in m.named_modules()) == 196
print(len(m.layers), tokenizer.eos_token_id)
PY
```

The `cache` directory contains the separate, frozen representation with an already quantized tied embedding. Load those files with `runtime.from_cache`. The specialized path is for inference after loading, with one constant angle per group and adjacent channel pairs. It intentionally rejects general rotation schedules. The reported byte counts cover the complete weights. Config sizes and tensors are given separately. Tokenizer assets, packages, the source model, KV cache, runtime buffers and test arrays are external. Neither file size nor a sum of array sizes estimates peak process memory.

## Native ARM cross-check

Use the Mac workspace above. For the Pi, use the same source checkout on the second host and a separate private working directory. Copy these generated inputs with the same relative names. No network service is required for the native tests.

- `cache/{plain,scaled,atlas_guided}.safetensors`
- `runtime.csv`, `guided-runtime.csv`, `bench.u32` and `verify.u32`
- `plain.ref`, `scaled.ref` and `atlas_guided.ref`

The following Bash commands expect `TOOL` to point at the source directory on the corresponding device. Use Python 3.11+ for the layout check. The Pi ran Python 3.12 and GCC 13.3. The Mac used Apple Clang 17. On a new shell in the source directory set `TOOL="$PWD"` before changing to the directory containing the files.

```bash
set -euo pipefail
python3 -B "$TOOL/layout.py"
if [[ $(uname) == Darwin ]]; then
    host=m1
    CXX=clang++
    CPU=apple-m1
else
    host=pi4
    CXX=g++
    CPU=cortex-a72
fi
"$CXX" -O3 -std=c++17 -Wall -Wextra -ffp-contract=off -mcpu="$CPU" "$TOOL/cpu.cpp" -o cpu
nice -n 10 ./cpu verify > "$host-verify.csv"
nice -n 10 ./cpu generate > "$host-cpu.csv"
cp cpu-private.u32 "$host-private.u32"
```

`layout.py` checks the private cache SHA-256 against the CSVs from the same run and verifies every tensor’s shape, type and offset. It writes one `.idx` file per model. The purpose-built reader trusts the local index and expects files from this converter. The CPU test uses serial prefill, a 64-position KV buffer and fixed-length greedy continuation. Strictly consecutive positions starting at zero reset logical state for each prompt.

To summarize both devices, return the Pi’s two CSVs and `pi4-private.u32` to the Mac workspace. Run the following in the original Python environment. The two private continuation files are used only for comparison. Single-host runs can pass just `m1` or `pi4`.

```bash
python -B "$TOOL/cpu_summary.py" m1 pi4
```

Only aggregate results should leave the private directory. The [published reference numbers](results/) include the device-specific trials, checksums and paired estimates. Library changes and floating-point rounding can change the best choice on close groups. A fresh conversion can therefore produce different weight digests.
