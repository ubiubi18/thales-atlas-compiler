# Reproduce BB

Use the [AX private Mac workspace](../../av-az/ax/REPRODUCE.md) from this checkout, through the guided runtime export. Its [notices](NOTICE.md) apply. The inputs needed below are the original pinned Qwen3 directory, the two WikiText parquet files, the AX token panels and four MLX caches. The scripts use the same Python environment, MLX backend and Z Lab source revision as AX. No package installation is required on the Pi. Keep all generated data outside the repository.

## Prepare, fit, validate and freeze

Start at the repository root with `AX` set to the absolute path of the private AX workspace, including `upstream`, and its Python environment active. Use Bash. The recorded Mac had an M1 Max, 32 GB, macOS 27.2.1, Apple Clang 17, Python 3.13, MLX 0.33.0 and NumPy 2.3.5 linked to Accelerate. The new files need roughly 4 GB in addition to AX. Leave headroom for temporary allocations.

```bash
set -euo pipefail
: "${AX:?Set AX to the AX work directory}"
ROOT="$PWD"
TOOL="$ROOT/reproduce/ba-bc/bb"
BB="$(mktemp -d)"
cd "$BB"
printf 'Private BB files in %s\n' "$BB"
export PYTHONPATH="$AX/upstream:$ROOT/reproduce/av-az/ax"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
mkdir cache
for x in original cal.u32 check.u32 test.u32 bench.u32 wiki-validation.parquet wiki-test.parquet; do
    ln -s "$AX/$x" "$x"
done
for x in plain atlas_guided scaled even_guided; do
    ln -s "$AX/cache/$x.safetensors" "cache/$x.safetensors"
done
clang++ -O3 -std=c++17 -mcpu=apple-m1 -ffp-contract=off -Wall -Wextra -dynamiclib "$TOOL/sweep.cpp" -o sweep.dylib
python -B "$TOOL/panels.py"
python -B "$TOOL/check_sweep.py"
python -B "$TOOL/build.py" atlas_guided
python -B "$TOOL/evaluate.py" check
python -B "$TOOL/oracle.py"
```

[panels.py](panels.py) verifies the upstream hashes, the original AX token arrays and disjoint offsets for the new windows. [check_sweep.py](check_sweep.py) compares code decisions to explicit residuals for all sixteen levels, including negative and zero scales and both local and full covariance. [build.py](build.py) reads calibration and diagnostic validation inputs. Diagnostic loss is logged separately and never used by the rounding step. [evaluate.py](evaluate.py) saves the minimum validation negative log-likelihood among six candidates in `choice.csv`. The original run selected `ridge3`. Rebuild all dependent files using your own results if compiler, BLAS or framework differences change the decision or hashes.

## Test the selected setting and controls

In the same Mac shell run the following. The `local3` control matches the selected penalty and iteration count of the reported run but limits interactions to 64 channels. All other starting checkpoints receive the selected full rule. The vocabulary follow-up uses an independent test panel and leaves the primary weights unchanged.

```bash
best=$(sed -n '2s/,.*//p' choice.csv)
python -B "$TOOL/build.py" atlas_guided --method local3
for source in plain scaled even_guided; do
    python -B "$TOOL/build.py" "$source" --method "$best"
done
python -B "$TOOL/evaluate.py" fresh
python -B "$TOOL/evaluate.py" test
python -B "$TOOL/tied.py"
python -B "$TOOL/shared.py"
python -B "$TOOL/speed.py"
bash "$TOOL/run.sh"
bash "$TOOL/run.sh" tied
```

The timing scripts can run in either order. Run them one at a time on the same host and keep other workloads light. `speed.py` uses AX’s specialized adjacent-pair kernels on the Mac GPU, validates full logits and uses 24 prompt tokens and 32 generated tokens. The CPU timing harness uses the AX ARM reader, 8 prompt tokens and 16 generated tokens. Both continue through any EOS token for a fixed workload. A cold load, file checksum verification and the oracle checks are outside the timed regions.

## Pi 4 and paired checks

Use a second checkout on 64-bit Linux. Copy the Mac’s `native.sha256` and `tied.sha256` and every file listed in them to an empty private work directory on the Pi. Preserve the relative names, copying actual files behind symlinks. The archive here publishes only the [primary](results/native.sha256) and [vocabulary](results/tied.sha256) manifests, [oracle summary](results/oracle.csv) and aggregate results. The generated index and weight files are trusted pairs, covered by the same checksums. The recorded Pi used an ARM Cortex-A72 and GCC 13.3.

Starting at the Pi checkout root with `BB` pointing to the private Pi work directory, run

```bash
set -euo pipefail
TOOL="$PWD/reproduce/ba-bc/bb"
cd "$BB"
vcgencmd get_throttled
vcgencmd measure_temp
bash "$TOOL/run.sh"
bash "$TOOL/run.sh" tied
vcgencmd get_throttled
vcgencmd measure_temp
```

Copy `pi4-verify.csv`, `pi4-tied-verify.csv`, `pi4-cpu.csv` and `pi4-private.u32` back to the original private Mac directory. In the original Mac shell run

```bash
cd "$BB"
python -B "$TOOL/summary.py" --compare
```

To audit just the public matrix totals, CPU measurements and quality aggregates, set `PYTHONPATH` to the repository’s `reproduce/av-az/ax` directory, copy [results/](results/) to scratch space, change into that copy and run `python3 -B "$TOOL/summary.py"` without `--compare`. The cross-device token comparison needs the private sequences. Keep all model files, predictions, passages, caches, downloaded sources, tokenizer and calibration files private.
