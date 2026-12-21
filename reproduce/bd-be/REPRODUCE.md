# Reproduce BD and BE

Run the following once for **a** (Qwen3-1.7B-Base) and once for **b** (Qwen3-4B-Base) in separate, private work directories. Use the same repository checkout on both devices. All model conversion, fitting, full quality panels, MLX checks and Metal timing use an Apple Silicon Mac. Both ARM64 CPUs run the C++17 reader. The Pi needs no MLX installation. See [rights and attribution](NOTICE.md).

## Mac environment and windows

Use the [AX pinned Metal environment](../av-az/ax/REPRODUCE.md#pinned-metal-environment) through extraction of the ParoQuant source. Stop before running AX's `inputs.py`. Its older model is unnecessary. Use Python 3.13 without `-O`. Allow about 60 GB of scratch space to retain both sets of sources, fitted alternatives and private features. Our Mac has 32 GB of unified memory. Use a fast local disk when possible.

In Bash at the repository root, activate that environment. Set `UPSTREAM` to the absolute path containing the extracted `paroquant` package and `SCRATCH` to a private, writable directory on a volume with enough space. Choose the tag in the first block. Keep this shell for all Mac steps for one model.

```bash
set -euo pipefail
umask 077
tag=a
: "${UPSTREAM:?Set UPSTREAM}" "${SCRATCH:?Set SCRATCH}"
ROOT="$PWD"
KIT="$ROOT/reproduce/bd-be"
BD="$KIT/bd"
BE="$KIT/be"
BB="$ROOT/reproduce/ba-bc/bb"
AX="$ROOT/reproduce/av-az/ax"
CASE="$(mktemp -d "$SCRATCH/qwen-$tag.XXXXXXXX")"
printf 'Use %s for this model\n' "$CASE"
cd "$CASE"
export PYTHONPATH="$BD:$BE:$UPSTREAM:$AX:$BB"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=4
python "$BD/fetch.py" "$tag"
python "$BD/windows.py"
python "$BD/specialize_case.py" "$tag"
clang++ -O3 -std=c++17 -mcpu=apple-m1 -ffp-contract=off -Wall -Wextra \
  -dynamiclib "$BB/sweep.cpp" -o sweep.dylib
```

The [downloader](bd/fetch.py) verifies the original [file identifiers](bd/models.json) and the shared [tokenizer hashes](../av-az/ax/inputs.py). Large files use SHA-256. Small files use Git blob IDs. `curl` fetches the pinned public files directly. The Python framework stays offline. A partial checkpoint download can resume by repeating the fetch. If verification fails, inspect the failed part before retrying.

[Window preparation](bd/windows.py) checks for overlap and verifies the recorded AX and BB digests. The same tokenization and offsets apply to both models. [Source specialization](bd/specialize_case.py) adapts the existing AX and BC readers in `generated/` without editing the older experiments. It stops on a missing or ambiguous source match.

## BD on the Mac

```bash
cd "$CASE"
python "$BD/seed.py" seed
python "$BD/seed.py" atlas
python "$BD/measure.py" atlas_guided
python "$BD/correct.py" atlas
python "$BD/measure.py" tied
python "$BD/seed.py" even
python "$BD/correct.py" even
python "$BD/correct.py" plain
python "$BD/measure.py" quality
shasum -a 256 develop.u32 > develop.sha256
bash "$KIT/native.sh" quality atlas_guided
bash "$KIT/native.sh" quality tied
bash "$KIT/native.sh" check
```

The first two calls produce four group-level conversions and choose between scaled and atlas layers by calibration loss. The two reference runs export 256 next-token choices and losses each for CPU validation. `correct.py atlas` also writes the common vocabulary codes used for the matched even and plain controls. Do that step before correcting either control. `quality` uses both WikiText-2 panels. Read [BD](bd/) for the calibration, loss and uncertainty definitions.

## BD on the Pi

Use a private working directory per model. The Pi in this study has 4 GB of RAM and a separate USB SSD. Put `cache/` on the SSD, especially for 4B. Copy the following private files from the Mac, following any symlinks and preserving the relative names.

* `generated/` and `case.txt`
* `atlas_guided.sha256`, `tied.sha256`, `develop.sha256` and exactly the files listed in them

Only transfer your own verified inputs. Keep generated binaries and model data outside Git. Set `PI_CASE` to the private Pi directory and run from the Pi checkout root in Bash.

```bash
set -euo pipefail
: "${PI_CASE:?Set PI_CASE}"
KIT="$PWD/reproduce/bd-be"
cd "$PI_CASE"
vcgencmd get_throttled
vcgencmd measure_temp
bash "$KIT/native.sh" quality atlas_guided
bash "$KIT/native.sh" quality tied
bash "$KIT/native.sh" check
vcgencmd measure_temp
vcgencmd get_throttled
```

`native.sh` uses Apple Clang with `-mcpu=apple-m1` or GCC with `-mcpu=cortex-a72`. The other flags are `-O3 -std=c++17 -ffp-contract=off -Wall -Wextra`. Each measured process runs one CPU thread at niceness 10. Run tests one at a time on each device. The native reader expects trusted, little-endian model files with intact offset indexes. It supports contexts up to 64 tokens.

On the Pi, case `b` uses `COLD_LAYERS=8` throughout. For each pass, the CPU reader [releases](bd/release.inc) full pages belonging to the last eight transformer layers after consuming them. The file is in layer order. The advice affects the benchmark’s own read-only mapping and backing file, and neither drops global caches nor changes swap policy. These reads are part of the measured work. This choice bounds the pressure on a shared 4 GB host. The 1.7B build and the Mac runs use zero cold layers.

For case `b`, run `COLD_LAYERS=8 bash "$KIT/native.sh" probe atlas_guided` before the two quality commands to reproduce our [eight one-position probes](bd/results/b/pi4-atlas_guided-probe-8.csv). We used these to verify the memory and input/output behavior, including the first cold start. We did not benchmark other eviction counts. Check available memory, storage speed and host activity on a different device before running the long panel. The Pi counters include storage traffic and system-wide swap activity.

Copy `pi4-atlas_guided.csv`, `pi4-tied.csv`, `pi4-atlas_guided.u32`, `pi4-tied.u32` and `pi4-check.csv` back to `$CASE` on the Mac. The `.u32` files are private. Compare both hosts with `python "$KIT/summary.py" quality`.

## BE on the Mac

```bash
cd "$CASE"
export VECLIB_MAXIMUM_THREADS=1
python "$BE/fit.py" teacher
python "$BE/fit.py" wide
printf '1.0 2 1.0 4\n' > policy.txt
shasum -a 256 develop.u32 index.u16 learned.u16 draft.bin > draft.sha256
bash "$KIT/native.sh" profile
python "$BE/fit.py" oracle
for kind in compact tiny; do
  mkdir "$kind"
  (
    cd "$kind"
    for item in cache generated case.txt original train.u32 train.f16 index.u16 sweep.dylib; do
      ln -s "../$item" "$item"
    done
    python "$BE/fit.py" "$kind"
  )
done
shasum -a 256 speed.u32 draft.bin learned.u16 policy.txt examples.bin \
    compact/plain.q4 compact/corrected.q4 tiny/corrected.q4 > cpu.sha256
bash "$KIT/native.sh" run
python "$BE/fit.py" metal
```

[BE](be/) uses the [BC teacher](../ba-bc/bc/teacher.py), [training procedure](../ba-bc/bc/train.py) and [compression](../ba-bc/bc/compact.py). The teacher downloads and verifies the training split. Keep the 4,096 prefixes, generated tokens and feature arrays private. The wide predictor supplies reference queries to the Mac Metal reader. All widths train independently and must produce the same gap list. The policy is frozen from BC. No policy selection uses either model's timed outputs.

## BE on the Pi and final comparison

Transfer `cpu.sha256` and exactly the files listed in it to `$PI_CASE`. Keep `tied.sha256` and its inputs from BD in place. The original weights and training panels are unnecessary on the Pi.

```bash
cd "$PI_CASE"
vcgencmd get_throttled
vcgencmd measure_temp
bash "$KIT/native.sh" run
vcgencmd measure_temp
vcgencmd get_throttled
```

Copy `pi4-trials.csv`, `pi4-usage.csv`, `pi4-reply.u32` and `pi4-compact-check.bin` to `$CASE`. Check the original file hashes before using data from the other host. On the Mac, run

```bash
cd "$CASE"
python "$BE/fit.py" check
python "$KIT/summary.py" bench
```

The harness compares whole responses before saving a single private greedy reply per window. It aborts on a disagreement. [Summary code](summary.py) checks coverage, work counters and order balance, recomputes paired intervals and compares those replies across devices. The independent MLX and NumPy checks have separate tolerances. The archived results describe one frozen run. Rebuilding with different kernels or libraries can change training, quantization decisions or borderline logits. Use one set of frozen model and predictor files across both CPUs.
