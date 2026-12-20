# Reproduce AW

Use a fresh private directory. The [notices](NOTICE.md) identify all upstream materials and terms. Mac calibration used Python 3.13 and NumPy 2.3.5. The Pi used Python 3.12 and NumPy 2.2.6. A complete run on one host is possible. For an exact cross-host check, use one conversion and transfer those packed files privately to the second device. The native reader expects little-endian ARM64 and the specified checkpoint.

## 1. Conversion and dense numerical oracle

From this checkout’s `reproduce/av-az/aw` directory in Bash, with `curl`, a C++17 compiler and Python installed, run the following. Choose a working volume with at least 1 GB free. The first call downloads the public model, tokenizer and dataset rows.

```bash
set -euo pipefail
TOOL="$PWD"
WORK=$(mktemp -d)
printf 'Private files in %s\n' "$WORK"
cd "$WORK"
python3 -m venv env
. env/bin/activate
if [[ $(uname) == Darwin ]]; then
    python3 -m pip install numpy==2.3.5
    export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
else
    python3 -m pip install numpy==2.2.6
    export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
fi
python3 -B "$TOOL/panels.py" .
python3 -B "$TOOL/build.py" .
python3 -B "$TOOL/evaluate.py" . initial
python3 -B "$TOOL/panels.py" . --confirm
python3 -B "$TOOL/refine.py" .
python3 -B "$TOOL/coupling.py" .
python3 -B "$TOOL/coupling.py" . --measure
python3 -B "$TOOL/evaluate.py" . confirmation --confirm
python3 -B "$TOOL/scalar_search.py" .
python3 -B "$TOOL/panels.py" . --replicate
python3 -B "$TOOL/evaluate.py" . replication --replicate
python3 -B "$TOOL/native.py" --references confirmation .
```

The frozen panels are verified by SHA-256 of little-endian unsigned 16-bit token IDs. Filter for ASCII before encoding at most the first 600 characters. Keep 64 tokens, excluding any prefix already selected. Start each run with BOS ID 1. The calibration input has 64 stories. Validation starts at offsets 1200, 2400 and 3800. The expected [initial](results/panels.csv), [second](results/confirm.csv) and [third](results/replicate.csv) splits are included. A change to the source rows stops the experiment.

`build.py` and `refine.py` have access only to the initial calibration panel in their model-selection code. `coupling.py --measure` is a read-only diagnostic on frozen choices. `scalar_search.py` uses the calibration set exclusively. Software and BLAS differences can affect the last bits of intermediate activation moments. Check [initial](results/packs.csv), [refined](results/refined-packs.csv), [control](results/control-packs.csv) and [scalar search](results/scalar-pack.csv) digests before treating two builds as identical.

## 2. Direct packed inference

Still inside `WORK`, run the matching branch.

```bash
if [[ $(uname) == Darwin ]]; then
    host=m1
    clang++ -O3 -std=c++17 -ffp-contract=off -mcpu=apple-m1 "$TOOL/native.cpp" -o native
    ./native > "$host-native.csv"
else
    host=pi4
    g++ -O3 -std=c++17 -ffp-contract=off -mcpu=cortex-a72 "$TOOL/native.cpp" -o native
    nice -n 10 ./native > "$host-native.csv"
fi
python3 -B "$TOOL/native.py" native-summary.csv "$host-native.csv"
```

The three `.ref` files contain private next-token IDs and per-position loss from the dense scorer. They provide a numerical check against the NEON reader. It checks all 64 positions, including vocabulary scores needed for loss, counts top-1 differences and stops if the maximum loss error reaches 0.005 nats. It does not assert equality of every logit.

The reported Mac run performed all conversion and dense scoring. For the reported Pi evaluation, the same files were used with a private NumPy installation. The Pi repeated the full initial and replication panels and ran the three direct readers on the designated subset of the second panel. The Pi had the same private `.ref` files as the Mac. The two hosts evaluate the same observations. We count each story once when estimating uncertainty. Raw timing CSVs contain aggregate metrics only.

## 3. Optional checks

To compare actual top-1 decisions on two hosts, export these two directories on each host. Copy the Mac directories to a private location on the Pi as `m1-initial` and `m1-replication` before running the comparisons on the Pi.

```bash
python3 -B "$TOOL/agreement.py" initial local-initial
python3 -B "$TOOL/agreement.py" replication local-replication
# On the Pi with both sets available
python3 -B "$TOOL/agreement.py" m1-initial local-initial --compare first-agreement.csv
python3 -B "$TOOL/agreement.py" m1-replication local-replication --compare replicate-agreement.csv
```

For the additional spectral controls run the first step once in the conversion workspace. The second step requires `replicate.u16`, the three new packed files, `spectrum-packs.csv`, and the original `replication` output directory on each scoring host.

```bash
python3 -B "$TOOL/spectrum.py" .
python3 -B "$TOOL/spectrum.py" . --replication replication
```

Inspect `replication/spectrum.csv` and `replication/spectrum-paired.csv`. The first step also emits the energy fraction carried by the top eight directions of each input moment matrix. The second step uses the original pair-only and full model controls saved as private NumPy arrays.

Regenerate the native table on any host with NumPy from the small tracked results.

```bash
python3 -B "$TOOL/native.py" checked-native.csv \
    "$TOOL/results/m1-native.csv" "$TOOL/results/pi4-native.csv"
```

To reproduce the two input tables from Qwen3-8B, use another fresh subdirectory and the [pinned sample fetcher](../../pte-switch/code/fetch_weights.py). It requests eight 96 MiB tensors. Review its [notice](../../pte-switch/NOTICE.md) first. Normal evaluation does not require this download.

```bash
mkdir qwen-tables
(cd qwen-tables && python3 -B "$TOOL/../../pte-switch/code/fetch_weights.py")
python3 -B "$TOOL/refit.py" qwen-tables/inputs
```

The reported refit checked all 16 FP32 constants exactly. Each source matrix contributes 32 full rows, starting at row 192 and stepping by 384. Each group uses a rounded FP16 mean and RMS. The scalar and polar fits start at their best uniform spacings on the specified grid and run 50 weighted one-dimensional Lloyd updates.

Keep model files, corpora, token arrays, NumPy outputs and reference files out of the checkout.
