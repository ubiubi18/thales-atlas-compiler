# Reproduce AY

The [notices](NOTICE.md) apply before any downloads. Use a private workspace on the Mac. The converter reuses this repository’s Accelerate code and the target and draft readers use ARM64 NEON. Only the Mac constructs the auxiliary heads. No model or corpus is included in this repository.

## Prepare the models and panels

First run [AW conversion and panels](../aw/REPRODUCE.md) through the steps that produce `cd_guided.aw` and `replicate.u16`. Keep the AW scratch directory available. Use the same Python environment with NumPy 2.3.5. Begin in this checkout’s `reproduce/av-az/ay` directory in Bash. Set `AW` to that private AW directory.

```bash
set -euo pipefail
TOOL="$PWD"
: "${AW:?Set AW to the private AW data directory}"
WORK=$(mktemp -d)
printf 'Private AY files in %s\n' "$WORK"
cd "$WORK"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ln -s "$AW/original.bin" original.bin
ln -s "$AW/replicate.u16" replicate.u16
ln -s "$AW/cd_guided.aw" draft.aw
mkdir counts
(cd counts && python3 -B "$TOOL/../../stories15m/prepare.py" --download)
ln -s counts/counts.txt counts.txt
python3 -B "$TOOL/prepare.py"
python3 -B "$TOOL/oracle.py"
clang++ -O3 -std=c++17 -mcpu=apple-m1 "$TOOL/build.cpp" -framework Accelerate -o build
./build > heads.csv
shasum -a 256 *.head > heads.sha256
python3 -B "$TOOL/view_inputs.py"
```

The checked [inputs](results/inputs.csv) include the 110M target, generated draft, training counts and first prompts. The second sample uses [these digests](results/views.sha256). [Head sizes](results/heads.csv) include a 24-byte identifier and dimension header. [File checksums](results/heads.sha256) are fingerprints of the Mac build. The six-field residual centers depend on Accelerate and the standard library’s shuffle implementation. Use the same private head files on both machines for a direct comparison. The target and draft files must be trusted local inputs with the indicated architecture.

## Run on both machines

For the second device, use the same source checkout and a private copy of `target.bin`, `draft.aw`, `*.head`, `heads.csv`, `heads.sha256`, `oracle.u16`, `oracle.ref`, `prompts.u16`, `probe.u16`, `views.u16`, `tied.ids` and `views.sha256`. The Pi needs no framework or BLAS package. In a fresh shell, set `TOOL="$PWD"` while in this checkout’s `reproduce/av-az/ay` directory, then switch to the private data directory. On the Mac the variables above are already set.

```bash
set -euo pipefail
if [[ $(uname) == Darwin ]]; then
    CXX=clang++
    CPU=apple-m1
    tag=m1
    shasum -a 256 -c heads.sha256
    shasum -a 256 -c views.sha256
else
    CXX=g++
    CPU=cortex-a72
    tag=pi4
    sha256sum -c heads.sha256
    sha256sum -c views.sha256
fi
for name in verify probe decode views; do
    "$CXX" -O3 -std=c++17 -ffp-contract=off -Wall -Wextra -mcpu="$CPU" \
        "$TOOL/$name.cpp" -o "$name"
done
nice -n 10 ./verify > "$tag-verify.csv"
nice -n 10 ./probe > "$tag-probe.csv"
nice -n 10 ./decode > "preliminary-$tag.csv"
cp verified.u16 initial-private.u16
nice -n 10 ./decode > "$tag-decode.csv"
cmp initial-private.u16 verified.u16
cp verified.u16 "$tag-verified.u16"
nice -n 10 ./views > "$tag-views.csv"
cp views-private.u16 "$tag-views.u16"
```

The first decode pass in the original experiment used the same algorithm with a concrete output-head type. Extracting the loop into [greedy.hpp](greedy.hpp) for the tied-table study changed the compiler output. We retained the preliminary results and repeated the main panel with the shared implementation. The published command uses the final version for both passes. Verification compares the underlying answers, including the warm-up. Timings and the first pass’s machine code can differ.

## Summaries

Back in the Mac workspace, copy the five Pi CSVs and its two private `pi4-*.u16` continuation files into the working directory. Then run the following.

```bash
python3 -B "$TOOL/summary.py" m1 pi4
```

For one host pass only `m1` or `pi4`. The [summarizer](summary.py) verifies the balanced trial orders, proposal and verification counts, prompt classes, batch checks and equality with the same-host greedy answers. The cross-device check reads 512 greedy IDs per timed panel on each host. Only counts, timings, file sizes and digests belong in the repository. Keep the model files, prompt and generated token arrays, reference predictions and private build directory local.

## Matched-budget five-factor test

After generating the two previous panels, use the same Mac working directory, `TOOL` variable and NumPy environment.

```bash
python3 -B "$TOOL/weight_inputs.py"
shasum -a 256 -c weighting.sha256
```

Copy only the two new files `weighting.u16` and `weighting.sha256` to the same private Pi workspace containing the heads and draft. Keep the token panel private. In each host’s shell with `CXX`, `CPU`, `TOOL` and `tag` set as above, run

```bash
if [[ $(uname) == Darwin ]]; then
    shasum -a 256 -c weighting.sha256
else
    sha256sum -c weighting.sha256
fi
"$CXX" -O3 -std=c++17 -ffp-contract=off -Wall -Wextra -mcpu="$CPU" \
    "$TOOL/weighting.cpp" -o weighting
nice -n 10 ./weighting > "$tag-weighting.csv"
```

The input [fingerprint](results/weighting.sha256) identifies the panel. The selector checks the shared and gated heads, all 4,096 fixed rows and their token identities. To summarize, place `m1-weighting.csv` and `pi4-weighting.csv` in a `results` directory next to a scratch copy of [weighting_summary.py](weighting_summary.py) and run `python3 -B weighting_summary.py`. It checks the per-window counts against the other host before writing the overall and stratified [results](results/weighting.csv).
