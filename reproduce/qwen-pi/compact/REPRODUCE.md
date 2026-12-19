# Reproduce the 349.79 MB benchmark

Start from the [tagged release](https://github.com/ubiubi18/thales-atlas-compiler/releases/tag/qwen-pi-v1.1.0). Run the blocks below in order in the same Bash session, starting in `reproduce/qwen-pi/compact`. Read the [notices](../licenses/NOTICE.md) before downloading any external files.

## Check the archived measurements offline

This requires Python 3.11 or newer. It checks all six run orders, logits digests, normalized completion digests, token counts, timing formulas, matrix pairs, model selection and the 1,140 question scores. It recreates the two timing summary CSVs. The driver checked raw logits on the Pi. The archive retains their digests.

```bash
set -euo pipefail
python3 -B code/check.py
```

## Convert and evaluate on an Apple Silicon Mac

We used an M1 Max, Metal, Apple clang++, Python 3.13, curl and tar. The pinned fetcher verifies the runtime archive, headers and both source GGUFs. It downloads Arm’s optimized comparison file as well as the BF16 input. Use a fresh directory. Keep downloaded data and generated checkpoints outside the repository. The reference scripts and licenses are in the parent directory.

```bash
WORK=$(mktemp -d)
cp -R code "$WORK/code"
cp -R ../code "$WORK/ref"
cp -R ../licenses "$WORK/licenses"
cd "$WORK"
mkdir results
python3 -m venv .venv
.venv/bin/python -m pip install numpy==2.5.5 pyarrow==26.0.1
python3 -B ref/fetch.py mac
.venv/bin/python -B ref/datasets.py
python3 -B ref/tasks.py
clang++ -std=c++17 -O3 -Wno-deprecated-declarations -Iinclude ref/mmlu.cpp \
    -L"$PWD/lib" -Wl,-rpath,"$PWD/lib" -lllama -lggml -lggml-base -lz -o mmlu
lib/llama-imatrix -m original.gguf -f calibration.txt -o importance.gguf \
    -ngl 99 -t 4 -c 512 --chunks 32 --no-ppl --output-frequency 32
python3 -B code/aa.py select
python3 -B code/sensitivity.py
python3 -B code/aa.py test
WINNER=$(awk -F, 'NR==2 {print $1}' results/aa-test.csv)
test "$WINNER" = aaE
grep -E 'calculating perplexity|Final estimate' aaE.wiki.log | cut -c1-160 >results/aaE-ppl.txt
cp aaE.gguf compact.gguf
shasum -a 256 compact.gguf >compact.sha256
cat compact.sha256
```

The measured file was 349,791,712 bytes with SHA-256 `7ae21aae2c78d694f09d062935c9907e25e9da45c77a27840226e204686cb68d`. Compare the digest before attributing the archived results to a rebuild. The five candidate digests and validation scores are in [aa.csv](results/aa.csv). Different numerical backends or runtime versions may change allocations or file hashes. If the winner or digest changes, report the new conversion and its own measurements separately. The test command evaluates only the selected build.

## Run on a Raspberry Pi 4

Use 64-bit Linux on a Cortex-A72, g++ with C++17, glibc compatible with the pinned Ubuntu ARM64 runtime, Python 3.11+, curl, tar and vcgencmd. The driver checks for at least 1,750,000 KiB of available memory before loading the three runners. Set `PI` to an SSH host you control with a known host key. The commands create an isolated working directory. The programs use the local ARMv8.0 backend and leave the installed libraries unchanged.

```bash
PI="${PI:-raspberrypi.local}"
REMOTE=$(ssh -o StrictHostKeyChecking=yes "$PI" 'mktemp -d /tmp/qwen-compact.XXXXXXXX')
scp -r code ref licenses test.tsv compact.gguf compact.sha256 "$PI:$REMOTE/"
ssh "$PI" "cd '$REMOTE' && mkdir results && python3 -B ref/fetch.py pi && nice -n 10 bash code/ag.sh"
scp "$PI:$REMOTE/results/ag.tsv" "$PI:$REMOTE/results/ag-micro.tsv" results/
python3 -B code/check.py
```

The supplied [build and measurement script](code/ag.sh) verifies the transferred model digest, builds all three runners, checks the matrix outputs, runs the six permutations and writes one local completion. Run a fresh build without the optional reuse flag. The [rotation driver](../code/rotation.py) stops if a runner disagrees with stock. The first generation prompt is fixed in [model.hpp](../code/model.hpp). Use this command from the same Mac shell for an additional offline completion on the Pi.

```bash
ssh "$PI" "cd '$REMOTE' && LD_LIBRARY_PATH=./lib nice -n 10 ./iq-complete compact.gguf 'The sun was'"
```

## Read the records

* In [ag.tsv](results/ag.tsv), each verification row gives the checkpoint, runner, logit count and SHA-256 of the raw floats. A trial gives the model, runner, round, prompt and output token counts, first-token, decode and total milliseconds, decode and inclusive tokens/s, peak RSS in KiB, normalized text digest, temperature in millidegrees Celsius and available memory in KiB.
* In [ag-micro.tsv](results/ag-micro.tsv) each row gives the projection, input width, output rows, activation number, pair number, implementation (0 stock, 1 local) and milliseconds per full matrix pass.
* The speedup is the ratio of the two median decode rates minus one, expressed as a percentage. Host load, thermal state, prompt and CPU backend can affect timings. Reruns need not match the recorded speed.
