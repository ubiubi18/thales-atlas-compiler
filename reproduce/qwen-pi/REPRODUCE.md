# Running the experiments

This directory contains source, question metrics, new Pi trial records and summary tables from the earlier experiments. Read [the notices](licenses/NOTICE.md) before fetching dependencies or weights. A fresh run requires an Apple Silicon Mac with Metal, Apple clang++, Python 3.11 or newer, tar, curl and an accessible Raspberry Pi 4 running 64-bit Linux with 4 KiB pages. The Pi needs GCC with C++17, glibc compatible with the pinned Ubuntu runtime, Python 3.11 or newer, zlib development headers and enough RAM for the resident models. Our Pi had about 2.4 GiB available. Keep other services running. No system configuration changes are required.

To recompute the quality and Pi summaries without downloading models, run `python3 -B code/analyze.py` and `python3 -B code/summarize.py` from a copy of this directory. The earlier O–R summaries require fresh runs to regenerate the intermediate adapter files and timing logs.

## Prepare a fresh workspace

Start in the report directory. These commands create private working directories. Set `PI` to an SSH host you control with a known host key. Keep all sections in the same Bash session.

```bash
set -euo pipefail
export PI="${PI:-raspberrypi.local}"
REMOTE=$(ssh -o StrictHostKeyChecking=yes "$PI" 'mktemp -d /tmp/pte-opsqr.XXXXXXXX')
LOCAL=$(mktemp -d)
cp -R code licenses "$LOCAL/"
cd "$LOCAL"
mkdir -p adapters results
python3 -m venv .venv
.venv/bin/python -m pip install numpy==2.5.5 pyarrow==26.0.1
python3 code/fetch.py mac
export LIB="$PWD/lib"
python3 code/tasks.py
for target in base adapter train mmlu extract; do bash code/build.sh "$target"; done
scp -r code licenses test.tsv "$PI:$REMOTE/"
ssh "$PI" "cd '$REMOTE' && mkdir results && python3 code/fetch.py pi && bash code/build.sh base && bash code/build.sh adapter"
```

The measured run reused the pinned ARM and Apple runtime archives, verified headers and already available GGUF files where possible. The fresh run downloads the same sources. Source revisions and file digests are recorded in [fetch.py](code/fetch.py), [datasets.py](code/datasets.py) and [models.sha256](results/models.sha256).

## O and P

```bash
bash code/mix.sh
lib/llama-quantize --pure original.gguf pure.gguf Q4_0 4
shasum -a 256 mix.gguf >mix.sha256
./base mix.gguf >results/O-base-mac.tsv
bash code/train.sh OP
scp mix.gguf mix.sha256 adapters/O.pte adapters/P.pte "$PI:$REMOTE/"
ssh "$PI" "cd '$REMOTE' && sha256sum -c mix.sha256 && chmod 400 mix.gguf && export LD_LIBRARY_PATH=\$PWD/lib && nice -n 10 ./base mix.gguf >results/O-mix.tsv && nice -n 10 ./adapter mix.gguf O.pte >results/O-single.tsv && nice -n 10 ./adapter mix.gguf P.pte generate >results/P.tsv"
```

If only running T–W, run the mix command above, the datasets command below and the Pi build from R. Skip training, the earlier model comparisons and the adapter commands. The model filenames matter for the supplied drivers. Each manifest includes a checksum of the exact corresponding gate matrices. Check the original file digests and refit the manifests if the quantizer changes. The fitted one-swap adapter uses the same fixed-size format as the three-layer version. The two unused layers are marked inactive.

## S and Q

```bash
.venv/bin/python -B code/datasets.py
bash code/quality.sh
bash code/train.sh Q
bash code/build.sh check_lens
./check_lens >results/Q-lens-control.tsv
cmp adapters/Q-cart-lens.pte adapters/Q-lens.pte
scp -r adapters "$PI:$REMOTE/"
ssh "$PI" "cd '$REMOTE' && export LD_LIBRARY_PATH=\$PWD/lib && for m in cartesian thales lens; do nice -n 10 ./adapter mix.gguf adapters/Q-\$m.pte >results/Q-\$m.tsv || exit 1; done"
```

S uses stock llama.cpp on the Mac. Q runs the learned manifests through the real Linux mappings on the Pi. The separately trained Cartesian lens control reuses the measured lens run only after byte equality of both manifests has been verified. Raw MMLU and WikiText inputs stay in the temporary workspace.

## R

The kernel executable targets Cortex-A72 and the ARMv8.0 CPU backend from llama.cpp b13467. Its process-local function is selected by the linker. The stock runtime files remain untouched. Only continue beyond the microbenchmark if all matrix outputs agree. The speed driver automatically checks the full-model logits before beginning the timed rounds. It loads three processes and dispatches a single request at a time.

```bash
ssh "$PI" "cd '$REMOTE' && export LD_LIBRARY_PATH=\$PWD/lib && nice -n 10 bash code/build-arm.sh && nice -n 10 ./micro >results/R-micro.tsv && nice -n 10 python3 code/speed.py >results/R-rotation.tsv && nice -n 10 python3 code/speed.py --transfer >results/R-transfer.tsv"
scp -r "$PI:$REMOTE/results/." results/
python3 -B code/analyze.py swaps kernel transfer
```

Timings depend on the host's workload. A correctness failure should be investigated before using throughput numbers. No service is installed. Downloaded model files, evaluation inputs and compiled programs stay local to the two working directories.

## T. Validation and held-out evaluation

From the same Mac workspace, run the following after obtaining the inputs and building the executables. The selection step stops if the under-budget winner changes. The model checksum may vary across quantizer builds. Do not mix results across different conversions.

```bash
bash code/adaptive.sh
shasum -a 256 auto.gguf >auto.sha256
scp auto.gguf auto.sha256 "$PI:$REMOTE/"
ssh "$PI" "cd '$REMOTE' && sha256sum -c auto.sha256"
```

If you also ran S, use `python3 -B code/analyze.py` to align questions and compute the paired statistics.

## U and V. Pi comparisons

The stock runner uses llama.cpp’s original kernels. The neon runner changes Q4_K. The both runner changes Q4_K and Q6_K. The head4 and head6 builds additionally specialize the 0.6B Q4_K token table. A successful rotation includes six rounds with all three orderings and their reversals. The probe checks every row before writing timings.

```bash
ssh "$PI" "cd '$REMOTE' && export LD_LIBRARY_PATH=\$PWD/lib && nice -n 10 ./probe auto.gguf >results/U-probe.tsv && nice -n 10 python3 code/rotation.py auto/stock auto/neon auto/both >results/U.tsv"
scp "$PI:$REMOTE/results/U*.tsv" results/
python3 -B code/summarize.py U
```

Compare the specialized output kernel against both local kernels on the adaptive model. Arm’s file uses a Q8_0 token table. The Q4_K output specialization is inapplicable there. The final rotation compares all three models with identical executable settings.

```bash
ssh "$PI" "cd '$REMOTE' && export LD_LIBRARY_PATH=\$PWD/lib && nice -n 10 ./probe auto.gguf head >results/V-probe.tsv && nice -n 10 python3 code/rotation.py auto/both auto/head6 arm/both >results/V.tsv && nice -n 10 python3 code/rotation.py arm/both mix/both auto/both >results/F.tsv"
scp "$PI:$REMOTE/results/V*.tsv" "$PI:$REMOTE/results/F.tsv" results/
ssh "$PI" "cd '$REMOTE' && LD_LIBRARY_PATH=./lib nice -n 10 python3 code/paired_head.py >results/V-paired.tsv"
scp "$PI:$REMOTE/results/V-paired.tsv" results/
python3 -B code/summarize.py V F
```

## W. Larger models

Allow about 20 GB of additional local disk space. The pinned Q8_0 inputs alone total 6.11 GB. The local capture files contain model data. Keep them private and transfer only to your own Pi. These jobs run one model at a time.

```bash
for size in 1.7B 4B; do
    python3 -B code/transfer.py "$size"
    scp "w$size.local" "$PI:$REMOTE/"
    ssh "$PI" "cd '$REMOTE' && LD_LIBRARY_PATH=./lib nice -n 10 ./replay w$size.local >results/W-$size.tsv"
    scp "$PI:$REMOTE/results/W-$size.tsv" results/
    python3 -B code/summarize.py "W-$size"
done
```

## Run one local completion

After the ARM build, the standalone executable accepts a model and a raw 1 to 128-token prompt. It emits at most 64 greedy tokens. This is a text-completion model without an instruction chat wrapper. Run in the Pi workspace with the pinned runtime in the local lib directory.

```bash
LD_LIBRARY_PATH="$PWD/lib" nice -n 10 ./complete-both auto.gguf "Once upon a time, in a small village near the sea,"
LD_LIBRARY_PATH="$PWD/lib" nice -n 10 ./complete-head6 auto.gguf "Once upon a time, in a small village near the sea,"
```

The second command requires the 0.6B Q4_K token table. Use the first command for Arm’s 0.6B file. The GGUF is also readable by stock llama.cpp. The optimized kernel lives in the executable, so copying the GGUF alone does not carry the new code. The current kernel is specific to the pinned ARMv8.0 backend on Cortex-A72. It checks that dispatch is active. The completion demo does not select arithmetic adapters.
