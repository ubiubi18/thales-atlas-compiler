# Reproduce the ARM experiments

Work from a fresh local scratch directory per host. The scripts use private source and results directories for each experiment. They perform no system installation. Use the same CPU backend revision and model on both hosts. Avoid competing benchmarks on the same host.

## Qwen3 inputs

* Start with the [compact conversion instructions](../qwen-pi/compact/REPRODUCE.md). The input is the selected aaE 349,791,712-byte Qwen3-0.6B-Base GGUF with SHA-256 `7ae21aae2c78d694f09d062935c9907e25e9da45c77a27840226e204686cb68d`. The conversion requires external weights, a calibration corpus and a preparation machine. Preserve this exact GGUF. No weights or prompts from a dataset are distributed here.
* Use the pinned b13467 CPU headers and libraries under `include/` and `lib/` from the same instructions. To obtain the runtime alone on either host, the `engine` function of `reproduce/qwen-pi/code/fetch.py` accepts `pi` or `mac` in a new scratch directory. It checks the archive and header hashes. Keep the two hosts' binaries separate.
* Requirements include Python 3.11+, a native C++17 compiler and Bash. AK on the Mac and the AL, AU, AU2 and AS Qwen3 runs on both hosts also use Git, CMake and native developer tools to build private CPU code from [llama.cpp at ef5421c](https://github.com/ggml-org/llama.cpp/tree/ef5421c58de4dc8a16d43b920701f5e83589621c). Each build inserts a setter in its separate copy of ggml-cpu.c. Installed runtimes stay unchanged.
* For replication from the repository root or extracted archive root, set `MODEL` to the prepared file. The following commands create a fresh experiment workspace and download only the pinned runtime and headers.

```bash
set -euo pipefail
ROOT="$PWD"
: "${MODEL:?Set MODEL to the absolute path of the prepared compact.gguf}"
WORK=$(mktemp -d)
cd "$WORK"
ln -s "$ROOT/reproduce/arm-atlas" kit
ln -s "$ROOT/reproduce/qwen-pi" ref
ln -s "$MODEL" compact.gguf
python3 -B - <<'PY'
import platform, sys
sys.path.insert(0,"ref/code")
from fetch import engine
engine("mac" if platform.system()=="Darwin" else "pi")
PY
```

## AJ and AK

Run each stage on both machines before starting the next one. On the shared Pi the recorded runs used nice level 10. Run as the normal user. The directory `raw/` will contain the outputs. The scripts keep model data and temporary logits outside the repository. When invoking a stage again use a fresh working directory or retain the prior results first.

```bash
if [[ $(uname) = Linux ]]; then nice -n 10 bash kit/code/run.sh aj; else bash kit/code/run.sh aj; fi
```

```bash
if [[ $(uname) = Linux ]]; then nice -n 10 bash kit/code/run.sh ak; else bash kit/code/run.sh ak; fi
```

AK reranks candidates locally. The extra 96-step Mac check is specific to the SDOT winner. The matched native CPU path must reproduce every checked logit on the same host. Different hardware can have different logits. Report a mismatch as a failed comparison. Temperatures and memory availability in the short-run CSV have units of millidegrees Celsius and KiB on Linux. Zero in those fields on Darwin means unavailable. Peak RSS uses KiB on both machines.

### Recorded hosts

| Host | Environment | C++ compiler | Python |
|---|---|---|---|
| Raspberry Pi 4 Model B rev 1.5, 4 GB | Linux aarch64 6.8.0-1068-raspi | GCC 13.3, Cortex-A72 | 3.12.3 |
| Apple M1 Max, 32 GiB | macOS 27.2.1, arm64 | Apple clang 17, apple-m1 | 3.13.15 |

The Pi remained in ordinary shared use. The scripts do not set a fixed frequency or pin threads to cores. Apple efficiency and performance core selection is left to the scheduler. The AR experiment runs on the M1 Max GPU. No energy meter or physical FPGA is involved. Keep the archived results unchanged when measuring a different environment.

## AL

Run the following on each host. The extra CPU module is built under `al-cpu/` and used only under `batch/`. This requires CMake and Git. If the Pi has no CMake binary, use a temporary environment with a compatible CMake package. The recorded Pi used the 3.31.6 AArch64 Python wheel. Alternatively, copy just the pinned `ggml` source directory from the Mac into `al-src/` on the Pi. The helper verifies the unmodified C file before adding the optional callback.

```bash
if [[ $(uname) = Linux ]]; then nice -n 10 bash kit/code/run.sh al; else bash kit/code/run.sh al; fi
```

All throughput results for batches describe aggregate tokens per second. The prompt benchmark is separate. To try the shared path locally after building the batch backend, supply four prefixes of at most 64 tokens each.

```bash
bash kit/code/batch.sh --four \
    'The old lighthouse keeper opened' \
    'When the sun rises above the lake' \
    'To bake a loaf of bread' \
    'The blue train arrived'
```

Subsequent runs can call `bin/four` directly from the `batch` subdirectory, setting `LD_LIBRARY_PATH="$PWD/lib"` for that one invocation on Linux. Each output contains only the generated continuation.

For arbitrary groups of one to eight requests and a persistent local worker, see [Offline Qwen3 completion](LOCAL.md).

## AN

On the Mac, in the same private working directory, create a Python environment for training. We used the CPU on arm64 with Python 3.13. Training uses the three hash-verified public WikiText-2 splits. The model snapshots, the small replay input and the logits remain in `private/models` for local verification. Keep this directory out of version control.

```bash
python3 -m venv lab-tools
source lab-tools/bin/activate
python3 -m pip install --only-binary=:all: torch==2.8.0 numpy==2.3.5 pyarrow==26.0.1
bash kit/code/run.sh an-train
bash kit/code/run.sh an
```

The training step can resume between complete seed/model runs after checking each saved digest. Use a fresh workspace if changing the code or hyperparameters. Copy the contents of `private/models` to the corresponding private directory on the Pi for the C++ replay. On the Pi, use the same source with a native C++17 compiler and run the following.

```bash
nice -n 10 bash kit/code/run.sh an
```

The Pi needs neither PyTorch nor training data. It evaluates exactly the same checkpoints and four held-out input windows as the Mac. Record `an-training.csv`, `an-test.csv`, `an-usage.csv`, `an-quant.csv` and `an-g16.csv` from the Mac and `an_eval.csv` from both hosts.

## AM

The hardware experiments use the AN models and no Qwen3 data. Run these four commands from the training directory on the Mac after AN. The quality jobs exercise the integer calculation of every linear map in all five seeds over the complete held-out split. RAM and pipeline versions use the same arithmetic.

```bash
lab-tools/bin/python -B kit/code/am_data.py vectors
lab-tools/bin/python -B kit/code/am_data.py quality
lab-tools/bin/python -B kit/code/am_bank_data.py vectors
lab-tools/bin/python -B kit/code/am_bank_data.py quality
```

Install the tools in a separate environment. Copy only the generated `private/rtlvec` directory and the experiment code into the private workspace on the Pi. The vectors include model data and activations. Keep them private.

```bash
python3 -m venv rtl-tools
rtl-tools/bin/python -m pip install amaranth==0.5.8 \
    yowasp-yosys==0.72.0.0.post1310 yowasp-nextpnr-ecp5==0.11.1.0.post826 \
    yowasp-runtime==1.96 wasmtime==47.0.1
export PATH="$PWD/rtl-tools/bin:$PATH"
python -B kit/code/am_rtl.py test
python -B kit/code/am_bank.py test
python -B kit/code/am_bank.py test --pipeline
python -B kit/code/am_rtl.py emit
python -B kit/code/am_route.py
python -B kit/code/am_bank.py emit
python -B kit/code/am_route.py --bank
python -B kit/code/am_bank.py emit --pipeline
python -B kit/code/am_route.py --pipeline
```

For the Pi simulations alone, a local Amaranth installation is sufficient. The recorded run staged the AArch64 Python 3.12 packages privately with pip's target option. For a Pi with a working venv module, use the commands below.

```bash
python3 -m venv rtl-tools
rtl-tools/bin/python -m pip install amaranth==0.5.8
nice -n 10 rtl-tools/bin/python -B kit/code/am_rtl.py test
nice -n 10 rtl-tools/bin/python -B kit/code/am_bank.py test
nice -n 10 rtl-tools/bin/python -B kit/code/am_bank.py test --pipeline
```

All 45 placement and routing jobs use a 100 MHz constraint. A timing miss stays in the data. A synthesis failure, routing error, incorrect arithmetic value or wrong result cycle stops the corresponding script. Unpacked synthesis logs and intermediate netlists stay in `rtl/`. The `raw/` directory receives CSV measurements and the combined JSON reports. Both hosts must use the same vector bytes. Report checksums and simulator outputs should agree across the hosts. See [the circuit description](AM.md) for what the timing model covers.

For the input buffer, receiver and closed-loop experiments, follow [the additional reproduction steps](FEEDBACK-REPRODUCE.md) after AM.

See [ULX3S builds and pin simulations](BOARD-BUILD.md) and [offline loader checks](BOARD-LOADERS.md) for the board interface. The generated test vectors can run independently. See the [activation study and fourth image](RESONANCE-REPRODUCE.md) for the additional runs.

## Additional GPU and CPU experiments

[AR on Metal](AR.md#reproduce) uses the Mac AN models. [AU on both CPUs](AU.md#build-and-run-locally) uses a fresh Qwen3 workspace on each host. [AS training and CPU replay](AS-REPRODUCE.md) use the AN dense models and a separate AU workspace for the Qwen3 trial. Each page gives its own build and measurement commands.

The [AU2 worker and timing runs](AU2.md#build-and-run) build on the same AU scratch library. The [optional Pi 4 build](AU2-A72.md#repeat-the-measurements) compares both workers with its Cortex-A72 kernels. [AS2 training, generation and full test evaluation](AS2-REPRODUCE.md) use the original AS three-bit controls and the five dense AN parents.

## Audit the archived data without downloading a model

Use Python 3.11 or newer from the repository root or extracted archive root. The following self-contained check processes a temporary copy. It verifies trial counts, equality flags, recorded hashes, paired results, training sample order, RTL checks and the post-route reports. It also regenerates the chart and metric tables. This step does not run inference, repeat training, or require third-party packages.

```bash
set -euo pipefail
AUDIT=$(mktemp -d)
cp -R reproduce/arm-atlas "$AUDIT/arm-atlas"
python3 -B "$AUDIT/arm-atlas/code/analyze.py"
python3 -B "$AUDIT/arm-atlas/code/local_summary.py"
python3 -B "$AUDIT/arm-atlas/code/feedback_summary.py"
python3 -B "$AUDIT/arm-atlas/code/receiver_summary.py"
python3 -B "$AUDIT/arm-atlas/code/board_summary.py"
python3 -B "$AUDIT/arm-atlas/code/board_loader.py"
python3 -B "$AUDIT/arm-atlas/code/resonance_summary.py"
python3 -B "$AUDIT/arm-atlas/code/packed_summary.py"
python3 -B "$AUDIT/arm-atlas/code/ar_summary.py"
python3 -B "$AUDIT/arm-atlas/code/au_summary.py"
python3 -B "$AUDIT/arm-atlas/code/as_summary.py"
python3 -B "$AUDIT/arm-atlas/code/au2_summary.py"
python3 -B "$AUDIT/arm-atlas/code/au2_a72_summary.py"
python3 -B "$AUDIT/arm-atlas/code/as2_summary.py"
diff -ru reproduce/arm-atlas/results "$AUDIT/arm-atlas/results"
```

For new measurements, use a second copy of this directory and replace all matching raw files under `results/m1/` and `results/pi4/` with the respective files in each host's `raw/` directory. Preserve the originals for comparison. The analysis assumes the recorded methods, model shapes, trial counts and machine-specific implementations. Reproducing training with a different CPU or library version can change weights and output digests.
