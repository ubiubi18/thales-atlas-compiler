# Reproduce AZ

Use a private working directory outside the checkout for the model ranges and all derived files. The Mac encodes once. Copy those exact files to the Pi over a trusted connection. No complete model, text or remote service is needed. See [third-party notices](NOTICE.md).

## M1 Max

Start at the repository root with Python 3.13 and Apple Clang. Leave the shell in the new working directory. We used Python 3.13.15 and Apple Clang 17 on macOS 27.2.1, with a 32 GB M1 Max.

```bash
set -euo pipefail
REPO="$PWD"
AZ="$REPO/reproduce/av-az/az"
WORK="$(mktemp -d)"
cd "$WORK"
python3.13 -m venv .venv
.venv/bin/python -m pip install ptwm==1.1.0 torch==2.8.0 numpy==2.3.5 safetensors==0.8.0 zstandard==0.25.0
.venv/bin/python -B "$REPO/reproduce/fetch_sample.py" samples
.venv/bin/python -B "$REPO/reproduce/fetch_sample.py" samples --validation
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -B "$AZ/pack.py"
bash "$AZ/build.sh"
.venv/bin/python -B "$AZ/bench.py" m1
```

[pack.py](pack.py) checks the source weight and scale hashes via [full_matrices](../../blocks.py) and the original TAB1 digests in [blocks.json](../../blocks.json). It emits 90 files and a manifest. Compare them against [the measured manifest](results/packets.csv). Keep the locally generated manifest alongside its own files. The paired PTWM path uses explicit packed-value and scale tags on unsigned byte tensors with the original shapes. It selects hint 3, with caching and fast mode disabled. The wrapper uses hint 5 and enables payload hashes and plane CRCs. Each record contains the original name with a `.tab1` suffix, the `TA01` version 1 header with group size 32, row count and byte stride, then the original TAB1 packet.

The [build](build.sh) takes the definitions above `main` in [blocks.cpp](../../blocks.cpp) as its reference implementation. It builds a dynamic library and runs [the edge cases](check.cpp). The final command creates the index files as a separate step, reads each of the 90 packets, checks the manifest and writes `m1-indices.csv` and `m1-loads.csv`. Warm-ups and timed observations both check the decoded bytes. Allow at least 1 GB of scratch space in addition to the Python environment.

## Raspberry Pi 4

Use the same checkout and a separate private working directory containing `packets.csv` and `packets/` from the Mac. The benchmark rebuilds `.idx` files. Only the five original suffixes are needed. We used a 4 GB Pi 4B with 64-bit Ubuntu, Linux 6.8.0-1068-raspi, Cortex-A72, GCC 13.3 and Python 3.12.3. Verify that the CPU exposes ASIMD and CRC32. Run in the private directory with `REPO` set to the absolute path of this checkout on the Pi.

```bash
set -euo pipefail
test -f "$REPO/reproduce/blocks.cpp"
AZ="$REPO/reproduce/av-az/az"
grep -m1 '^Features' /proc/cpuinfo
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: --no-deps ptwm==1.1.0 zstandard==0.25.0
export RAYON_NUM_THREADS=2 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
nice -n 10 bash "$AZ/build.sh"
vcgencmd get_throttled
vcgencmd measure_temp
nice -n 10 .venv/bin/python -B "$AZ/bench.py" pi4
vcgencmd get_throttled
vcgencmd measure_temp
```

The measured Pi used those two wheels from a private import directory. On **both** hosts [bench.py](bench.py) locates the pinned wheel’s native `_core` module and calls `decode_model(data, False)` directly. This avoids importing Torch on the Pi. The method is version-specific. The timed path includes the Python binding, result allocation, splitting, the wrapper header, any index read and the actual C++ call where applicable. The Rust thread pool is capped at two. No core affinity, frequency override or cache drop is required.

## Compact-table follow-up

Use the same work areas and exported thread budgets as above. These extra runs keep the same compressed bytes, checksum checks, restart records and timing boundaries. The script first verifies four builds. `AZ_SMALL_LOOKUP` stores one candidate for every 32 slots plus eight exact entries per magnitude class. `AZ_REFILL_LOOP` reads a byte only when the scalar state needs one. The combined build enables both. The baseline uses neither. At the end keep both hosts’ `*-followup-loads.csv` and `*-followup-indices.csv` for the audit.

On the Mac run

```bash
AZ_FOLLOWUP=1 bash "$AZ/build.sh"
.venv/bin/python -B "$AZ/bench.py" m1 --followup
```

On the Pi run

```bash
AZ_FOLLOWUP=1 nice -n 10 bash "$AZ/build.sh"
nice -n 10 .venv/bin/python -B "$AZ/bench.py" pi4 --followup
```

The tuning screen used individual native calls on matrices 00, 03 and 06, two timings per indexed method, excluding file reads and PTWM. It served to pick which variants to compare. For the reported results, `--followup` performs a fresh warm load and four timed rounds per matrix in balanced order across eight methods. The `other15` lines omit those three tuning matrices. The initial benchmark had already visited all 18. The two panels share a checkpoint and host.

## Audit

Copy both hosts’ `*-indices.csv` and `*-loads.csv` plus the matching `packets.csv` into `results/` beside a **scratch copy** of [summary.py](summary.py). This reproduces the table without touching the published results. To check the included measurements without model files, from the repository root use

```bash
set -euo pipefail
D="$(mktemp -d)"
cp reproduce/av-az/az/summary.py "$D/"
cp -R reproduce/av-az/az/results "$D/"
python3 -B "$D/summary.py"
cmp "$D/results/summary.csv" reproduce/av-az/az/results/summary.csv
cmp "$D/results/paired.csv" reproduce/av-az/az/results/paired.csv
cmp "$D/results/followup.csv" reproduce/av-az/az/results/followup.csv
```

The summary requires 90 initial and 72 follow-up observations per method per host. It checks the order balance, the 18 matching index digests and complete within-matrix pairing. On the Pi, a separate diagnostic build used `-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all` on `check.cpp`. On the Mac the undefined-behavior check passed. The combined Apple AddressSanitizer runtime stalled during startup before entering the test. We stopped that process. The timed binaries use neither sanitizer.
