# Reproduce the activation and packed return experiments

[Study](RESONANCE.md) · [Fourth ULX3S image](PACKED.md) · [Full archive audit](REPRODUCE.md#audit-the-archived-data-without-downloading-a-model) · [Third-party terms](NOTICE.md)

## Check the archive

Run at the repository root or the extracted kit root using Python 3.11 or newer with assertions enabled. These commands use the standard library only. They validate the archived counts, source fingerprints, packet budgets, timing arithmetic, route reports and parser agreement, then regenerate the summaries and plot. The underlying integer and logit comparisons require the separate private runs below.

```bash
set -euo pipefail
AUDIT=$(mktemp -d)
cp -R reproduce/arm-atlas "$AUDIT/arm-atlas"
for script in board_summary.py board_loader.py resonance_summary.py packed_summary.py
do
    python3 -B "$AUDIT/arm-atlas/code/$script"
done
diff -ru reproduce/arm-atlas/results "$AUDIT/arm-atlas/results"
```

## Generate samples on the M1 Max

Finish [AN training](REPRODUCE.md#an) in a private workspace. Keep its `kit` link, `lab-tools`, pinned WikiText-2 splits and `private/models`. Use a little-endian host and a C++17 compiler. Allow at least 2 GiB for additional private traces. The capture opens new files exclusively. Use a fresh directory for each run.

```bash
set -euo pipefail
mkdir -p bin raw
lab-tools/bin/python -B kit/code/resonance_capture.py
c++ -std=c++17 -Wall -Wextra -O3 -mcpu=apple-m1 kit/code/resonance.cpp -o bin/resonance
bin/resonance >raw/resonance-trials.csv
lab-tools/bin/python -B kit/code/resonance_capture.py --followup
bin/resonance --followup >raw/resonance-followup-trials.csv
lab-tools/bin/python -B kit/code/resonance_position.py
```

* The [capture](code/resonance_capture.py) uses the 15 existing checkpoints for `thales17`, `even17` and `dense8` with seeds 101, 211, 307, 419 and 523. It checks a batch against the fixed-point forward path. All models see the same selected windows.
* Use aligned, non-overlapping 64-byte windows drawn without replacement by NumPy. Validation uses 64 windows with seed 5721. Each test sample uses 128 windows. Seeds 5722, 6722 and 7722 draw from successively smaller pools excluding earlier test windows. This yields 24,576 distinct test positions per model. The samples share a benchmark corpus used in earlier development.
* For the first two samples, independently permute positions inside each window with seeds 5723 and 6723. All channels of one position move together. This control permutes captured outputs after inference. The Fourier diagnostic on the second sample also subtracts a position-specific channel mean fitted on validation.
* For every checkpoint and oscillator bank choose one damping factor from 0.50, 0.75 and 1.00 by smallest total validation bytes, breaking ties in that order. Test and shuffled trials use the same choice. The second sample adds a low-frequency bank. The [third sample](code/resonance_position.py) compares validation-fitted templates.

## Packet budget and policies

The [C++ codec](code/resonance_codec.hpp) processes each matrix in groups of 16 adjacent signed lanes. Every group uses the smallest signed width that fits all residuals. Every candidate set includes a zero prediction. Minimum width wins and the first candidate wins a tie. A width of 1–30 occupies five bits. The descriptor adds zero bits for plain packing, one for a choice of two and three for a choice of eight. Each matrix rounds the descriptor stream up to a byte. A group of width *w* adds exactly *2w* bytes. On ties or expansion, the entire matrix uses fixed width with no descriptors. Its length identifies the fallback. History resets at each window.

| Policy | Candidates after zero |
| --- | --- |
| Previous | Last value |
| Linear | Last, second last, half or three quarters of last, two-point mean, half slope or full slope extrapolation |
| Echo | Lags 1, 2, 3, 4, 8, 16, 32 |
| Thales | Last plus six oscillators with cosines ±12/13, ±1/√2, ±5/13 |
| Even | Last plus six oscillators with cosines ±cos(kπ/8) for k = 1, 2, 3 |
| Low | Last plus six oscillators with cosines cos(2πk/64) for k = 1 through 6 |

The second-order predictor uses the previous two decoded values *x* and *y*. Coefficients *a* and *b* represent 2ρ cos(θ) and −ρ² with eight fractional bits. The integer prediction is `(a*x + b*y + 128) >> 8` with an arithmetic shift. Missing history is zero. The endpoints share the policy and fixed coefficients. The wire budget charges one extra byte at setup for the selected damping. Only plain packing is implemented in the fourth image.

All methods count 704 request bytes per position, 80 reply bytes for framing and counters, and the actual encoded result payload. The separate setup includes identification twice and one upload, 41,024 bytes for either direction model or 65,600 for dense Q8. Setup-inclusive summaries spread it over 8,192 positions per sample. The software comparisons model framing costs using the receiver protocol. The pin simulation verifies those costs for the implemented variant.

The static templates encode 32-bit coefficients and, where required, two signed 16-bit basis columns with 14 fractional bits. The decoder uses the serialized data. The [template test](code/resonance_position.cpp) counts residuals using the same two-choice format as previous-value prediction. Add a type byte, 16 bytes per upload frame of up to 65,535 payload bytes and one phase byte per position for a position-dependent template.

## Host timing and pin simulation

Use the [feedback preparation](FEEDBACK-REPRODUCE.md) for both hosts. Complete the [original builds](BOARD-BUILD.md) using the same private workspace, with the pinned RTL tools on the Mac. Time the CPU before starting place and route. The CPU test uses the two earlier 32-position traces and resets history between them. The oscillator timing uses damping 0.50. The following commands build only the additional image.

```bash
set -euo pipefail
mkdir -p raw
export PATH="$PWD/rtl-tools/bin:$PATH"
lab-tools/bin/python -B kit/code/resonance_host.py
rtl-tools/bin/python -B kit/code/packed_checks.py >raw/packed-checks.info
rtl-tools/bin/python -B kit/code/board_build.py sim --packed
rtl-tools/bin/python -B kit/code/board_test.py --path packed --fault-checks >raw/packed-synthetic.csv
rtl-tools/bin/python -B kit/code/board_test.py --path packed --vectors private/rtlvec/bank_thales17.json >raw/packed-captured.csv
lab-tools/bin/python -B kit/code/board_live.py --path packed >raw/packed-live.csv
rtl-tools/bin/python -B kit/code/board_build.py route --packed
rtl-tools/bin/python -B kit/code/board_summary.py --images board-build --packed
```

On the Raspberry Pi 4, copy the additional generated `board-build/packed.cc` and use the matching `runtime/` headers from the [Pi build instructions](BOARD-BUILD.md#repeating-the-pin-tests-on-the-pi-4). Use the private feedback environment with NumPy and the existing traces.

```bash
set -euo pipefail
mkdir -p raw
export OPENBLAS_NUM_THREADS=1
PY=rtl-tools/bin/python
nice -n 10 "$PY" -B kit/code/resonance_host.py
nice -n 10 "$PY" -B kit/code/board_build.py compile --packed --runtime runtime
nice -n 10 "$PY" -B kit/code/board_test.py --path packed --fault-checks >raw/packed-synthetic.csv
nice -n 10 "$PY" -B kit/code/board_test.py --path packed --vectors private/rtlvec/bank_thales17.json >raw/packed-captured.csv
nice -n 10 "$PY" -B kit/code/board_live.py --path packed >raw/packed-live.csv
```

Use [the offline parser check](BOARD-LOADERS.md#repeat-the-file-check) with the extra `--packed` option on each machine. It verifies the recorded file and payload hashes. A build with changed tools may produce different bytes. For a fresh analysis, replace the matching raw files under `results/m1/` and `results/pi4/` in a separate copy before running the summary scripts. CPU timings will vary. Keep generated parameters, text, traces and device images outside the repository.
