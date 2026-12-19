# Reproduce the activation and output experiments

Start with the training and vector preparation steps in [AN](REPRODUCE.md#an) and [AM](REPRODUCE.md#am). Use the same private scratch workspace and the two environments there. No Qwen3 data is used for these tests. The archived results can also be audited without model files at the end of this page.

## M1 Max

The lab environment has PyTorch and NumPy. The RTL environment has Amaranth and the pinned YoWASP tools. Add NumPy to the RTL environment, or make its Amaranth packages visible to the lab interpreter. The recorded Mac runs used NumPy 2.3.5. Run the following in order.

```bash
set -euo pipefail
export PATH="$PWD/rtl-tools/bin:$PATH"
rtl-tools/bin/python -m pip install --only-binary=:all: numpy==2.3.5
lab-tools/bin/python -B kit/code/feedback_model.py prepare
rtl-tools/bin/python -B kit/code/feedback_rtl.py test
rtl-tools/bin/python -B kit/code/feedback_loop.py
lab-tools/bin/python -B kit/code/feedback_model.py verify
rtl-tools/bin/python -B kit/code/feedback_loop.py --host-gain
rtl-tools/bin/python -B kit/code/feedback_link.py
rtl-tools/bin/python -B kit/code/feedback_rtl.py route
rtl-tools/bin/python -B kit/code/feedback_rtl.py receiver-route
lab-tools/bin/python -B kit/code/receiver.py
```

Preparation checks the resident weights and gains against the AM vectors, then exports only the parameters needed by the host and the simulated circuit. The first loop writes private traces. The optional receiver loop computes its own sequences before comparing them with those traces. The link sweep uses the first AM replay for each model, independent of the two closed-loop prompts. Route commands keep intermediate files in `feedback-build/` and `receiver-build/`. Run CPU timings without competing route jobs.

## Raspberry Pi 4

Use the AM workspace with the matching `kit` code, AM vectors and Amaranth 0.5.8. Copy the four JSON and four NPZ parameter files directly under `private/feedback/` from the Mac into the same private relative directory on the Pi. Exclude the `traces` subdirectory. A native C++17 compiler and NumPy are required. The recorded Pi used system NumPy 1.26.4 and a private Amaranth installation. With a venv, use these commands.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
rtl-tools/bin/python -m pip install --only-binary=:all: numpy==1.26.4
nice -n 10 rtl-tools/bin/python -B kit/code/feedback_rtl.py test
nice -n 10 rtl-tools/bin/python -B kit/code/feedback_loop.py
nice -n 10 rtl-tools/bin/python -B kit/code/feedback_loop.py --host-gain
nice -n 10 rtl-tools/bin/python -B kit/code/receiver.py
```

Copy the four Pi-generated trace files from `private/feedback/traces/` to a separate private folder named `private/feedback/pi-traces/` on the Mac. Use the same PyTorch reference there for both hosts.

```bash
lab-tools/bin/python -B kit/code/feedback_model.py verify \
    --traces private/feedback/pi-traces --output raw/feedback-pi-check.csv
```

Keep all private files out of the repository. The public raw tables contain aggregate counts, timing observations, resource use and checksums. The verifier checks integer results for the captured quantized activations and recomputes the full causal reference from each input byte sequence. No generated text, weights, activations or logits are needed for the offline audit.

## Audit

From the repository root, the following commands use only the Python standard library. They read the archived AM baseline, both hosts' simulation and CPU records, and the original nextpnr reports. They regenerate the derived CSVs in `reproduce/arm-atlas/results/`.

```bash
python3 -B reproduce/arm-atlas/code/feedback_summary.py
python3 -B reproduce/arm-atlas/code/receiver_summary.py
```

For a new experiment use a separate results tree. Preserve the matching AM input records. Place `feedback-rtl.csv`, `feedback-loop.csv`, `feedback-check.csv`, `receiver-loop.csv` and `receiver-host.csv` in the corresponding host directory, using the Mac-generated `feedback-pi-check.csv` as `pi4/feedback-check.csv`. Place `feedback-link.csv` and both pairs of route CSVs and JSON reports in `m1/`. The assertions enforce the archived test sizes, decisions and numerical tolerances. Investigate discrepancies before changing the criteria.

[Results and limitations](FEEDBACK.md) · [Hardware sources](code/) · [Attribution](NOTICE.md)
