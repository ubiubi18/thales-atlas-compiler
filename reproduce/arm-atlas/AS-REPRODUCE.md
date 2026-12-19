# Reproduce AS on the M1 Max and the Pi 4

## Train and evaluate

Use a private Mac workspace with the [AN training prerequisites and snapshots](REPRODUCE.md#an). The five dense AN01 files at update 4,096 must match [the recorded hashes](results/m1/an-training.csv). For independently retrained models, work in a separate experiment copy and update the AN training records there first. The training scripts read the pinned WikiText-2 splits. The calibration and update windows come only from the training split.

Run the following on the Mac. Use a fresh `private/as` directory when changing an experiment. Interrupted training can resume after complete seed and method runs. The input and logit files contain private evaluation material. Keep them out of the public tree.

```bash
set -euo pipefail
lab-tools/bin/python -B kit/code/as_train.py check
lab-tools/bin/python -B kit/code/as_train.py train
lab-tools/bin/python -B kit/code/as_score.py
lab-tools/bin/python -B kit/code/as_archive.py
bash kit/code/as.sh
bash kit/code/as.sh --match
```

The check covers gradients, causal masking and the exact reconstruction of the quantized parameters. Training writes progress and checkpoints under `private/as/`. Test evaluation exports expanded FP32 reference matrices and reference logits there. The archive comparison uses the Python standard library. The recorded controls use zlib level 9 and XZ preset 6. Compressed sizes can vary with the installed libraries.

For the private Pi replay, copy only the 40 AS01 files, their 40 expanded AN01 references, 40 reference logit files and the one input file from the Mac's `private/as` to an equivalent private Pi workspace. A manifest is useful when comparing the two machines. In Bash on the Mac, run the following before transferring the files and manifest.

```bash
(cd private/as && shasum -a 256 *.as01 *.atn *.logits inputs.bin >as.sha256)
```

On the Pi, use the same source revision with a `kit` link to `reproduce/arm-atlas`. No Python training environment is needed there.

```bash
set -euo pipefail
(cd private/as && sha256sum --quiet -c as.sha256)
nice -n 10 bash kit/code/as.sh
nice -n 10 bash kit/code/as.sh --match
```

The [native harness](code/as_eval.cpp) writes `raw/as-native.csv` on both hosts. The [interleaved comparison](code/as_match.cpp) writes `raw/as-match.csv`. Every method uses the [same two-layer decoder](code/an.hpp). Only the eight linear maps switch implementations. The C++ replay uses four 64-byte windows, matching AN. Keep other timing jobs idle on that machine.

## Lossless Qwen3 trial

On each host, in its [AU scratch workspace](AU.md#build-and-run-locally), use the same 349,791,712-byte GGUF and private b13467 CPU backend. The head experiments fit their codebooks from the Q5_K weights in that file. No training checkpoints are required. The options below reproduce the initial 64-row trial and the follow-up with 16 rows per group. On the shared Pi use nice level 10.

```bash
set -euo pipefail
mkdir -p raw
bash kit/code/au.sh as-head64 >raw/as-head64.csv
bash kit/code/au.sh as-head >raw/as-head.csv
```

Each command also writes a corresponding `-setup.csv` file with the exact body, offset and code-length sizes and build and verification times. The packed buffers remain in the process. The model file stays unchanged.

## Check the records

For [an offline audit](REPRODUCE.md#audit-the-archived-data-without-downloading-a-model) run the supplied checks on a copy of the archive. For a replication, put `as-training.csv`, `as-usage.csv`, `as-test.csv` and `as-archive.csv` under `results/m1/`. Copy each host’s `as-native.csv`, `as-match.csv`, both head runs and both setup files to its own results directory. Then run [as_summary.py](code/as_summary.py) with Python 3.11 or newer.

[AS findings and caveats](AS.md) · [Hardware](REPRODUCE.md#recorded-hosts) · [Licenses](NOTICE.md)
