# Reproduce BC

Use [BB](../bb/REPRODUCE.md) through `shared.py` on an Apple Silicon Mac. This uses the same [AX environment and pinned upstream files](../../av-az/ax/REPRODUCE.md), including the external ParoQuant source directory. Use Python 3.13 without `-O`. The Pi needs the same repository checkout and a C++17 compiler on 64-bit ARM Linux. All training is on the Mac. The measurements used Apple Clang 17, GCC 13.3, a 32 GB M1 Max and a 4 GB Pi 4B. Leave several GB free for the private feature files and caches. See [notices](NOTICE.md).

### 1 · Make the index and draft on the Mac

Start a Bash shell at the repository root. Activate the AX Python environment and set `AX` and `BB` to the absolute paths of the two private work directories. Keep the same shell for subsequent Mac steps.

```bash
set -euo pipefail
: "${AX:?Set AX to the AX work directory}" "${BB:?Set BB to the BB work directory}"
ROOT="$PWD"
TOOL="$ROOT/reproduce/ba-bc/bc"
BC="$(mktemp -d)"
cd "$BC"
printf 'Private BC files in %s\n' "$BC"
export PYTHONPATH="$TOOL/../bb:$AX/upstream:$ROOT/reproduce/av-az/ax"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=1
mkdir cache
for x in original cal.u32; do ln -s "$AX/$x" "$x"; done
for x in develop.u32 speed.u32 extra.u32 tied-choice.csv cache/tied.safetensors cache/tied.idx; do
    ln -s "$BB/$x" "$x"
done
python -B "$TOOL/shortlist.py"
python -B "$TOOL/teacher.py"
python -B "$TOOL/train.py"
python -B "$TOOL/exits.py"
shasum -a 256 cache/tied.safetensors cache/tied.idx develop.u32 speed.u32 draft.bin learned.u16 index.u16 > inputs.sha256
bash "$TOOL/run.sh" check
```

The [teacher](teacher.py) fetches the pinned WikiText-2 raw training file and checks its SHA-256 using the AX downloader. It uses 4,096 distinct 12-token prefixes at stride 512, excluding duplicate prompts and exact matches with the development or timing prompts. Only the exclusion check reads timing prompts in this step. Each prefix produces 32 greedy target tokens. The final 256 training prefixes are held out for epoch selection. The Mac uses MLX, a seed of 198712, batch size 512, 18 epochs, AdamW and a cosine learning-rate schedule. The [training code](train.py) chooses the earliest epoch with maximum agreement on the held-out trajectories. The development and evaluation prefixes do not supply training targets.

[Teacher digests](results/teacher.csv), [training curve](results/fit.csv) and [draft size](results/draft.csv) describe one run. Library changes, floating-point kernels and training nondeterminism may alter the predictor or the response to a close score. Use one frozen set of files on both machines. The run scripts compare against checksums generated in your own workspace. The archived [input manifest](results/inputs.sha256) includes the policy added after profiling.

### 2 · Check both devices and freeze the policy

Copy `inputs.sha256` and exactly the listed files to an empty private Pi directory, preserving relative names and following symlinks. Never transfer local environment directories, SSH keys, account information or unrelated files. On the Pi start at the checkout root and set `BC` to the private Pi directory.

```bash
set -euo pipefail
TOOL="$PWD/reproduce/ba-bc/bc"
cd "$BC"
vcgencmd get_throttled
vcgencmd measure_temp
bash "$TOOL/run.sh" check
```

Copy `pi4-check.csv` back to the Mac. On the Mac run

```bash
cd "$BC"
bash "$TOOL/run.sh" profile
python -B "$TOOL/oracle.py"
python -B "$TOOL/tune.py"
shasum -a 256 policy.txt >> inputs.sha256
```

[check.cpp](check.cpp) compares two-position and single-position results with an independent instance of the AX reader. The [draft oracle](oracle.py) independently evaluates the native feature vectors using NumPy and unpacks the candidate weights from the tied checkpoint. [tune.py](tune.py) uses 24 separate development prompts, the Mac timings and a fixed cost of 1.35 single-token steps per paired call. It simulates the actual advance by one or two tokens. It selects a margin and suffix length for each policy by minimum estimated cost. The tuned primary method uses the restricted view. Matched full views keep the same thresholds to isolate the change in vocabulary.

Copy `policy.txt` and the updated `inputs.sha256` to the Pi. Run the following in the respective shells on both devices, one instance per machine. Verification, generation and timing are in the same process. Logical cache state restarts at position zero on each prompt.

```bash
cd "$BC"
bash "$TOOL/run.sh" primary
```

Each test completes only after all methods agree with the greedy continuation. Every timed call includes the prompt, predictor, vocabulary readout, target verification, correction and any unused position. The process writes one private copy of the exact output per prompt. Setup, model loading, checksum checks, file output, result comparison and tokenization are outside the timed regions. This short-context reader assumes trusted files created by the accompanying converter. Its maximum sequence length is 64.

### 3 · Metal and compact predictor on the Mac

Run each timing suite separately on the Mac. The first Metal panel uses speed rows 0 through 20, including a warm-up. The second uses rows 22 through 46, with one warm-up and four repetitions of 24 prompts. All Metal comparisons are against Metal greedy output. CPU and Metal numerics differ. Do not mix their response references.

```bash
cd "$BC"
python -B "$TOOL/gpu.py"
python -B "$TOOL/stream.py"
mkdir compact
(
    cd compact
    for f in train.u32 train.f16 index.u16 cache; do ln -s "../$f" "$f"; done
    ln -s "$BB/sweep.dylib" sweep.dylib
    python -B "$TOOL/train.py" --width 256
    cmp learned.u16 ../learned.u16
    python -B "$TOOL/compact.py"
)
shasum -a 256 compact/plain.q4 compact/corrected.q4 examples.bin > compact.sha256
bash "$TOOL/run.sh" compact
```

[compact.py](compact.py) uses every twelfth training position for calibration and evaluates the FP16 and Q4 predictors on the held-out 8,192 transitions. It uses the two original affine grids and three sweeps of the BB correction with λ = 0.25. [check_compact.cpp](check_compact.cpp) compares the packed gap scan to expanded IDs, including both top scores. The measured follow-up uses the packed index for every predictive mode. It uses rows 22 through 42, so its timed CPU prompts are disjoint from the primary CPU prompts and overlap the second Metal panel.

Copy `compact.sha256` and its three listed files to the Pi. Keep the `compact/` subdirectory. Run on the Pi

```bash
cd "$BC"
bash "$TOOL/run.sh" compact
vcgencmd get_throttled
vcgencmd measure_temp
```

### 4 · Compare and audit

Return `pi4-trials.csv`, `pi4-primary.u32`, `pi4-follow.csv`, `pi4-follow.u32` and `pi4-compact-check.bin` to the Mac working directory. Then run

```bash
cd "$BC"
python -B "$TOOL/check_compact.py"
python -B "$TOOL/summary.py" --compare
```

These checks use private token arrays and hidden states. Retain all such files, downloaded data, trained weights, token lists and raw logits only in private work directories. No user prompts, network service or account login are required for inference.

To recalculate public timing summaries only, copy [results/](results/) to scratch space, change into that copy and use the same Python environment with `TOOL` pointing at this study. Run

```bash
python -B "$TOOL/summary.py"
PYTHONPATH="$TOOL:$PYTHONPATH" python -B -c 'from stream import summarize; summarize()'
```

The second command imports the Metal implementation and needs the Mac environment. The first requires Python and NumPy with `reproduce/av-az/ax` on `PYTHONPATH`. No model or token file is used by these two summary commands.
