# Reproduce BA

Use the [AW training and evaluation inputs](../../av-az/aw/REPRODUCE.md) and [AY model preparation](../../av-az/ay/REPRODUCE.md) from this checkout. Only the AW panels and the AY draft and output heads listed below are needed. Their [notices](../../av-az/ay/NOTICE.md) apply. The experiment uses ARM64, Python 3.13 with NumPy 2.3.5 on the Mac and a C++17 compiler on each host. Run the scripts without optimization flags for Python. Set `AW` and `AY` to those private work directories. Keep the checkout and all input directories separate.

## Prepare and freeze on the Mac

Start at the repository root in Bash. Use your AW Python environment.

```bash
set -euo pipefail
TOOL="$PWD/reproduce/ba-bc/ba"
: "${AW:?Set AW to the AW work directory}" "${AY:?Set AY to the AY work directory}"
WORK="$(mktemp -d)"
cd "$WORK"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=2
ln -s "$AW" aw
for file in draft.aw shared.head short512.head short4096.head; do
    ln -s "$AY/$file" "$file"
done
cp "$TOOL/results/inputs.sha256" .
shasum -a 256 -c inputs.sha256
python3 -B "$TOOL/panels_ba.py"
clang++ -O3 -mcpu=apple-m1 -ffp-contract=off -std=c++17 -Wall -Wextra "$TOOL/capture.cpp" -o capture
./capture
python3 -B "$TOOL/data.py"
python3 -B "$TOOL/fit.py"
shasum -a 256 test.f32 models.csv *.ba > trial.sha256
bash "$TOOL/run.sh"
```

The tokenizer and dataset requests are the same public APIs as in AW. [panels_ba.py](panels_ba.py) compares panel digests with the archive. Its prefix filter depends on the AW files. [data.py](data.py) writes private teacher labels from only the fitting and tuning states. The [training code](fit.py) never reads the test activations. It fits all directions on the Mac. Eigensolver signs and compiled floating-point paths can vary across platforms. For a direct hardware comparison use exactly the same files on both machines.

For the follow-up, in that shell run

```bash
python3 -B "$TOOL/cut.py"
python3 -B "$TOOL/follow_panel.py"
./capture --follow
shasum -a 256 cut*.ba static4096.ba wide.ba follow.f32 shared.head short4096.head > cut.sha256
bash "$TOOL/run_cut.sh"
```

## Pi 4 and final check

On the Pi use an identical checkout, another private directory and copies of the files named by `inputs.sha256`, `trial.sha256` and `cut.sha256`, along with those three manifests. Transfer the actual files behind any symbolic links. Start at the Pi checkout root with `WORK` pointing to the private directory there. Neither training nor extraction is repeated on the Pi.

```bash
set -euo pipefail
TOOL="$PWD/reproduce/ba-bc/ba"
cd "$WORK"
vcgencmd get_throttled
vcgencmd measure_temp
nice -n 10 bash "$TOOL/run.sh"
nice -n 10 bash "$TOOL/run_cut.sh"
vcgencmd get_throttled
vcgencmd measure_temp
```

The second script also builds the eight-row collector with `-DBA_PACK`, reruns all eight methods and checks every output byte against the first pass on that host. Copy `pi4-trials.csv`, `pi4-cut.csv`, `pi4-pack.csv`, `pi4-chosen.u16` and `pi4-follow.u16` back to the original private Mac directory. There run

```bash
python3 -B "$TOOL/oracle.py"
python3 -B "$TOOL/cut_oracle.py"
mkdir -p analysis/results
cp "$TOOL/summary.py" analysis/
cp {m1,pi4}-{trials,cut,pack}.csv agreement.csv cut-agreement.csv analysis/results/
python3 -B analysis/summary.py
```

To audit just the public totals, copy [summary.py](summary.py) and [results/](results/) together to scratch space and run `python3 -B summary.py` there. Only aggregate per-window counts and durations, selection records and digests belong in the release. All activations, candidate IDs, choices, data and model files remain in private work directories.
