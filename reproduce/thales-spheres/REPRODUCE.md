# Reproduce the Thales sphere study

For the [memory study](ram/README.md), you can
[check the recorded trials](ram/README.md#check-the-measurements)
with Python alone or [train and recover one model](ram/README.md#train-and-recover-one-model)
using the environment below.

For the subsequent [one- and two-sphere grid comparison](grids/README.md),
follow its [reproduction steps](grids/METHOD.md#run-the-comparison) after setting
up this environment.

## Inspect the saved evidence

From the repository root, use Python 3.12 or newer for these checks.
They require the standard library only. Keep Python assertions enabled.

```sh
cd reproduce/thales-spheres
python3 -B summarize.py --recorded
python3 -B sphere.py
python3 -B layers.py
```

[The summary](summarize.py) joins the training, compression and native
timing records by checkpoint digest. It checks the source hashes listed
in the original native report, accounting for the two [portable path changes](recorded/portable-paths.json)
and the [new decoder modes](grids/decoder-changes.json).
The checks cover the measurements supplied with this study. Verifying
scores again from weights requires training below.

The two geometry programs enumerate the alphabets, check inverse mappings
and write their output under `results/`. Compare with [sphere.json](recorded/sphere.json),
[the 256 points](recorded/sphere8.csv) and [layers.json](recorded/layers.json).
The six-sphere definitions are in [scale_code.py](scale_code.py).
Keep `recorded/` unchanged. The scripts use `results/` for local output and
can overwrite earlier runs there.

## Rebuild one six-sphere model

Continue in `reproduce/thales-spheres`. The reference run used Python
3.12.13, NumPy 2.5.5 and PyTorch 2.8.0, with two CPU training threads.
The native code targets Apple Silicon with integer dot products and
requires Apple Clang with C++17 support. Other environments may produce
a different trained checkpoint. The archive must still match its own
integer model exactly.

```sh
set -eu
python3.12 -m venv .venv
PYTHON=.venv/bin/python
"$PYTHON" -m pip install numpy==2.5.5 torch==2.8.0
mkdir -p data results
curl --fail --location 'https://raw.githubusercontent.com/karpathy/char-rnn/370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt' --output data/shakespeare.txt
printf '%s  %s\n' '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed' data/shakespeare.txt | shasum -a 256 -c -
"$PYTHON" -B example.py
python3 -B restore.py results/example/model.tz
```

[example.py](example.py) trains the rebalanced six-sphere alphabet with seed
801 for five epochs. It checks the expanded bytes and compares the SHA-256
of the weights and 7,249,060 integer scores to the measured run. The
reference has 25,885 archive bytes, 34,427 packed bytes and 110,203 expanded
bytes. Its expanded SHA-256 is
`286998cd1658a15d3c3276ebdf7811dceb8c1d4bfe946623f92cf38f1e0046da`.

## Check all four generation paths

Use the model just trained. The final parameter is the random seed for
temperature-one sampling. Zero selects greedy decoding. Each prompt must
end in at least 16 characters from the corpus alphabet.

```sh
set -eu
clang++ -std=c++17 -O3 -mcpu=native -Wall -Wextra -Werror deploy.cpp -o results/thales-run
for seed in 0 75; do
  for engine in dense dense-cache fast small; do
    case "$engine" in
      dense|dense-cache) file=expanded.bin ;;
      small) file=model.bin ;;
      fast) file=model.tz ;;
    esac
    results/thales-run "results/example/$file" "To be, or not to be" 128 "$engine" "$seed" > "results/example/$engine-$seed.txt"
    cmp "results/example/dense-$seed.txt" "results/example/$engine-$seed.txt"
  done
done
```

## Run the full study

This takes substantially longer than the one-checkpoint example. Run the
following block in the same directory after creating the environment and
downloading the corpus. The training stages produce the input files used
by the subsequent controls. The native runner and timing harness target
macOS on Apple Silicon. The SSD experiment also requires 16 KiB pages.

```sh
set -eu
PYTHON=.venv/bin/python
"$PYTHON" -B language.py --triples
"$PYTHON" -B sphere_model.py
"$PYTHON" -B sphere_model.py --shells
"$PYTHON" -B mixed.py
"$PYTHON" -B generate.py
"$PYTHON" -B replicate.py
"$PYTHON" -B cuboids.py
"$PYTHON" -B cuboids.py --layers
"$PYTHON" -B cuboids.py --grid
"$PYTHON" -B outward.py
"$PYTHON" -B six.py
"$PYTHON" -B six.py --rebalanced
"$PYTHON" -B compact.py
"$PYTHON" -B check_deploy.py
"$PYTHON" -B summarize.py
```

The native checks compile [deploy.cpp](deploy.cpp), validate extreme and
invalid packets, compare every held-out integer score and measure paired
timings. The results appear in `results/deployment-all.json`,
`results/per-seed.csv` and `results/comparison.csv`.

## Recover the frozen mixed model

This independent experiment needs the eight `mix-recent4` checkpoints
from `mixed.py` and `replicate.py`. The CPU timing and SSD experiments use
the same toolchain as the full study. Their recorded timings depend on
the machine. The SSD reference also requires the seed 801 encoded size to
match the saved experiment.

```sh
set -eu
PYTHON=.venv/bin/python
"$PYTHON" -B cells.py
"$PYTHON" -B ssd.py
"$PYTHON" -B cell_rows.py
python3 -B restore_cell.py results/posttrained-cells-801.tcl
python3 -B restore_cell.py results/outward/posttrained-six-801.tcl
python3 -B restore_cell.py results/outward/posttrained-rebalanced-801.tcl
python3 -B restore_cell.py results/outward/posttrained-power32-801.tcl
```

The standalone [row decoder](restore_cell.py) reads a matching `.tcl`
packet and `.tcr` index. It checks the pair and the reconstructed digest
without building the 2 MiB table. Add `--out new-model.bin` to write the
restored 44,667-byte packet to a new file.
