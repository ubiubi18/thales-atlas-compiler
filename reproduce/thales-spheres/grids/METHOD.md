# How to reproduce the one- and two-sphere comparison

## What counts as one sphere

The unit of comparison is the same 34,427-byte packet as in the
[earlier experiment](../README.md). Each of the last four character
positions has 2,048 triples. A byte selects one of 32 positive integer
triples and three signs. The first 12 positions, embeddings, biases and
output layer use the original layout. Each trained packet expands to
110,203 bytes. Only the integer inference checkpoint has an exact inverse.

A **shared sphere** uses one radius for all 8,192 recent triples. A
**shared pair** uses two radii across all four positions. A
**position-specific** design uses the position already known to the
decoder to choose a table. One sphere per position therefore permits
four radii in the model. The same distinction applies to the two-sphere
experiments. There are no extra per-triple bits.

| Design | Allowed lengths or coordinate steps |
| --- | --- |
| Original two spheres, `radial2` | 36 and 108 with 12 and 20 shapes |
| Shared sphere, `one129` | 129 with 32 shapes |
| Shared pair, `two63` | 63 and 141 with 10 and 22 shapes |
| Original and tuned Cartesian, `grid16` and `grid18` | Step 16 or 18. Positive levels (1, 3, 5, 7) × step on x and y, (2, 6) × step on z |
| `one_pos` | 69, 99, 123, 141 from oldest to newest |
| `two_pos` | (45, 99), (57, 129), (75, 141), (87, 159), each with 10 and 22 shapes |
| `grid_pos` | Steps 10, 14, 16, 18 from oldest to newest |

The fixed tables in [grid_tables.inc](../grid_tables.inc) are compiled into
the native decoder and read by the standard-library Python decoder. Each row
holds a mode, a position (4 for a shared table) and 96 coordinate bytes.
A shared table takes 98 bytes including those two identifiers. Four take
392 bytes. This is a one-time decoder cost, outside the packet and archive.
The earlier `grid16` and `radial2` already have a decoder in the original code.

## Selection and controls

[grid_design.py](../grid_design.py) enumerates positive integer triples of
exact length r with each component at most 127. It covers the positive
octant with 4,096 equal-area target samples, greedily reduces angular error
and then updates each direction to the nearest available integer point
to its cell's mean direction. Every shape has eight distinct sign choices.

Let N be the corpus length, n = floor(N/10) and m = floor(0.9N). The
validation fits train on [n, 8n) and evaluate on [8n, m). The first and last
tenths are excluded from this stage. The [validation table](validation.csv)
contains three paired seeds, 2441–2443. The first screen compared 13
designs. The smallest mean validation loss within each shared family
selected `one129`, `two63` and `grid18`. The table also includes the
position controls and another allocation of the 32 shapes between two
shared radii. Earlier experiments on this corpus informed the candidates.

All final runs use the same optimizer, initialization for a given seed,
minibatch order, quantized forward passes, five epochs and training splits
as the preceding study. The suffix test holds out [m, N) for seeds 801–803.
The prefix test holds out [0, n) for seeds 1401–1405. Each fit uses the
remaining contiguous text and no windows cross the split. The two training
segments overlap. Eight seeds measure variation in fitting these models on
one corpus. They do not represent eight independent corpora.

### Stabilizing changes during training

With the original straight-through update, the nearest code can keep
changing even as the learning rate decays. For the last two epochs the
new projection picks the nearest code to (1 − β)w + βq, where w is the
current floating-point weight triple and q is the previous discrete one.
At fractional epoch t, β = min(0.85, 0.65 × max(0, t − 3)). This is
equivalent to adding a penalty proportional to the squared distance from
the previous code. The underlying optimizer still updates w. The previous
codes are needed only during training.

The same schedule applies to all layouts. Models ending in `_plain`
disable the penalty. For `radial2` and `grid16`, the corresponding plain
controls are the original `radial2` and `grid332`. The [replays](replay.json)
check the packet, full model and score hashes against both originals at
seed 801 and the score hash against the one-sphere position pilot at 2441.
The changes column counts switched triples between the last two minibatches
of the given epoch. Zero there says nothing about earlier minibatches.

### A second test using fitted directions and chords

[grid_fit.py](../grid_fit.py) uses 4,096 synthetic triples per position.
It draws absolute Gaussian components, scales them by 45, 65, 84 or 108
and clips them at 127. Every fitted family receives the same sample.
The best single and paired radial means of that sample are 108.98 and
71.19 / 148.44. The integer test uses 109 and 71 / 147. Radius 147 has
159 available positive shapes, compared with 18 at 148. The shape fitter
maps 32 centroids to distinct allowed triples. The Cartesian control fits
four positive levels on x and y and two on z by one-dimensional clustering.

These six extra layouts were added after seeing some of the first twelve
layouts' results. Treat them as exploratory. The shared fitted sphere
(`one_fit`) uses 32 shapes. The fitted pair (`two_fit`) uses 14 and 18.
The paired Cartesian and chord controls are `cart_fit` and `chord` with
one table, and `cart_fit_pos` and `chord_pos` with one table per position.
The last four have their own three-seed validation measurements. The two
fitted radius choices came directly from the synthetic magnitudes.

A chord code selects a displacement A − B between two integer points on a
sphere of radius 117. Enumerating differences and keeping nonzero
coordinates in the int8 range gives 37,021 distinct positive shapes.
Reflecting both endpoints gives the signed weight. A short chord represents
a small weight even with a large sphere. The 32 shared shapes span 31
different lengths. The four position tables span 32, 32, 32 and 28. This tests a variable-length representation. It cannot
establish an advantage for weights constrained to one fixed radius.
The decoder stores the displacement directly. The endpoint construction
and checks run offline.

## Frozen weights and verification

[grid_audit.py](../grid_audit.py) verifies the source digests of 24
original checkpoints and measures the 65,536 recent triples in the
higher-precision `recent4` models. For a fixed radius r, a vector of
length s has minimum possible Euclidean error |s − r| even with unlimited
directions. The best common radius is the mean length. For two common
radii, sorting the lengths and checking each possible division into two
groups gives the exact one-dimensional optimum. Each group uses its mean.
Dividing total squared error by three times the triple count and taking
the square root gives RMSE per scalar in integer units. The finite-table
comparison enumerates all 32 positive shapes with matching signs.
These are approximation errors on frozen weights, separate from the
lossless recovery checks of newly fitted integer models.

[grid_verify.py](../grid_verify.py) compares every integer score produced
by four native paths against each training run's digest. It exercises all
bytes of each supported table at every position, including unused codes,
and rejects unavailable tables. It also checks greedy and sampled generation.
The fast CPU timing uses 16 prompts of 128 generated characters each,
temperature one and sampler seed 75. Each of 12 trials uses a shuffled
execution order and its reverse. The time excludes loading. Different
models can generate different text. All layouts use the same cached
inference loop. The load times measure 21 paired in-memory installations
of a packet and its archive. They exclude process startup and file I/O.
Wall times in the training JSON include contention from concurrent fits.

### Exact cache centering

Some wider grids produced raw token contributions beyond the signed
16-bit range. The previous loader refused those cached plans and the CLI
would have used the slower exact path. For each affected position p and
hidden unit h, the [loader](../deploy.cpp) recomputes the 65 possible
integer contributions. It takes the minimum a and maximum b and chooses
the integer offset d = a + ceil((b − a)/2). It stores the contribution
minus d and adds d to that hidden unit’s bias once. Every evaluation uses
exactly one token at each position. The sum is identical for every input.

The stored values fit if and only if b − a ≤ 65,535. The largest possible
absolute raw dot product is bounded by 48 × 16 × 128 = 98,304. Four such
offsets and the original signed 16-bit bias fit comfortably in a signed
32-bit accumulator. The change needs temporary workspace at installation.
The resident table and per-token loop keep their previous sizes.

The [regression test](../check_deploy.py) covers positive and negative
offsets and a span of 65,535. A span of 65,536 or 101,376 must fail cached
installation. The existing uncached path remains available.

### Independent text

[grid_sonnets.py](../grid_sonnets.py) evaluates the frozen models on
[Shakespeare’s Sonnets, Project Gutenberg 1041](https://www.gutenberg.org/ebooks/1041).
It removes the front matter, poem numbers and license, strips indentation,
maps curly quotes to ASCII apostrophes and the em dash to a hyphen, and
removes two parentheses to fit the 65-character vocabulary. All 154 poems
are evaluated separately. Any 16-character context plus its next character
occurring anywhere in Tiny Shakespeare is excluded. This removes 299
windows and leaves 90,912 targets. The cached archive and expanded model
must agree exactly. Poetry is a separate transfer test. It is never used
to fit weights or select a layout.

## Run the comparison

From the repository root, inspect the saved summaries using Python 3.12
or newer with assertions enabled. Both commands use the standard library.

```sh
cd reproduce/thales-spheres
python3 -B grid_report.py
python3 -B summarize.py --recorded
```

For training, follow the [original environment and Tiny Shakespeare setup](../REPRODUCE.md#rebuild-one-six-sphere-model).
Continue in `reproduce/thales-spheres`. The two commands below precompute
the validation table and train all comparison models. The default runs
sequentially. Add `--jobs 3` on a machine with spare CPU cores. The outputs
are local to `results/grids`. Running a given design and seed again replaces
its local artifacts.

```sh
set -eu
PYTHON=.venv/bin/python
"$PYTHON" -B grid_study.py --split validation
"$PYTHON" -B grid_study.py
```

For just one paired example, use the following commands in place of
the full fit. The full native and sonnet reports require the complete set.

```sh
set -eu
.venv/bin/python -B grid_study.py --split suffix --seed 801 --models one129 two63 grid18
python3 -B restore.py results/grids/two63-801.tz
```

The native checks require Apple Silicon and Apple Clang. Leave the machine
idle during timing. The Gutenberg file is checked before any text is scored.

```sh
set -eu
PYTHON=.venv/bin/python
curl --fail --location 'https://www.gutenberg.org/cache/epub/1041/pg1041.txt' --output data/pg1041.txt
printf '%s  %s\n' '4a3a5466591e30ca93b2c19daeb24770bb08833b57b1616c972b97246e23580f' data/pg1041.txt | shasum -a 256 -c -
"$PYTHON" -B grid_verify.py
"$PYTHON" -B grid_sonnets.py
python3 -B grid_report.py --live --write
```

The separate frozen-weight audit requires the eight original `mix-recent4`,
`layer-radial2` and `control-grid332` checkpoints from the
[original study](../REPRODUCE.md#run-the-full-study). It checks their
byte digests before making any comparisons.

```sh
.venv/bin/python -B grid_audit.py results
```
