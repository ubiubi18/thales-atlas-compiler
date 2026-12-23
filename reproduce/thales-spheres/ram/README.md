# Less RAM for a character model

**Keeping the original weights** cut the persistent model allocation from 103,504 to 79,774 bytes (22.9%). Sampled throughput fell 3.3%. All tested predictions stayed identical.

**Training with shared weights** brought that allocation to 65,204 bytes (37.0% less) and increased sampled throughput by 7.8%. Mean accuracy fell just 0.006 percentage points, yet the top choice changed on 21.72% of held-out contexts. This model recovers its own trained weights exactly.

These byte counts cover the model and its cache. Process memory also includes the runtime and other allocations. The starting model uses a Cartesian grid.

This experiment uses an Apple M1 Max CPU and a small network that reads
16 characters and predicts the next one from 65 choices. The reference
is the [position-specific Cartesian model](../grids/README.md) at
[revision c503942](https://github.com/ubiubi18/thales-atlas-compiler/tree/c5039429a1ef202fd9373786aab80ae363c0c840/reproduce/thales-spheres/grids).

[All comparisons](recorded/comparison.csv) · [Check the measurements](#check-the-measurements) ·
[Train and recover one model](#train-and-recover-one-model) · [Run the full study](#run-the-full-study)

## Choosing a configuration

Memory is the median size of the actual persistent inference allocation rounded to the
nearest byte. Each Mac memory page is 16 KiB. Speeds are paired throughput ratios
against the original cached model, so higher is better. “Fixed” scores identical input
contexts without generation. The last column is extra file data for our weight recovery
method. It stays outside the inference mapping.

| Model and method | Model bytes | Pages | Sampled | Greedy | Fixed | Accuracy | Extra recovery bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original `base fast` | 103,504 | 7 | 1.000× | 1.000× | 1.000× | 49.118% | Use original archive |
| Same model `base c10` | 79,774 | 5 | 0.967× | 0.945× | 0.945× | 49.118% | 0 |
| Four pairs `r4_base c10` | 71,585 | 5 | 1.085× | 1.163× | 1.190× | 49.236% | 0 |
| **Four pairs, 48 common** `r4_d48 slim_c10` | **65,204** | **4** | **1.078×** | **1.145×** | **1.168×** | **49.112%** | **0** |
| Four pairs, 40 common `r4_d40 slim_c10` | 60,272 | 4 | 1.077× | 1.147× | 1.170× | 48.922% | 0 |
| Six pairs, 26 common `r6_d26 slim_c10` | 48,435 | 3 | 1.136× | 1.288× | 1.323× | 48.492% | 1,286 |
| Six pairs, 16 common `r6_d16q slim_c8` | 38,419 | 3 | 1.124× | 1.274× | 1.277× | 47.459% | 2,630 |
| Six pairs, 3 common `r6_d3q slim_c8` | 32,134 | 2 | 1.047× | 1.215× | 1.054× | 45.852% | 4,742 |
| Six pairs, all shared `r6_d0q slim_c8` | 31,019 | 2 | 1.024× | 1.197× | 0.996× | 44.865% | 5,126 |

Among the tested models, 31,019 bytes was the smallest that kept up with the original on
sampled generation. The 32,134-byte model was the smallest that kept up on all three
median speed measures. Both lost more than three percentage points of accuracy. For the
same seven-to-four page reduction, the 48-common version retained more accuracy than the
40-common version. Compared with the ordinary 110,672-byte expanded runner, 65,204 bytes
saves 41.1% of the model data.

The four-pair model with independent character embeddings scored higher on top-choice
accuracy on all eight runs. Its probability loss improved on four of eight. In the
48-common version, four runs improved top-choice accuracy. Mean loss was slightly worse
at 2.4901 vs 2.4857 bits per character. Accuracy on the separate sonnets text was
47.606% vs 47.626%. These results are exploratory.

## What we tested

**A. Cache common results and calculate rare ones.** Character ranks came from the
training partition only. Storing 32 full rows and the ordinary fallback weights cost
96,000 bytes and gave 0.946× throughput. Packing the fallback weights and keeping 16
rows cost 64,000 bytes at 0.669×. Computing all recent positions with the original small
runner took 64,640 bytes at 0.758× in the combined run. The extra weights and work on a
cache miss matter.

**B. Read ahead from SSD.** [The SSD test](recorded/prefetch.csv) used three 4 KiB
frames, four recent row sets and 0, 16 or 32 preloaded characters. A training-only
bigram predictor requested the most probable cold block if its absolute probability was
at least 3%. It had no access to future generated tokens. Both arms used freshly written
files, the same storage budget, blocked reads on misses and seven matched
1,024-character samples. The system file cache was disabled for the individual reads.
The SSD controller may still cache data. Both arms verified every integer score and
character against the RAM runner. The last outstanding read was charged to the timed
run.

| Common rows | Demand only, µs/character | Async forecast, µs/character | Forecast faster, trials |
|---:|---:|---:|---:|
| 0 | 10.356 | 13.013 | 0/7 |
| 16 | 3.077 | 3.788 | 1/7 |
| 32 | 1.252 | 1.445 | 3/7 |

At 32 rows, median traffic rose from 110,592 to 196,608 bytes per 1,024 characters. The
1.252 and 1.445 figures are medians for each arm. The median of paired latency ratios
was 1.051. These seven trials used the original seed 801. Hardware prefetch hints in the
in-memory kernels offered no consistent advantage either. No lookup-table SSD reads are
needed during steady-state inference in the recommended configurations.

**C. Compress the lookup rows.** Integer triples in the published grid have two odd
coordinates and one even coordinate after removing the position scale. Each row
therefore has a shared parity. Store a row origin, narrower integers, and explicit
corrections for the rare values outside the chosen range. The final NEON kernel combines
the four rows in one pass. Encoding the older gains directly at 4 and 5 bits reduced
memory further but cost throughput. For example, 25,899 bytes on the most restricted
training condition reached 0.819× of its own fast baseline. The first-pass kernels and
the fused kernels have separate measurements.

**D. Train for reuse.** The most frequent symbols have independent embeddings. Each
remaining symbol uses a learned base vector and a learned offset. The classifier still
predicts all 65 characters. A budget constraint determines the number of reusable
vectors during training. Input frequencies stay fixed. In the four-pair 48-common model,
48 independent rows and eight reusable components represent all 65 characters. Only
0.44% of held-out inputs required a second row. The `q` variants restrict embedding
coordinates to multiples of 4, 4 and 2, enabling exact eight-bit rows with corrections.

The second phase also tied adjacent gains at the oldest 8 or 12 positions, keeping their
different character projections. The kernel adds the two inputs and multiplies their sum
once by the shared weight. If a signed byte cannot represent the sum, a second dot
product adds the exact remainder. The 48-common model needed this on 8,059 of 892,187
held-out contexts. Every corrected score matched.

### Combining the approaches

The four-pair model with 48 independent common characters used 85,792 bytes
at 1.110× sampled throughput with a full-width shared table (`slim_shared`).
Keeping the 16 most frequent rows at full width and packing the rest
(`slim_mix10_16`) used 71,088 bytes at 1.054×. Packing every row
(`slim_c10`) used 65,204 bytes at 1.078×. It also avoided disk reads
during generation. All three measured the same trained checkpoint at
each seed. The mixed table took more space and ran slower than packing
every row.

## Recovery, storage and scope

- The [model table](recorded/models.csv) records 168 distinct deployed integer
  checkpoints, eight original and 160 retrained. A separate control fit reproduced the
  original seed 801 byte for byte. All archive round trips matched the 110,203-byte
  integer files. The floating-point optimizer state is outside the format.
- [The native checks](recorded/validation.json) record 12,584,297,635 comparisons with
  reference scores on the plays across many different execution paths. Repeated
  comparisons are counted. The [agreement check](recorded/agreement.csv) compares newly
  trained networks with the old model. For example, the 48-common model picked the old
  model’s exact top character on 78.28% of contexts, despite nearly equal overall
  accuracy.
- The [reload results](recorded/ready.csv) cover files containing the execution data
  and, where needed, a recovery suffix. We tested 104 files. Each restored its own
  integer model byte for byte and matched all its held-out prediction scores after
  mapping. That is another 753,898,015 checked scores. The header occupies the pointer
  slots before loading and contains no saved process pointers.
- In the 48 full-rank files, the character vectors determine all 48 recent weight
  coordinates from their precomputed sums. For the other 56, we saved the missing
  coordinates in a small suffix and solved for the remaining ones. The decoder rounds
  its numerical candidate, then requires exact integer multiplication and the original
  full-file SHA-256. We have no proof that these suffixes are minimal.
- The median archive size for the four-pair model with 48 common characters was 25,391
  bytes. Building its shared-row layout also needs the 65-symbol rank order, which the
  training JSON records. Its alternative ready file is a median 65,204 bytes including
  the mapping. It can recover the weights on its own. Regenerate the plan from the
  archive to save disk space, or keep the larger ready file for startup. Both formats
  need compatible code.
- Allocation figures count every persistent model array, index and fallback inside an
  isolated mapping. The experiment also checked page residency using `mincore`. Program
  code, temporary construction, stack buffers, OS file caches, training and
  whole-process memory are separate. The Python setup took about 40 ms for the 48-common
  replay on one seed. The median warm mapping and pointer rebinding step was about 31 µs
  across ready files. That figure excludes file checks, compilation, first touches and
  generation. Neither is a cold end-to-end startup benchmark.
- All speed comparisons are CPU batch-one measurements. The paired run timed 16 prompts
  of 128 characters with greedy and seeded sampling, plus 4,096 identical input
  contexts, across 12 randomized forward/reverse trials per seed. We report the
  reciprocal of the median per-seed latency ratio against the unchanged cached model.
  The same-model cached runner and dense runner are included separately. Other processes
  were active on the Mac. Absolute times across separate runs are less informative than
  paired ratios.
- The eight seeds share two held-out partitions of Tiny Shakespeare. The external check
  uses 90,912 sonnet targets after excluding identical 17-character windows. Neither
  corpus establishes transfer to Qwen, a large transformer, or other hardware.

## Check the measurements

From the repository root, use Python 3.12 or newer. This check uses only
the standard library. It reads the saved results without changing them.

```sh
cd reproduce/thales-spheres
python3 -B ram/summarize.py --recorded
```

The check rebuilds [245 comparisons](recorded/comparison.csv) and
[168 model records](recorded/models.csv) byte for byte. It checks the
source digests, the recorded counts, the 104 reloads and the accuracy
changes. It does not rerun inference. Each timing row contains 12 elapsed
times in nanoseconds. Divide by the row's character count to obtain
latency per character. The 66,048 measurements include the baselines.

| Experiment | Model and output checks | Paired timings |
|---|---|---|
| Individual changes | [Checks](recorded/ablation-checks.csv) | [Trials](recorded/ablation-trials.csv) |
| Shared positions and fused lookup | [Checks](recorded/combined-checks.csv) | [Trials](recorded/combined-trials.csv) |
| More tightly packed older weights | [Checks](recorded/packed-checks.csv) | [Trials](recorded/packed-trials.csv) |

For a retrained model, the `*_fast_speedup` columns compare kernels on
that same model. The `*_original_speedup` columns use the frozen original
model for the same seed. Blank cells mean that reference or workload was
absent from the experiment. The [source digests](recorded/sources.json)
distinguish the measured files from the repository versions. See
[inputs and credits](../NOTICE.md) for exclusions.

## Train and recover one model

Continue in `reproduce/thales-spheres`. Use a clean checkout on Apple
Silicon with macOS and Apple Clang. The reference run used Python
3.12.13, Torch 2.8.0, NumPy 2.5.5 and Apple Clang 17. Keep Python
assertions enabled. The native implementation and the `.ram` format
depend on the local ABI. Use only trusted files built here.

```sh
set -eu
python3.12 -m venv .venv
PYTHON=.venv/bin/python
"$PYTHON" -m pip install numpy==2.5.5 torch==2.8.0
mkdir -p data results
curl --fail --location 'https://raw.githubusercontent.com/karpathy/char-rnn/370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt' --output data/shakespeare.txt
printf '%s  %s\n' '86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed' data/shakespeare.txt | shasum -a 256 -c -
"$PYTHON" -B ram/train.py --fits r4_d48 --seeds 801 --jobs 1
"$PYTHON" -B ram/replay.py --fits r4_d48 --seed 801
python3 -B restore.py results/ram/models/r4_d48/grid_pos-801.tz
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PYTHON" -B ram/ready.py --example
```

[Replay](replay.py) needs the archive and its metadata. It compares
1,024 generated characters with the expanded runner. The [reload
check](ready.py) writes `results/ram/ready/r4_d48-801.ram`, recovers
the integer weights using only that file, then maps it and checks all
7,249,060 held-out scores. The reference seed used a 25,484-byte
archive and a 65,204-byte ready file. Both recovered the same
110,203-byte model with SHA-256
`1c357294a2a5b52bc7a508228ef0b1366dd57c73cbf6441ac027a4baca169203`.
Training can vary by platform. Every run must still reproduce its own
checkpoint exactly.

## Run the full study

Use the same environment, working directory and Tiny Shakespeare input
as above. This also downloads the [sonnets](../grids/METHOD.md#independent-text).
It trains eight original models, a control and 160 additional models.
New checkpoints and measurements go to `results/grids/` and
`results/ram/`. The scripts reuse filenames on subsequent runs.

```sh
set -eu
PYTHON=.venv/bin/python
curl --fail --location 'https://www.gutenberg.org/cache/epub/1041/pg1041.txt' --output data/pg1041.txt
printf '%s  %s\n' '4a3a5466591e30ca93b2c19daeb24770bb08833b57b1616c972b97246e23580f' data/pg1041.txt | shasum -a 256 -c -
"$PYTHON" -B grid_study.py --models grid_pos --jobs 2
"$PYTHON" -B ram/train.py --fits control --seeds 801 --jobs 1
"$PYTHON" -B ram/train.py --jobs 2
"$PYTHON" -B ram/train.py --fits r4_base r4_d48 r4_d40 r4_d32 r6_base r6_d48 r6_d32 r6_d26 r6_d16 r6_d16q r6_d3q r6_d0q --jobs 2
"$PYTHON" -B ram/prefetch.py
"$PYTHON" -B ram/evaluate.py verify
"$PYTHON" -B ram/evaluate.py time
"$PYTHON" -B ram/paired.py verify
"$PYTHON" -B ram/paired.py time
"$PYTHON" -B ram/paired.py verify --keep-packed --fits base r4_base r4_d32 r6_d16 r6_d16q r6_d0q
"$PYTHON" -B ram/paired.py time --keep-packed --fits base r4_base r4_d32 r6_d16 r6_d16q r6_d0q
"$PYTHON" -B ram/agreement.py
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PYTHON" -B ram/ready.py
"$PYTHON" -B ram/summarize.py
```
