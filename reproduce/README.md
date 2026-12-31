# Reproduce the Thales Atlas results

**What can I check here?** Pick the comparison that matches your question.

| Question | Where to start | Evidence limit |
|---|---|---|
| Can two rows share a sum? | Run the [six-word scorer](poem/). | Its rows are proportional by design. On [ordinary Qwen3 weights](qwen3-thales/DIRECTIONS.md) direct arithmetic beat direction lookup. |
| Can I recover the same weights? | [Train and restore a small model](thales-spheres/REPRODUCE.md). | The integer model learned its alphabet during training. Converting a pretrained model to four bits changes it. |
| Can I finish a request sooner? | [Reuse a prefix](arm-atlas/AU2.md#consecutive-prompts) or [verify a draft on the CPU](ba-bc/bc/). | The first needs repeated input. The second delayed the first token. |
| Can several streams share KV bit for bit? | [Run the integer scheduler and Metal checks](shared-kv/#run-it). | The full-reader timings are archived. The standalone benchmark times one attention layer. |
| Can a shared document stay cached through unrelated requests? | [Compare two eviction policies on FP4 DeepSeek](deepseek-prefix/). | CPU metadata checks passed. Dual RTX 5090 measurements are pending. |
| Can two GPUs split the KV heads? | [Run the CUDA checks and paired prefill benchmark](cuda-kv/). | The driver targets compute capability 12.0. Hardware results are pending. |
| Which three-weight table worked best at 4B? | Read the [matched Qwen3 comparisons](weight-transfer/#what-the-new-controls-show). | The reports give aggregate results. The full fitter and checkpoints are outside this release. |

The custom [0.6B conversion](qwen3-thales/) also requires separate access to its weights. [Claim archive](../CLAIMS.md) · [Evidence review](../EVIDENCE.md)

[Model memory and exact recovery](thales-spheres/ram/) compares partial
caching, SSD read-ahead, packed tables and training with shared weights.
[Rebuild the comparison with Python](thales-spheres/ram/#check-the-measurements)
or [train and recover one model](thales-spheres/ram/#train-and-recover-one-model)
on Apple Silicon.

[One and two spheres versus Cartesian grids](thales-spheres/grids/) compares
18 layouts across eight seeds. [Reproduce the results](thales-spheres/grids/METHOD.md#run-the-comparison)
or inspect the training and cache checks with Python alone.

For [Thales spheres](thales-spheres/), inspect results from 144 checkpoints
with Python alone or [train one six-sphere example](thales-spheres/REPRODUCE.md)
from Tiny Shakespeare. The full study includes Apple Silicon generation
and a separate comparison of SSD and in-memory lookups.

[BD and BE on Qwen3-1.7B-Base and Qwen3-4B-Base](bd-be/) extend the Q4 rounding
and verified decoding studies. [Use the two-device recipe](bd-be/REPRODUCE.md)
to prepare one checkpoint at a time on Apple Silicon and test the same files on a Pi 4.

For [BA–BC](ba-bc/), start with [BA’s draft vocabulary test](ba-bc/ba/REPRODUCE.md)
or [BB’s Qwen3 conversion](ba-bc/bb/REPRODUCE.md). The [BC speculative decoder](ba-bc/bc/REPRODUCE.md)
uses BB’s corrected checkpoint. The Mac creates the frozen inputs for both ARM processors.

For the [AV–AZ experiments on Raspberry Pi 4 and Apple M1 Max](av-az/), follow the
per-study instructions. The [tensor power and angle comparison](av-az/geometry.md)
runs with Python alone.

The main suite needs x86-64 Linux, Python 3.12, a C++17 compiler and
AVX-512 F, BW and VNNI. Its reference machine
used one AMD EPYC 9V74 thread and GCC 14.2.0.

```sh
git clone --depth 1 https://github.com/ubiubi18/thales-atlas-compiler.git
cd thales-atlas-compiler
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.3.5 scikit-learn==1.8.0
.venv/bin/python reproduce/fetch_sample.py sample
.venv/bin/python reproduce/run.py . --sample sample --vnni > results.json
.venv/bin/python reproduce/verify_vnni.py . sample int16 > int16.json
```

Use `--vnni int16` to run the full suite with INT16 instead of INT8.
Without VNNI, omit `--vnni` and skip the last command. For atlas and INT4
alone, also skip the download and omit `--sample sample`.

Use an empty sample directory. The script downloads about 58 MB from a
[pinned DeepSeek-V4.1-Flash-1214 revision](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
using HTTP byte ranges. It checks all 18 weight and scale hashes against
[source.json](source.json). The sample covers w1, w2 and w3 for layer/expert
pairs 0/0, 19/7 and 39/23.

## Reading the results

See `summary` in `results.json`. Timing varies with hardware and system load.
Each speed ratio is the median of paired control time divided by candidate time,
using CPU time and excluding repacking. Values above 1 mean faster.

| Test | Recorded result | Method |
| --- | --- | --- |
| Digits | 96.17%, 96.56%, 96.83% | Atlas, INT4, FP32 on the same 360 examples per classifier, five classifiers |
| Atlas vs INT4 | 1.15× native, 0.41× portable | 2 × 60 pairs per build, randomized order reversed on the next pair, synthetic 16,384 × 4,096 layer |
| FP4 lookup vs tiled decode | 1.11× | 35 sweeps of nine matrices with fixed random inputs, bitwise checks on 45 projections |
| VNNI vs FP4 lookup | INT8 1.88×, INT16 1.78× | 60 paired sweeps per mode with fresh inputs |
| VNNI relative L2 error | INT8 0.535%, INT16 0.00207% | 100 × sqrt(total squared error / total reference energy) over 45 separate projections |
| Two INT16 inputs together vs separately | 1.22× | 174 wins in 180 paired sweeps, 3,240 output vectors matched bit for bit |

The AVX-512 atlas kernel uses one FP32 lookup and a magnitude multiply per pair.
The symmetric INT4 control uses two FP32 lookups and an add. Both timings
include table construction. Production INT4 dot-product kernels, Q4_0 and NF4
remain untested.

The FP4 comparisons use simulated activations and separate kernels from the atlas.
For two inputs, `project_pair16` either calls the single-input kernel twice or
decodes each weight once for both inputs. Both paths use one Python call per matrix
and include activation quantization. The speedup measures throughput for two ready
inputs to the same matrix. Routing, queueing and full-model generation are outside the test.

The last command above reports `pair16` after four warmups and 60 timed sweeps.
The [recorded result](pair16.json) pools the paired ratios from three runs,
each pinned to a different logical CPU on the same host.

See the [INT8](vnni-int8.json) and [INT16](vnni-int16.json) timings and errors.
The speed ratios use `median_paired_sweep_speedup`.
[Original results](original.json) and the [earlier rerun](rerun.json) remain available.

## Lossless storage

[Exact FP4 packet recovery](blocks.json) averaged 3.723 bits per weight on 18 sampled matrices including scales and packet overhead. [Indexed loading](av-az/az/) saved disk space and took longer than PTWM. In a separate [sign-code test](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7984428701), the proposed 26-word table made the payload larger. None of these measurements gives a full DeepSeek generation rate.

The rANS benchmarks verify every sampled byte. Run from the repository root
with the environment above. The scale test uses both expert samples and SSSE3.
The Engram test downloads 104 MB of [pinned ranges](engram_ranges.json).

```sh
.venv/bin/python reproduce/fetch_sample.py scale-sample
.venv/bin/python reproduce/fetch_sample.py scale-sample --validation
.venv/bin/python reproduce/scale.py . scale-sample > scale-run.json
.venv/bin/python -m pip install zstandard==0.25.0
.venv/bin/python reproduce/engram.py engram-sample --fetch > engram-run.json
```

**[MXFP4](scale.json)** — The sum of squared FP4 levels selects a scale
distribution per 32 weights. Across 18 matrices, 6,635,520 scale bytes
became 54,657 including tables and exceptions. One-bit flags with exceptions
used 856,890 bytes. The 106,168,320 code bytes stay unchanged. Decoding
the scales alone took 55.91 ms.

**[Engram](engram.json)** — Each of 48 heads contributes 8,192 rows.
The first half trains layer-specific frequencies. Each 4 KiB page indexes
19 independent rows. Only 162 rows needed overflow. The packed sample used
84,813,738 bytes including metadata, versus 84,035,316 for Zstd level 3
without a row index. Extrapolating overflow gives 165.64 GB for both tables
(original 202.76 GB).

| In-memory access to 48 rows | CPU time |
| --- | ---: |
| Raw copy | 1.24 µs |
| Sequential decode | 93.72 µs |
| Four interleaved decoders | 68.38 µs |

One EPYC 9V45 thread, GCC 14.2, two warmups and 20 timed trials.
Engram times sum the two layer medians. Each trial averages 512 groups of
24 random rows per layer. Mode order is shuffled. File-backed verification
runs separately. Timings exclude storage I/O, dequantization and inference.

### FP4 block packets

[TAB1](blocks.cpp) compresses both FP4 codes and scales. Mode 0 models magnitudes
by scale. Mode 1 also flags blocks missing both 0.5 and 1.5 before scaling.
Mode 2 (default) adds counts of large magnitudes for two common block types.
Sign bits, including signed zeros, survive unchanged.

| [Bits per weight](blocks.json) | Raw | Zstd 3 | Mode 0 | Mode 1 | Mode 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 40 held-out slices | 4.250 | 3.952 | 3.824 | 3.738 | **3.732** |
| 18 full matrices | 4.250 | 3.950 | 3.816 | 3.732 | **3.723** |

Each [slice](blocks_ranges.json) uses expert 317 in a different layer.
Fit on 4,096 blocks, skip 1,024, score 8,192. Full matrices fit their own
tables. Sizes include tables, framing and CRC-32 checks for packet and output.
Each packet decodes independently in a fresh process. Storage only.

```sh
python3 reproduce/test_blocks.py
.venv/bin/python reproduce/blocks.py block-sample --fetch --full scale-sample > blocks-run.json
```

For 1–368,640 blocks, supply all packed weights first (16 bytes per block,
low nibble first), then one scale byte per block. Raw fallback adds 17 bytes.

```sh
c++ -std=c++17 -O3 reproduce/blocks.cpp -o blocks
./blocks pack < matrix.raw > matrix.tab
./blocks unpack < matrix.tab > restored.raw
cmp matrix.raw restored.raw
```

## Weight error

The full run with `--sample` reports `weight_error` for 106,168,320 decoded MXFP4 weights.
Each format uses one FP32 scale per matrix. We test integer percentages of the
scale that covers the largest pair norm (atlas) or absolute weight (INT4).

| Scale search | Atlas relative L2 | INT4 relative L2 | Matrices with lower atlas MSE |
| --- | ---: | ---: | ---: |
| 40–100% (classifier grid) | 12.90% | 15.89% | 3/9 |
| 1–100% | 12.21% | 8.17% | 0/9 |

The narrower grid limits how much either format can clip outliers.
The reference is decoded FP4. Full-precision error and model perplexity remain unknown.

## Adaptive atlas

Use the same sample and environment. Omit `--time` to skip the AVX-512 BW/VBMI benchmark.

```sh
.venv/bin/python reproduce/adaptive.py . sample --time > adaptive-run.json
```

Train on two layers and test the other one, rotating through all three.
The encoder fits one scale per test matrix. The shared 1 KiB table per fold stores
128 pairs. The high bit flips both signs. Eight axis magnitudes, seven diagonal
magnitudes and 24 other pairs expand by symmetry to 253 distinct vectors including zero.

| Format | Pooled relative weight error | Median time for nine projections |
| --- | ---: | ---: |
| Fixed atlas | 12.21% | 2.09 ms |
| Symmetric INT4 | 8.17% | 2.22 ms |
| Learned 16-level scalar | 4.35% | 2.22 ms |
| Adaptive atlas | 2.55% | 1.81 ms |

The [timings](adaptive.json) pool three 180-sweep runs on separate logical CPUs,
one thread at a time on an AMD EPYC 9V45. Each sweep uses fresh simulated inputs.
Timing includes projection tables and output reordering. Fitting and packing are offline.
The adaptive kernel won 526/540 sweeps against the repo's INT4 control.

### Exact reconstruction

The adaptive table matches 95.67% of pairs. For the rest, three spare codes flag
one- or two-byte corrections. The decoder verifies all 106,168,320 FP32 values
bit for bit against the repo's MXFP4 decoder, which maps both signed zeros to +0.
This tests decoded weights only. The original FP4 codes and scale bytes can differ.

| Storage across all folds | Bytes |
| --- | ---: |
| Original MXFP4 codes and scales | 56,401,920 |
| Adaptive with corrections | 55,390,067 |
| Adaptive without corrections | 53,087,268 |
| Original codes and scales compressed separately with zlib | 52,439,999 |

Counts include tables and stream metadata, excluding common tensor shapes and file headers.
Only the uncorrected adaptive mode was timed. The corrected stream and zlib are storage tests.

## Sparse refinement

Keep the first atlas code and encode the remaining difference with a second code at
half scale. This leaves 436 of 53,084,160 pairs unmatched. For exact weights, store
those pairs as literals. The first pass is unchanged.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B reproduce/refine.py . sample --time > refine-run.json
```

Timing requires AVX-512 BW, VL, VBMI and VNNI. Omit `--time` to check storage and
reconstruction only. The loader groups corrections by output row. Each frequent
correction uses 13 bits for the input index and 3 bits for the coefficient.
The kernel skips zeros and handles rare coefficients separately.

| Nine projections | Median CPU time | Relative output error |
| --- | ---: | ---: |
| Base atlas | 2.03 ms | 2.578% |
| Two full atlas passes | 4.25 ms | 0.342% |
| Base + sparse half-scale corrections | 2.95 ms | 0.342% |
| Base + sparse corrections including literals | 2.95 ms | 0.0000815% |
| Native FP4 lookup | 2.69 ms | 0.0000224% |
| Native FP4 with INT16 VNNI | 2.11 ms | 0.00209% |

Sparse half-scale refinement beat two full passes in 177/180 sweeps (median 1.43×).
With the same inputs and base outputs already available, adding exact corrections
took 0.91 ms (2.97× the throughput of FP4 recomputation). From scratch, native FP4
won 160/180 sweeps. These are isolated projections with simulated inputs.

The exact archive uses 54,137,608 bytes. Expanding the grouped zlib stream into
sparse rows took a median 795 ms once in Python. The resulting weight buffers use
57,885,456 bytes including the base, versus 56,401,920 for native MXFP4. These counts
exclude temporary arrays and runtime overhead. All 106,168,320 decoded weights
matched bit for bit. FP32 addition order affects the outputs.

[Recorded timings](refine.json) pool three 60-sweep runs on separate logical CPUs
of an EPYC 9V45, one thread at a time. Each run uses four warmups, fresh inputs
per sweep and randomized order reversed on the next sweep. Timings include table
construction and correction work after loading. Ratios are medians of paired
times. Output error is pooled relative L2 over 45 Gaussian probes against FP64
products of the decoded MXFP4 weights. Zero and ternary probes check both layouts.

## Matrix-specific tables

After downloading the original sample above, add the [second sample](validation.json)
to the same folder. It covers layer/expert pairs 10/11, 30/17 and 38/29 from
the same revision. The loader checks all 36 hashes.

```sh
.venv/bin/python reproduce/fetch_sample.py sample --validation
OPENBLAS_NUM_THREADS=1 .venv/bin/python -B reproduce/selective.py . sample --time > selective-run.json
```

Omit `--time` to verify just the weights and sizes. Timing has the same CPU
requirements as [sparse refinement](#sparse-refinement).

The original sample uses the three shared tables from the earlier folds.
The second sample starts from one shared table trained on all nine original
matrices. At packing time, each matrix uses its **own weights** to swap in
frequent pairs. The encoder rejects a result if either misses or squared error
increase. Slot 127 can now hold a pair. Code 128 flags literal corrections.

| Per nine matrices | Original | Additional |
| --- | ---: | ---: |
| Missed pairs before → after | 2,298,707 → 520,269 | 2,069,340 → 915,191 |
| Exact archive, bytes | 53,610,164 | 53,789,293 |
| Exact runtime weight buffers, bytes | 54,296,958 | 55,077,164 |
| Native MXFP4, bytes | 56,401,920 | 56,401,920 |

All 212,336,640 decoded weights matched after correction. Counts include
nine 1 KiB tables, scales and corrections, excluding temporary storage.
Exact weight recovery still allows FP32 summation differences.

### Projection timings

Median CPU milliseconds for nine projections with Gaussian inputs.

| Mode | Original | Additional |
| --- | ---: | ---: |
| Shared table + exact corrections | 3.37 | 3.29 |
| Per matrix + exact corrections | 2.67 | 2.72 |
| Per matrix, first pass | 2.23 | 2.26 |
| Per matrix, input check | 2.54 | 2.39 |
| Native FP4 lookup | 3.16 | 3.10 |
| Native FP4 with INT16 VNNI | 2.60 | 2.60 |

With exact corrections, per-matrix tables beat the previous atlas in
169/180 and 151/180 paired sweeps. Pooled relative L2 output error against
native FP4 was 0.00008% for corrected weights and 0.00207% for INT16 VNNI.
The four per-matrix modes share the same packed weights during the benchmark.
[Raw timings](selective.json) pool three runs on separate logical CPUs of an
EPYC 9V45, one thread at a time. Each uses the same 60 seeded sweeps after
four warmups, shuffling mode order and reversing it on alternating sweeps.
Times include lookup construction and any decision and correction work.
The same probes are used across runs and samples.
Fitting, packing and loading happen offline.

### When to correct

For residual weights $R$, store $S_j=\sum_i R_{ij}^2$ once (150,528 extra
bytes per sample). Given input $x$ and first output $y$, correct when
$\sum_j S_j x_j^2 > 0.025^2\lVert y\rVert^2$. The estimate ignores cross
terms. The static control uses each matrix's relative weight error instead.

Misses below count uncorrected projections above 2.5% relative output error
against native FP4. Each row uses 540 probes. The spike test sets one
random input to the square root of the input width before RMS normalization.

| Sample and input | Above target | Missed, static → input check | Corrected, static → input check |
| --- | ---: | ---: | ---: |
| Original, Gaussian | 228 | 21 → 22 | 300 → 256 |
| Original, Spike | 205 | 54 → 6 | 300 → 206 |
| Additional, Gaussian | 1 | 1 → 1 | 0 → 0 |
| Additional, Spike | 77 | 77 → 0 | 0 → 78 |

The check caught more spikes than the static rule but took longer and missed some Gaussian cases.
Always correct when exact decoded weights are required.
