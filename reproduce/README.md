# Reproduce the Thales Atlas results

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
