# Reproduce the Thales Atlas results

The full run needs x86-64 Linux, Python 3.12, a C++17 compiler and
AVX-512 F, BW and VNNI. The reference machine
used one AMD EPYC 9V74 thread and GCC 14.2.0.

```sh
git clone --depth 1 --branch v0.1.0 https://github.com/ubiubi18/thales-atlas-compiler.git
cd thales-atlas-compiler
python3.12 -m venv .venv
.venv/bin/python -m pip install numpy==2.3.5 scikit-learn==1.8.0
.venv/bin/python reproduce/fetch_sample.py sample
.venv/bin/python reproduce/run.py . --sample sample --vnni > results.json
```

Omit `--vnni` on CPUs without VNNI. For the atlas and INT4 tests alone,
skip the download and omit both `--sample sample` and `--vnni`.

Use an empty sample directory. The script downloads about 58 MB from a
[pinned DeepSeek-V4.1-Flash-1214 revision](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522)
using HTTP byte ranges. It checks all 18 weight and scale hashes against
[source.json](source.json). The sample covers w1, w2 and w3 for layer/expert
pairs 0/0, 19/7 and 39/23.

## Reading the results

See `summary` in `results.json`. Timing varies with hardware and system load.
Each speed ratio is the median of paired control time divided by candidate time,
using CPU time and excluding repacking. Values above 1 mean faster.

| Test | Original result | Method |
| --- | --- | --- |
| Digits | 96.17%, 96.56%, 96.83% | Atlas, INT4, FP32 on the same 360 examples per classifier, five classifiers |
| Atlas vs INT4 | 1.15× native, 0.41× portable | 2 × 60 pairs per build, randomized order reversed on the next pair, synthetic 16,384 × 4,096 layer |
| FP4 lookup vs tiled decode | 1.11× | 35 sweeps of nine matrices with fixed random inputs, bitwise checks on 45 projections |
| VNNI vs FP4 lookup | 1.94× | 60 paired sweeps of nine matrices, new inputs before each sweep |
| VNNI output error | 0.535% | 100 × sqrt(total squared error / total reference energy) over 45 separate projections |

The FP4 comparisons use simulated activations and separate kernels from the
geometric atlas. They measure individual projections. Model quality and
tokens per second remain untested.

[original.json](original.json) contains the retained measurements behind the original table.
The original VNNI record contains only summary values. [rerun.json](rerun.json) records
a fresh run of the same kernels, including raw VNNI timings and errors.
