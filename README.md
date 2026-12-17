# Thales Atlas Compiler

CPU benchmarks for 4-bit neural network inference.

**Two weights, one byte.** Atlas codes use 75% less space than FP16, excluding
scales and the shared table. Reading fewer bytes and reusing dot products can
speed up inference.

## How one lookup serves three outputs

![All three codes end in 0001. For input (2, 3), they reuse lookup[1] = 3 with magnitudes 13, 5 and 10.](thales.svg)

For input `(2, 3)` at scale 1, the CPU computes 16 projections once.
Direction `0001` gives `(2 × 12 + 3 × 5) / 13 = 3`.

| Output | Weights | Packed byte | Contribution |
| --- | --- | --- | --- |
| A | `(12, 5)` | `1101 0001` (0xD1) | `13 × 3 = 39` |
| B | `(5, 2)` | `0101 0001` (0x51) | `5 × 3 = 15` |
| C | `(9, 4)` | `1010 0001` (0xA1) | `10 × 3 = 30` |

All three outputs share the same input and direction, so they reuse `lookup[1]`.
Quantization changes B’s contribution from 16 to 15. Lookup reuse adds no further error.

<details>
<summary id="how-the-thales-atlas-works">How the Thales atlas works</summary>

On the circle with diameter $A=(0,0)$ to $B=(1,0)$, each other point $P$
forms a right angle $APB$. The unit direction from the center is
$d=(2P_x-1,2P_y)$.

The 5–12–13 triangle gives $d_1=(12/13,5/13)$. Swaps and sign changes give
eight directions. Four axis directions and four diagonals complete the 128-byte atlas.
The nearest direction can be off by 11.31° before magnitude rounding.

</details>

## Speed and trade-offs

Speed ratios are medians of paired runs on one CPU thread. Below 1× means slower.
The fixed atlas and native FP4 tests used an AMD EPYC 9V74.

| Comparison | Result |
| --- | --- |
| Atlas vs INT4, synthetic `--large` | 1.15× with AVX-512, **0.41×** with `--portable` |
| Digit accuracy, five classifiers | Atlas 96.17%, INT4 96.56%, FP32 96.83% |

AVX-512 timings include building both formats' activation tables. The INT4 control
uses FP32 lookups and one scale per matrix. With a [wider scale search](reproduce/#weight-error),
INT4 had lower weight error on all nine DeepSeek matrices (8.17% vs 12.21% pooled relative L2).

### Adaptive atlas

One byte selects a pair from a learned table. Zero, axes and diagonals have dedicated codes.
Across nine DeepSeek matrices, **95.67% of pairs matched exactly**.

| Mode | Relative weight error | Result |
| --- | ---: | --- |
| One byte per pair | 2.55% | 1.22× the repo’s INT4 lookup speed on EPYC 9V45 with AVX-512 VBMI |
| Literal corrections | 0% | 1.79% smaller than MXFP4 including scales, speed untested |
| Half-scale refinement | 0.276% | 1.43× the throughput of two full atlas passes |
| Refinement + 436 exceptions | 0% | 4.01% smaller archive, 2.63% larger weight buffers than MXFP4 |

Each layer was held out when fitting its table. The [experiment](reproduce/#adaptive-atlas)
compares against decoded MXFP4 and counts table storage.

[Sparse refinement](reproduce/#sparse-refinement) took **0.91 ms** given the same inputs
and saved base outputs. From scratch, native FP4 was faster (2.69 vs 2.95 ms for nine
projections). Exact weights still allow small FP32 rounding differences in outputs.

### Native FP4 benchmarks

These kernels keep DeepSeek's FP4 weights and bypass the geometric atlas.
Tests use the same nine matrices, simulated inputs and one thread. Timings exclude repacking.

| Comparison | Result |
| --- | --- |
| FP4 lookup vs tiled decode | 1.11×, bit-identical outputs |
| VNNI with INT8 inputs vs FP4 lookup | 1.88×, 0.535% relative L2 output error |
| VNNI with INT16 inputs vs FP4 lookup | 1.78×, 0.00207% relative L2 output error |
| Two INT16 inputs together vs separately | **1.22×** throughput, bit-identical to separate INT16 calls |

Two inputs to the same expert can share one pass over its weights.
Each keeps its own scale and output.

[Reproduce these results](reproduce/) with the benchmark scripts, sample downloader and recorded timings.

## Run the benchmarks

Little-endian Linux, Python 3.12 and C++17.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy==2.3.5 scikit-learn==1.8.0
.venv/bin/python bench.py
```

Compare atlas, INT4, FP32, BF16 and lossless coding on five classifiers.
Add `--large` for a 16,384 × 4,096 matrix.

## Native FP4 lookup

```sh
.venv/bin/python fp4.py
```

Compare lookup and multiplication on synthetic MXFP4 weights.
For a local checkpoint, use `--model` and optionally `--tensor`.
Both scripts accept `--portable` to disable AVX-512 intrinsics.

### Optional VNNI comparison

```sh
.venv/bin/python fp4.py --vnni
.venv/bin/python fp4.py --vnni int16
```

Requires AVX-512 BW and VNNI. The default `--vnni` uses INT8 activations.
`--vnni int16` also benchmarks two inputs together.

## Research disclaimer

Results depend on hardware and workload. Full-model speed, perplexity,
peak RAM, DRAM saturation and native ARM performance remain untested.

## License

[MIT](LICENSE) covers original contributions by `ubiubi18`, including any
rights held in `weights.npz`. Third-party licenses still apply.

The classifiers use scikit-learn’s `load_digits` subset of
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49),
by E. Alpaydin and C. Kaynak, UCI (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
