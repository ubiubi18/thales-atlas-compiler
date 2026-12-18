# FP4 pairs from 22 projections

One input pair feeds thousands of output rows. Each row selects two of
[22 precomputed values](difference.h) and subtracts them. The projections
take less space than the mirrored table. The extra lookups took more time.

## Two rows reuse one projection

For inputs $(x,y)$, compute $T(u,v)=(ux+vy)/2$ once per mark.
If $P-Q=2(w_1,w_2)$ then $T(P)-T(Q)=w_1x+w_2y$.
The low nibble encodes the first weight. Both rows below use $(x,y)=(2,3)$ and unit scale.

| Byte | Weights | Marks | Dot product |
| --- | --- | --- | ---: |
| `0xc5` | (3, −2) | (12, 0) − (6, 4) | **12** − 12 = 0 |
| `0xc6` | (4, −2) | (12, 0) − (4, 4) | **12** − 10 = 2 |

Both rows use **T(12, 0) = 12**. All 256 bytes map to 225 numerical pairs
because E2M1 has two zeros. The original codes stay packed.

| FP32 projections per input pair | Values | Logical bytes | SIMD bytes |
| --- | ---: | ---: | ---: |
| Mirrored | 128 | 512 | 512 |
| Difference | 22 | 88 | 128 |
| Signed axes | 16 | 64 | 64 |

Difference uses two registers plus 512 bytes of selectors and 256 bytes
of padded coordinates shared across all inputs. Signed axes store eight
magnitudes per input, apply both sign bits and add. Neither reduces weight
storage. Only the existing [scale masks](fused.md) reduce the sample payload
from 112,803,840 to 107,105,824 bytes here.

## Measurements

One Xeon Platinum 8573C thread, GCC 14.2, AVX-512. Medians over
[128 paired sweeps per workload](difference_trials.csv), 32 on each of
four logical CPUs in sequence. Ratios are medians of paired times.

| Kernel | 18 projections | Six experts | Expert time / native lookup |
| --- | ---: | ---: | ---: |
| Native MXFP4 lookup | 15.65 ms | 16.19 ms | 1.000 |
| Mirrored | 19.32 ms | 19.89 ms | 1.249 |
| Difference | 22.40 ms | 23.57 ms | 1.461 |
| Signed axes | 20.70 ms | 21.76 ms | 1.346 |
| Native lookup + scale masks | 15.57 ms | 15.88 ms | 0.985 |
| BF16 dot + interleaved scales | 19.05 ms | 19.88 ms | 1.235 |
| BF16 dot + scale masks | 16.52 ms | 17.33 ms | 1.090 |

Difference took 17.2% longer than mirrored on six experts with raw scales.
Each new path matched native lookup bit for bit on 7,471,104 projection
outputs and 3,932,160 final expert outputs. Each also passed 16,516,096
numerical checks covering every finite E4M3FN input pair and FP4 byte
at unit scale. Arbitrary FP32 inputs can round differently.

The [paired harness](fused.cpp) uses 18 hash-checked DeepSeek V4.1 Flash
1214 matrices, simulated FP8 inputs, two warm-ups and alternating randomized
and reversed method order. Timings include projection setup and scale handling.
Expert chains include activation quantization, gate, up, clamped SwiGLU
and down. Loading, weight repacking and validation are excluded.
Full-model throughput, perplexity and ARM performance remain unmeasured.

## Reproduce

From the repository root, summarize all ten kernels or check the construction
with a C++17 compiler. The optional search tests all 21-mark candidates
in the axis-aligned square of side 12 using edge and multiplicity bounds.

```sh
python3 reproduce/difference.py
g++ -std=c++17 -O3 -ffp-contract=off reproduce/difference_check.cpp -o difference_check
./difference_check
./difference_check --search
```

For timings use the [fused test dependencies and both samples](fused.md#reproduce).
Omit `--cores` to use the first available CPU. Add `--smoke` for two sweeps.

```sh
python3 reproduce/difference.py --sample scale-sample --cores 1 4 2 6 --trials difference-run.csv
```

## Verification

The [sparse-ruler idea](https://itsdavis.com/solved-conjectures/results/eriksson-high-dimensional-rulers/)
is to cover the required differences with a small set of marks.
[Lean](FP4Atlas.lean) checks both constructions and the scaled integer
precision bound. [The lower bound](FP4Lower.lean) is 17 integer marks for
one subtraction. The 16-entry path uses extra sign operations.
The separate [C++ search](difference_check.cpp) excludes 21 marks inside
the square only. The global minimum is unknown. The proofs cover arithmetic only.

```sh
# Lean 4.16.0, Std only
lean reproduce/FP4Atlas.lean
lean reproduce/FP4Lower.lean
```
