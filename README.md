# Thales Atlas Compiler

CPU benchmarks for 4-bit neural network inference.

**Two weights, one byte.** Atlas codes use 75% less space than FP16, excluding
scales and the shared table. Reading fewer bytes and reusing dot products can
speed up inference.

![Thales circle, packed byte 0xD1 and a shared lookup giving 13 × 3 = 39.](thales.svg)

## How two outputs reuse one result

Four bits store magnitude and four select direction. At scale 1, input `(2, 3)`
projects onto direction 1 as `(2 × 12 + 3 × 5) / 13 = 3`.

| Output | Weights | Packed byte | Contribution |
| --- | --- | --- | --- |
| A | `(12, 5)` | `1101 0001` (0xD1) | `13 × 3 = 39` |
| B | `(5, 2)` | `0101 0001` (0x51) | `5 × 3 = 15` |

Both bytes end in `0001`, so both outputs reuse `lookup[1] = 3`.
The CPU computes all 16 entries once per input pair.
Rounding changes B’s contribution from 16 to 15.

<details>
<summary id="how-the-thales-atlas-works">How the Thales atlas works</summary>

On the circle with diameter $A=(0,0)$ to $B=(1,0)$, each other point $P$
forms a right angle $APB$. The unit direction from the center is
$d=(2P_x-1,2P_y)$.

The 5–12–13 triangle gives $d_1=(12/13,5/13)$. Swaps and sign changes give
eight directions. Four axis directions and four diagonals complete the 128-byte atlas.

</details>

## Run the benchmarks

> **Research prototype.** Results depend on hardware and workload.
> Full-model speed and quality remain untested.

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
```

Requires AVX-512 BW and VNNI. This mode keeps FP4 weights intact and rounds
activations to INT8. JSON reports speedup, relative L2 output error and
repacking time.

## License

[MIT](LICENSE) covers original contributions by `ubiubi18`, including any
rights held in `weights.npz`. Third-party licenses still apply.

The classifiers use scikit-learn’s `load_digits` subset of
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49),
by E. Alpaydin and C. Kaynak, UCI (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
