# Thales Atlas Compiler

**Two weights, one byte.** Approximate a pair with a direction and a magnitude.
Compute 16 projections once per input pair, then reuse them across outputs.

![Thales circle and byte layout. At scale 1, the weights (12, 5) become magnitude 13 and direction 1. For input (2, 3), the lookup gives 3 and the pair contributes 39.](thales.svg)

## How two outputs reuse one result

The first four bits encode the magnitude. The last four select a direction.
Both pairs are closest to direction `1`, the vector `(12/13, 5/13)`.
This example uses a shared scale of `1`.

For input `(2, 3)`, the CPU computes one value per direction.

`lookup[1] = (2 × 12 + 3 × 5) / 13 = 3`

| Output | Weights | Packed byte | Contribution |
| --- | --- | --- | --- |
| A | `(12, 5)` | `1101 0001` (0xD1) | `13 × 3 = 39` |
| B | `(5, 2)` | `0101 0001` (0x51) | `5 × 3 = 15` |

Both bytes end in **`0001`**. The input and direction are
the same, so the CPU looks up `3` for both outputs and multiplies by each
magnitude. Thousands of outputs can share this 16-entry table. The CPU
rebuilds it for the next input pair.

For B, the encoder rounds `(5 × 12 + 2 × 5) / 13` to `5`. This changes
the original contribution from `2 × 5 + 3 × 2 = 16` to `15`.

<details>
<summary id="how-the-thales-atlas-works">How the Thales atlas works</summary>

Draw a circle with diameter $A=(0,0)$ to $B=(1,0)$. By Thales' theorem,
$APB$ is a right angle for every other point $P$ on the circle. The unit
direction from the center to $P$ is $d=(2P_x-1,2P_y)$.

The 5–12–13 triangle gives $P=(25/26,5/26)$ and $d_1=(12/13,5/13)$.
Swapping coordinates and flipping signs yields eight directions. Four axes
and four diagonals complete the 128-byte table.

1. For weights $w$ feeding one output, choose the direction $d_k$ with the largest dot product.
2. Round $(w \cdot d_k)/s$ using the matrix scale $s$ and clamp to 0–15. Store this magnitude $q$ in the high four bits and $k$ in the low four.
3. For each input pair $x$, look up $s(x \cdot d_k)$ and multiply by $q$.

The reconstructed weight pair is $s q d_k$.

</details>

> **Research prototype.** Timings depend on the CPU and workload. These
> benchmarks alone cannot establish full-model speed or accuracy.

## Run the benchmarks

Requires Python 3.12 and a C++17 compiler on little-endian Linux.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy==2.3.5 scikit-learn==1.8.0
.venv/bin/python bench.py
```

Compare geometric pairs, INT4, FP32, BF16 and lossless exponent coding on
five digit classifiers. Add `--large` for a synthetic matrix-vector test.
Both scripts accept `--portable` to disable explicit AVX-512 kernels.

## Native FP4 lookup

```sh
.venv/bin/python fp4.py
```

This separate benchmark keeps the original MXFP4 weights and one E8M0 scale
per 32 weights. It checks lookup and direct multiplication against NumPy.
Use `--model` with a local safetensors file or directory to replace the synthetic
projection. Optionally select a tensor with `--tensor layers.0.ffn.experts.0.w1.weight`.

### Optional VNNI comparison

```sh
.venv/bin/python fp4.py --vnni
```

Requires AVX-512 BW and VNNI. This mode keeps the FP4 weights and rounds
each group of 32 input activations to INT8. The result is approximate.
The JSON reports speedup and relative L2 output error against FP32 activation
lookup. Timing includes activation quantization. One-time repacking is separate.

## License

The [MIT License](LICENSE) applies to all original contributions by
`ubiubi18`, including the code, documentation, diagram and any rights
`ubiubi18` holds in `weights.npz`. Third-party libraries, datasets and
model checkpoints retain their own licenses.

The five classifiers in `weights.npz` were trained using scikit-learn’s
`load_digits` subset of [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49)
by E. Alpaydin and C. Kaynak (1998), UCI Machine Learning Repository
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
