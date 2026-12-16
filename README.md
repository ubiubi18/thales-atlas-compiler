# Thales Atlas Compiler

CPU inference benchmark for lossless exponent coding, INT4 and geometric weight pairs.

Requires Python 3.12 and a C++17 compiler on little-endian Linux.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy==2.3.5 scikit-learn==1.8.0
.venv/bin/python bench.py
```

The benchmark verifies five digit classifiers and prints JSON. Add `--large` for a synthetic matrix-vector test or `--portable` to disable explicit AVX-512 kernels.

## How the Thales atlas works

Take the circle with diameter from $A=(0,0)$ to $B=(1,0)$. By Thales'
theorem, every other point $P$ on it forms a right angle $APB$.
The atlas uses the unit direction from the **center** to the point,
$d=(2P_x-1, 2P_y)$. Conversely, $P=((1+d_x)/2,d_y/2)$.
The two endpoints also give valid horizontal directions.

For example, the $5$–$12$–$13$ triangle gives $d=(12/13,5/13)$ and
$P=(25/26,5/26)$. Swapping the coordinates and changing signs gives eight
directions. Four axis directions and four normalized diagonals complete the 16 entries
in `bench.py`.

1. Pair the weights of two adjacent inputs feeding the same output. Choose
   the direction $d_k$ with the largest dot product with that pair $w$.
2. With matrix scale $s$, round $(w \cdot d_k)/s$ to the nearest integer
   and clamp it to $0$ through $15$. Store this magnitude $q$ in the high
   four bits and the direction index $k$ in the low four bits.
3. For each input pair $x$, `kernels.cpp` computes all 16 projections
   $s(x \cdot d_k)$ once. Each output looks up its projection, multiplies
   by $q$ and adds the result to its running sum.

With $s=1$, the pair $(12,5)$ uses direction 1 and magnitude 13, packed
as `0xD1`. For input $(2,3)$, the projection is 3 and the contribution
is $13 \times 3 = 39$. In general, $s q d_k$ only approximates $w$.

## Native FP4 lookup

`.venv/bin/python fp4.py` tests a synthetic expert projection. To test an
existing MXFP4 checkpoint, pass `--model` with a local safetensors file or
directory. Optionally select a projection with
`--tensor layers.0.ffn.experts.0.w1.weight`.

This path keeps the original FP4 codes and one E8M0 scale per 32 weights.
It reorders the bytes once and precomputes each input's products with the
16 possible FP4 values. The benchmark checks the result against a NumPy
reference and times lookup and direct multiplication separately. Repacking
time is reported separately. Use `--portable` to disable AVX-512 intrinsics.
