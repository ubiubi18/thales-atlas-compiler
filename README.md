# Thales Atlas Compiler

CPU inference benchmark for lossless exponent coding, INT4 and geometric weight pairs.

Requires Python 3.12 and a C++17 compiler on little-endian Linux.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy==2.3.5 scikit-learn==1.8.0
.venv/bin/python bench.py
```

The benchmark verifies five digit classifiers and prints JSON. Add `--large` for a synthetic matrix-vector test or `--portable` to disable explicit AVX-512 kernels.
