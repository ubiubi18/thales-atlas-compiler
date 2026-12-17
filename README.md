# Thales Atlas Compiler

One byte per weight pair. Outputs sharing a direction reuse one dot product
per input pair. The fixed atlas uses Thales circle radii as directions.
The adaptive atlas learns a 1 KiB table per matrix.

![Three weight pairs share direction (12, 5)/13. Input (2, 3) gives one projection of 3, reused as 39, 15 and 30.](thales.svg)

## DeepSeek V4.1 Flash 1214

| CPU benchmark | Measured result |
| --- | --- |
| [MXFP4 projections](reproduce/#matrix-specific-tables) | Two nine-matrix samples. Per-matrix tables matched 99.02% and 98.28% of pairs. With corrections, all decoded weights matched at 1.28× and 1.20× shared-atlas throughput. |
| [MXFP4 storage](reproduce/#lossless-storage) | 18 matrices, original codes and scales preserved. 4.250 → 4.002 bits/weight (−5.83%). |
| [Engram storage](reproduce/#lossless-storage) | 393,216 FP8 rows, byte-exact random access. 103.81 → 84.81 MB (−18.30%). |

**Research only.** One EPYC 9V45 thread. Simulated activations.
INT16 VNNI beat the corrected atlas. Engram decoding was slower than raw copies. SSD latency, ARM,
full-model speed and perplexity remain untested.

## License

[MIT](LICENSE) covers original contributions by `ubiubi18`, including any
rights held in `weights.npz`. Third-party licenses still apply.

The classifiers use scikit-learn’s `load_digits` subset of
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49),
by E. Alpaydin and C. Kaynak, UCI (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
