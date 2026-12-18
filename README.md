# Thales Atlas Compiler

One byte per weight pair. Outputs sharing a direction reuse one dot product
per input pair. The fixed atlas uses Thales circle radii as directions.
The adaptive atlas learns a 1 KiB table per matrix.

![Three weight pairs share direction (12, 5)/13. Input (2, 3) gives one projection of 3, reused as 39, 15 and 30.](thales.svg)

## DeepSeek V4.1 Flash 1214

| CPU benchmark | Measured result |
| --- | --- |
| [Fused MXFP4 scales](reproduce/fused.md) | Six experts, simulated FP8 inputs. **5.05% smaller weight payload**. Median CPU time 5.823 → 5.703 ms vs interleaved native scales. Bit-identical outputs in 384 pairs. |
| [MXFP4 projections](reproduce/#matrix-specific-tables) | Two nine-matrix samples. Per-matrix tables matched 99.02% and 98.28% of pairs. With corrections, all decoded weights matched at 1.28× and 1.20× shared-atlas throughput. |
| [MXFP4 storage](reproduce/#fp4-block-packets) | 4.250 → **3.723 bits/weight** on 18 full matrices, 3.732 on 40 held-out slices. All codes and scales recovered exactly. |
| [Engram storage](reproduce/#lossless-storage) | 393,216 FP8 rows, byte-exact random access. 103.81 → 84.81 MB (−18.30%). |

[22-point FP4 atlas](reproduce/difference.md) · 128 → 22 projections.
Exact on tested FP8 inputs. Six experts took 17.2% longer than mirrored lookup on Xeon.

**Research only.** Single-thread tests with simulated activations. Table above uses EPYC.
Fused scales won 262/384 expert trials. Native scales were faster for INT8 VNNI.
INT16 VNNI beat the corrected atlas. Engram decoding was slower than raw copies. SSD latency, ARM,
full-model speed and perplexity remain untested.

## License

[MIT](LICENSE) covers original contributions by `ubiubi18`, including any
rights held in `weights.npz`. Third-party licenses still apply.

The classifiers use scikit-learn’s `load_digits` subset of
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49),
by E. Alpaydin and C. Kaynak, UCI (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
