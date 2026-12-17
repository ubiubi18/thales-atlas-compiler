# Thales Atlas Compiler

CPU experiments with **one byte per weight pair**. For a given input pair,
outputs that share a direction reuse its dot product.

![The Thales circle gives direction (12, 5)/13. With input (2, 3), three outputs reuse the value 3.](thales.svg)

In the fixed atlas, the radius from the Thales circle’s center to P gives
the direction. The adaptive atlas learns a 1 KiB table of pairs per matrix.
One bit flips both signs.

## DeepSeek V4.1 Flash

Shared → per-matrix tables, compared with decoded MXFP4 weights.

| Nine matrices each | Exact pairs before correction | Relative L2 weight error |
| --- | ---: | ---: |
| Original sample | 95.67% → **99.02%** | 2.55% → 2.53% |
| Additional sample | 96.10% → **98.28%** | 2.17% → 2.16% |

Sparse corrections recovered every decoded MXFP4 weight. With corrections,
the new tables ran **1.28× and 1.20×** as fast as the previous atlas
on Gaussian inputs. INT16 VNNI ran slightly faster with 0.0021% output error.
An optional input check saves work but can miss large errors.

**Research only.** One EPYC 9V45 thread, AVX-512, simulated inputs.
Full-model speed, perplexity and ARM performance remain untested.

[Reproduce the measurements](reproduce/#matrix-specific-tables) · [Other benchmarks](reproduce/)

## License

[MIT](LICENSE) covers original contributions by `ubiubi18`, including any
rights held in `weights.npz`. Third-party licenses still apply.

The classifiers use scikit-learn’s `load_digits` subset of
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49),
by E. Alpaydin and C. Kaynak, UCI (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
