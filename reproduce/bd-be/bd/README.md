# BD · Rounding larger Qwen3 Base models

**Correcting a shared vocabulary gave the clearest improvement.** Each model uses a single matrix both to embed the input and to score the next token. We changed its four-bit codes once, then used the same corrected matrix in three different conversions. Compared with the starting atlas conversion, correcting the body and vocabulary together lowered perplexity by **5.70% at 1.7B** and **4.98% at 4B**. Each pair of weight files has exactly the same length.

| Base checkpoint | Atlas Q4 | After body pass | After vocabulary pass | Additional correct predictions out of 32,768 |
|---|---:|---:|---:|---:|
| [1.7B](results/a/quality.csv) | 24.200 | 24.364 | **22.820** | 215 |
| [4B](results/b/quality.csv) | 18.110 | 17.903 | **17.209** | 261 |

The first three numeric columns are perplexities on WikiText-2. Lower is better. The last column compares the final conversion to the initial one. At 1.7B the body-only change reduced local projection error but slightly worsened mean next-token loss. At 4B the body pass helped, and the vocabulary change helped more.

**The angle comparison remains open.** Evenly spaced angles finished slightly ahead at 1.7B. The atlas angles were slightly ahead at 4B, by three correct predictions. The paired intervals for loss and accuracy versus the even controls include zero on both models. The evidence supports paying attention to the tied projection. It does not show a reliable advantage for the rational angle grid.

[All experiments](../) · [Generation tests](../be/) · [Reproduction commands](../REPRODUCE.md) · [Licenses and attribution](../NOTICE.md)

## What transfers from 0.6B

We applied the [BB method](../../ba-bc/bb/) to two larger, tied-vocabulary Qwen3 Base checkpoints. The conversion choices were fixed before measuring the larger models. BB used a validation search. Here we transfer its settings directly and measure each change separately.

| Checkpoint | Parameters | Layers | Hidden / MLP | Query / KV heads | Matrices rounded |
|---|---:|---:|---:|---:|---:|
| Qwen3-1.7B-Base | 1,720,574,976 | 28 | 2,048 / 6,144 | 16 / 8 | 196 + shared table |
| Qwen3-4B-Base | 4,022,468,096 | 36 | 2,560 / 9,728 | 32 / 8 | 252 + shared table |

Both have 151,936 vocabulary rows and 128 channels per attention head. The [shape checks](shapes.py) keep the residual, query and KV widths separate. The [source files](models.json) include one BF16 shard for 1.7B and three for 4B. We process each layer in turn so conversion can run without expanding the full checkpoint in memory.

1. **Build the starting grids.** [Group selection](seed.py) uses the [AX implementation](../../av-az/ax/convert.py) on 2,048 validation positions. Each group has 64 input channels. `plain` is ordinary affine Q4. `scaled` adds gains. For each of the two rotation grids we start from the scaled model and try replacing one layer at a time in order. A layer stays if mean causal loss on 2,032 calibration targets decreases by more than 0.0001 nats. The atlas angles are 0, 2 atan(1/5), π/4 and 2 atan(2/3). The even control uses 0, π/8, π/4 and 3π/8.
2. **Change the internal codes.** On clean FP16 activations from 10,240 validation positions, [coordinate descent](correct.py) makes three sweeps using the complete uncentered input covariance and a diagonal penalty of 0.25. We keep all scales, offsets, gains, rotations, normalization weights and vocabulary rows fixed. Tiling partitions output rows only. Each update still sees the error over every input channel. Separate diagnostic windows contain 1,024 positions.
3. **Change the tied table once.** We repeat three sweeps with penalty 2.0 on every row of the shared embedding and output projection, using normalized features from the clean model. We transfer exactly those same vocabulary codes to all three body variants. No token-frequency mask is applied. [The writer](shapes.py) emits layer-major safetensors. [The checks](correct.py) compare the file layouts, lengths and every tensor outside the allowed code changes.

The atlas and even models include the same number of transformation parameters. The plain model omits these fields and is slightly smaller. Within any one family the original, body-corrected and fully corrected files have identical lengths. The CPU offset file, loader, KV cache, runtime buffers, tokenizer, fitting statistics and any [BE predictor](../be/) are separate.

## Results by checkpoint

In the tables, `guided` denotes calibration-based layer selection, `ridge3` includes the internal code correction and `tied` adds the vocabulary correction. The unprefixed `ridge3` and `tied` rows use the atlas grid. Intervals in brackets are paired 95% bootstrap intervals.

### Qwen3-1.7B-Base

Of the 28 layers, validation selected 12 for the atlas grid and 14 for the even grid in their respective models. Each rotated file occupies **971,242,336 bytes**. Plain Q4 uses 968,079,856 bytes.

| Model | Perplexity ↓ | Correct / 32,768 | Top-1 | Agreement with BF16 |
|---|---:|---:|---:|---:|
| `bf16` | 20.189 | 14,275 | 43.56% | 100.00% |
| `plain` | 26.104 | 13,247 | 40.43% | 70.62% |
| `plain-ridge3` | 24.379 | 13,506 | 41.22% | 74.17% |
| `plain-tied` | 22.860 | 13,771 | 42.03% | 82.05% |
| `scaled` | 24.758 | 13,630 | 41.60% | 74.66% |
| `even_guided` | 24.342 | 13,608 | 41.53% | 74.26% |
| `even_ridge3` | 24.301 | 13,601 | 41.51% | 75.36% |
| `even_tied` | 22.756 | 13,896 | 42.41% | 84.04% |
| `atlas_guided` | 24.200 | 13,657 | 41.68% | 74.69% |
| `ridge3` | 24.364 | 13,605 | 41.52% | 75.39% |
| `tied` | 22.820 | 13,872 | 42.33% | 83.79% |

| Candidate minus control | Δ nats per target [95%] ↓ | Δ accuracy in percentage points [95%] ↑ |
|---|---:|---:|
| `ridge3` − `atlas_guided` | +0.0068 [-0.0008, +0.0147] | -0.159 [-0.418, +0.104] |
| `tied` − `ridge3` | -0.0655 [-0.0700, -0.0608] | +0.815 [+0.552, +1.083] |
| `tied` − `atlas_guided` | -0.0587 [-0.0677, -0.0493] | +0.656 [+0.314, +0.998] |
| `tied` − `plain-tied` | -0.0018 [-0.0083, +0.0047] | +0.308 [+0.073, +0.546] |
| `tied` − `even_tied` | +0.0028 [-0.0018, +0.0075] | -0.073 [-0.272, +0.119] |

The body pass changed 175,487,738 of 1,409,286,144 Q4 codes. The ratio of summed probe error after and before rounding was 0.578 using the full covariance and 1.362 using only its diagonal.

The vocabulary pass changed 28,832,753 of 311,164,928 Q4 codes. The ratio of summed probe error after and before rounding was 0.100 using the full covariance and 1.067 using only its diagonal.

See [panel scores](results/a/quality.csv), [paired contrasts](results/a/paired.csv), [matrix corrections](results/a/atlas-matrices.csv) and [all measurements](results/a/).

### Qwen3-4B-Base

Of the 36 layers, validation selected 18 for the atlas grid and 20 for the even grid in their respective models. Each rotated file occupies **2,268,858,576 bytes**. Plain Q4 uses 2,263,022,064 bytes.

| Model | Perplexity ↓ | Correct / 32,768 | Top-1 | Agreement with BF16 |
|---|---:|---:|---:|---:|
| `bf16` | 16.477 | 15,078 | 46.01% | 100.00% |
| `plain` | 19.173 | 14,424 | 44.02% | 78.49% |
| `plain-ridge3` | 18.302 | 14,575 | 44.48% | 81.19% |
| `plain-tied` | 17.614 | 14,757 | 45.03% | 86.39% |
| `scaled` | 18.749 | 14,570 | 44.46% | 80.12% |
| `even_guided` | 18.164 | 14,639 | 44.67% | 79.98% |
| `even_ridge3` | 17.914 | 14,686 | 44.82% | 82.37% |
| `even_tied` | 17.224 | 14,866 | 45.37% | 87.37% |
| `atlas_guided` | 18.110 | 14,608 | 44.58% | 79.96% |
| `ridge3` | 17.903 | 14,667 | 44.76% | 82.26% |
| `tied` | 17.209 | 14,869 | 45.38% | 87.29% |

| Candidate minus control | Δ nats per target [95%] ↓ | Δ accuracy in percentage points [95%] ↑ |
|---|---:|---:|
| `ridge3` − `atlas_guided` | -0.0115 [-0.0178, -0.0053] | +0.180 [-0.067, +0.427] |
| `tied` − `ridge3` | -0.0395 [-0.0430, -0.0361] | +0.616 [+0.391, +0.845] |
| `tied` − `atlas_guided` | -0.0511 [-0.0581, -0.0442] | +0.797 [+0.525, +1.068] |
| `tied` − `plain-tied` | -0.0233 [-0.0293, -0.0169] | +0.342 [+0.101, +0.580] |
| `tied` − `even_tied` | -0.0009 [-0.0038, +0.0021] | +0.009 [-0.168, +0.186] |

The body pass changed 489,359,245 of 3,633,315,840 Q4 codes. The ratio of summed probe error after and before rounding was 0.550 using the full covariance and 1.467 using only its diagonal.

The vocabulary pass changed 28,297,544 of 388,956,160 Q4 codes. The ratio of summed probe error after and before rounding was 0.136 using the full covariance and 1.076 using only its diagonal.

See [panel scores](results/b/quality.csv), [paired contrasts](results/b/paired.csv), [matrix corrections](results/b/atlas-matrices.csv) and [all measurements](results/b/).

## CPU checks

| Checkpoint | CPU | Correct, initial → tied / 256 | Different choices from MLX, both checks | Maximum loss error, nats | Wall time in seconds, initial → tied |
|---|---|---:|---:|---:|---:|
| [1.7B](results/a/native.csv) | M1 Max | 84 → 86 | 0 / 512 | 0.000107 | 43.35 → 43.18 |
| [1.7B](results/a/native.csv) | Pi 4 | 84 → 86 | 0 / 512 | 0.000120 | 439.96 → 413.62 |
| [4B](results/b/native.csv) | M1 Max | 90 → 94 | 0 / 512 | 0.000079 | 100.88 → 99.69 |
| [4B](results/b/native.csv) | Pi 4 | 90 → 94 | 0 / 512 | 0.000096 | 1530.79 → 1521.75 |

Both CPUs chose identical tokens for every checked position on each conversion. See the [1.7B comparison](results/a/native-agreement.csv) and [4B comparison](results/b/native-agreement.csv). Each duration covers just one pass over the check windows. CPU generation measurements and the Pi 4 storage caveat are in [BE](../be/).

## Reading the evidence

Each of the [two held-out panels](windows.py) contains 128 fresh contexts of 129 WikiText-2 test tokens. One forward pass predicts positions 2 through 129. The first panel starts at offset 512 and the second at 768 within each 1,024-token region. Pooled means cover 32,768 targets. The paired intervals use 10,000 resamples of the **128 regions**, keeping both windows together. They describe this sample. They do not model variation across languages, documents, checkpoints or independent training runs.

The [MLX evaluation](measure.py) compares BF16, plain Q4, scaled Q4 and the guided conversions on the Mac. Lower perplexity means higher geometric mean probability assigned to the observed next tokens. Top-1 accuracy measures only the winning ID. These quantities can move in different directions. The recorded window tables permit independent reconstruction of mean loss and accuracy.

The [native checks](verify.cpp) separately score the first 32 targets of eight windows from the first panel on **each** CPU. Their reference uses MLX with FP32-promoted scales and weights, closer to the native accumulation order. We record disagreements and require the maximum absolute next-token loss difference in each window to be below 0.005 nats with at most one top-1 disagreement. These 256 targets per model variant are a numerical check on the embedded reader. The headline quality estimates come from the full Mac panels. CPU timings here include reading any cold pages, computing all vocabulary scores and evaluating the observed-token loss. Use [BE](../be/) for generation throughput.
