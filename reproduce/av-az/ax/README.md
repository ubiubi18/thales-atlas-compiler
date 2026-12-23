# AX · A full Qwen3 checkpoint through ParoQuant’s MLX backend

**Scaling alone accounted for 222 of the 223 extra correct next tokens over plain Q4.** Selecting blocks to rotate reduced perplexity further. The Thales and evenly spaced angles gave 30.378 and 30.415, with no clear winner. The unmodified ParoQuant MLX loader ran all 196 Qwen3-0.6B-Base projections. On the Mac plain Q4 still ran faster than our specialized Metal path.

[Run it locally](REPRODUCE.md) · [Raw results](results/) · [Licenses and attribution](NOTICE.md)

## Held-out predictions

The original checkpoint contains 596,049,920 BF16 parameters across 28 blocks, with a tied vocabulary. We used FP16 activations for the converted models and the same MLX affine four-bit quantizer, group size 64. Lower perplexity and more correct predictions are better.

| Method | Perplexity | Correct out of 16,384 | Changed from BF16 |
|---|---:|---:|---:|
| Original BF16 | 26.700 | 6,677 | 0 |
| Plain Q4 | 34.511 | 6,164 | 4,731 |
| Channel scaling only | 31.085 | 6,386 | 3,740 |
| Even angles allowed everywhere | 32.439 | 6,367 | 3,786 |
| Thales angles allowed everywhere | 32.470 | 6,349 | 3,801 |
| Even angles, 11 blocks selected | 30.415 | **6,415** | 3,678 |
| Thales angles, 12 blocks selected | **30.378** | 6,387 | 3,672 |

On this panel guided Thales cut perplexity by **11.98%** versus plain Q4 and gained 223 correct predictions. Scaling alone accounted for 222 of those extra correct predictions. Against scaling, selective rotation improved mean loss by 0.0230 nats per target (paired 95% interval for the difference −0.0310 to −0.0153). Against selected even angles the loss difference was −0.00123 nats (interval −0.00676 to +0.00419). This experiment supports calibration and selective use of rotations. It cannot resolve which angle family is better.

[Initial validation](results/check-quality.csv) used 32 windows. Letting all blocks rotate reduced the local error estimate but lost to scaling alone at the language level. We added a second pass that chooses blocks on the original calibration inputs. Both angle families then entered the [test panel](results/test-quality.csv) with all their decisions frozen. The [paired analysis](results/test-paired.csv) resamples the 128 windows 10,000 times at a fixed seed. Intervals describe this checkpoint and these sampled windows. They do not account for dependence across articles or multiple comparisons.

Every test window is 129 consecutive tokens from the raw WikiText-2 test stream, with fresh context, no inserted BOS, and 128 predictions. Windows start 1,024 tokens apart. This samples part of the test stream. A reset every 128 targets makes these figures unsuitable for comparing directly with the repository’s longer-context llama.cpp perplexities. [Window scores](results/test-windows.csv) and [input fingerprints](results/inputs.csv) are available.

## What makes the conversion compatible?

1. [Capture activations](convert.py) from the FP16 source on 16 disjoint validation windows of 128 tokens. Each block contains query, key, value, attention output, gate, up and down projections. For a group of 64 input channels, estimate the second moments of the input and reference weights. Use the log ratio of weight RMS to input RMS, center within the group and clip to [−2, 2]. For candidate exponents 0, 0.25 and 0.5, multiply by that exponent and exponentiate to obtain FP16 channel gains.
2. Scale the activations by those gains and divide the corresponding weight columns by the same gains. Rotate adjacent input pairs and weight pairs in the same direction. Quantize the rotated weights. Before rounding, both changes together preserve each dot product. The angle of a Thales frame with slope `t` is `2 atan(t)`. We use `t = 0, 1/5, √2 − 1, 2/3`. The even-angle control uses 0°, 22.5°, 45° and 67.5°. These sets share 0° and 45°. This is a deliberately close comparison.
3. For each of 4,480 groups across all maps, minimize the squared output error estimated using that group’s 64-by-64 activation moment matrix. A single scale rule and angle apply across the output rows. The [matrix table](results/selection.csv) records counts and costs. Cross-group terms are omitted at this stage. All methods use the same quantized embedding and output table.
4. [Select whole blocks](select_blocks.py) starting from the scaling-only network. Replace the next block with the corresponding rotation-enabled version. Retain the change only when it improves mean cross-entropy on the 2,032 calibration next-token targets by more than 0.0001 nats. The [28 steps for each family](results/selection-blocks.csv) contain all choices, including rejected changes.
5. [Load and verify](runtime.py) the converted weights. Each transformed projection has MLX packed uint32 weights, FP16 scales and biases, FP32 angles, local int16 pair indices and FP16 gains. We use one rotation stage. The first loader is the pinned upstream `paroquant.inference.backends.mlx.load.load`. Plain Q4 uses MLX-LM directly. The search is our own. Compatibility here is limited to this MLX backend and representation.

The upstream loader is permissive about unmatched keys. We independently compared every expected tensor’s name, type, shape and value. The guided model had 1,292 tensors after vocabulary quantization. A second reader then loaded the frozen cache with strict matching. **All 26,132,992 logits per model matched exactly** between the live and reloaded versions on lengths 1, 4, 7, 32 and 128. This check compares two loaders for each of the six converted files. The differences from BF16 in the first table measure a different question.

## Storage

| Bytes | Plain Q4 | ParoQuant-compatible guided Thales |
|---|---:|---:|
| Interchange safetensors file | 335,450,600 | 560,885,920 |
| Model configuration | 787 | 842 |
| Frozen packed safetensors file | 335,450,600 | 337,236,640 |
| Parameter arrays in memory | 335,372,288 | 337,092,608 |
| Additional upstream rotation cache | 0 | 1,720,320 |
| Optional CPU index on disk | 5,664 | 10,368 |

The original BF16 file is 1,192,135,096 bytes. The rotation-enabled interchange file stores the vocabulary in FP16 because the upstream loader quantizes it on load. The frozen cache stores it in four bits. The two files are alternatives at different stages. The guided cache costs **0.53% more disk space** than plain Q4. The aggregate rotation cache counts packed indices and cosine and sine arrays, excluding a gain view. No sizes include shared tokenizer files, software, process overhead, generation buffers or KV state. The [initial](results/interchange.csv) and [guided](results/guided-interchange.csv) interchange digests, and [initial](results/runtime.csv) and [guided](results/guided-runtime.csv) cache checks include file and array sizes. First-load times are single diagnostics.

## M1 Max Metal generation

[Fourteen timed prompts per method](results/metal.csv) used 24 input tokens and 32 generated tokens, batch size one. One additional prompt warmed each model. We balanced order across seven resident models and synchronized the device on every token. Timing includes KV allocation and model execution. Tokenization and text output are excluded. We force the requested length even after EOS. The first token includes prefill. The decode rate uses the last 31 tokens.

| Method | Median first token, ms | Median decode, tokens/s | Median total, ms |
|---|---:|---:|---:|
| BF16 | 46.37 | 124.90 | 291.22 |
| Plain Q4 | 38.75 | **170.57** | **221.45** |
| Scaling only | 37.55 | 107.97 | 323.56 |
| Even, selected | 38.27 | 108.89 | 323.22 |
| Thales, selected | 31.97 | 106.95 | 324.93 |

### Can we recover the speed without changing the model?

[Our specialized Metal path](specialize.py) skips rotation for the 112 scaling-only maps. For the other 84 maps one thread reads and writes an adjacent input pair. One cosine and sine per group replace the general schedule. This uses 15,360 bytes for the frames. It retains the same MLX quantized matrix multiplication. The new path matched **33,425,920 logits exactly** over four 24-token prompts and 32 greedy choices per prompt, including incremental KV updates. [Numerical check](results/special-check.csv).

| Separate paired run | Median decode, tokens/s | Median total, ms | Paired decode speed vs upstream guided |
|---|---:|---:|---:|
| Upstream guided | 106.39 | 319.64 | 1.000× |
| Specialized guided | **150.03** | **231.39** | **1.448×** |
| Plain Q4 | 172.87 | 212.77 | 1.673× |

The specialized path won [12/12 trials](results/special-trials.csv) against the upstream guided path and 3/12 against plain Q4. Its [paired decode ratio](results/special-summary.csv) against plain Q4 was 0.866×. Ratios are geometric means of paired times. We used two cycles of all six orders after warm-up. These prompts partly overlap the earlier timing set. This comparison targets a single rotation stage on adjacent pairs. It cannot substitute for general ParoQuant schedules.

## M1 Max and Raspberry Pi 4 CPU results

We checked each model on eight 32-target sequences on both hosts. There were **0 mismatches in 1,536 top choices** against the promoted MLX reference. The maximum absolute loss discrepancy was 0.0001742 nats. Comparing the two devices directly, [the private continuation check](results/cpu-agreement.csv) found **0 different tokens out of 288** in the timed sequences.

| CPU | Model | Median first token, ms | Median decode, tokens/s | Median total, ms | Paired decode speed vs plain |
|---|---|---:|---:|---:|---:|
| M1 Max | Plain Q4 | 366.15 | 16.786 | 1259.56 | 1.000× |
| M1 Max | Scaling only | 362.95 | 16.882 | 1251.49 | 0.991× |
| M1 Max | Guided Thales | 363.28 | 16.897 | 1251.03 | 1.009× |
| Pi 4 | Plain Q4 | 3469.49 | 1.772 | 11947.44 | 1.000× |
| Pi 4 | Scaling only | 3517.70 | 1.738 | 12143.51 | 0.981× |
| Pi 4 | Guided Thales | 3528.29 | 1.737 | 12178.84 | 0.978× |

One warm-up and all six trial orders used eight prompt tokens and 16 greedy outputs per request. The last 15 steps determine decode speed. The paired ratios in the [summary](results/cpu-summary.csv) use the geometric mean of elapsed-time ratios. [Mac timing](results/m1-cpu.csv) · [Pi timing](results/pi4-cpu.csv) · [Mac numerical checks](results/m1-verify.csv) · [Pi numerical checks](results/pi4-verify.csv).

The [native reader](cpu.hpp) runs all blocks directly from the same memory-mapped cache files. It uses FP32 activations, pair rotation and NEON unpacking with a single CPU thread. The optional index avoids parsing JSON inside the timed program. The portable reader and the upstream MLX implementation use different floating-point precision. The [reference check](oracle.py) therefore promotes the MLX cache to FP32 for this comparison. The CPU timing harness keeps three networks mapped, precomputes the angles, uses serial prefill and omits the output head at intermediate prompt positions. Its raw network byte count covers the fixed C++ object, including KV and logit arrays. Mapped files, the small heap arrays of per-group angles and temporary stack storage are additional.

This is a numerical and deployment check on the same weights. The Pi has no Metal backend. The portable reader is independent of llama.cpp. Timing it with one thread and shorter prompts cannot rank the earlier multithreaded GGUF systems.
