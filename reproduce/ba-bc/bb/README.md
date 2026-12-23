# BB · Let Q4 rounding errors cancel across channels

**Joint rounding improved text prediction at a fixed size.** Changing four-bit codes in 196 internal projections lowered WikiText-2 perplexity from 33.06 to 31.66 on 16,384 targets. Evenly spaced angles gave 31.64. On a [separate confirmation panel](results/confirm-quality.csv), correcting both the body and shared vocabulary took perplexity from 34.25 to 32.16, with 135 more correct predictions at 337,236,640 bytes. These results support joint rounding. They show no clear advantage for the Thales angles over the evenly spaced control.

[Reproduce](REPRODUCE.md) · [Rights and provenance](NOTICE.md) · [Primary results](results/fresh-quality.csv) · [Paired uncertainty](results/fresh-paired.csv) · [Native checks](results/cpu-summary.csv)

## What changed

We started from the [AX guided atlas](../../av-az/ax/README.md), a Q4 conversion with group size 64. Its angles, gains, affine scales and biases stay fixed. For the primary comparison the tied vocabulary, norms and all other tensors also stay fixed. We changed **52,572,530 of 440,401,920** internal codes. The [builder](build.py) checks 1,096 untouched tensors in each saved model. The packed parameter payload is 337,092,608 bytes. The native offset index is a separate 10,368 bytes. Dynamic activation buffers, the KV cache, runtime code, tokenizer, fitting statistics and resident memory are separate costs.

One channel might round too high exactly where another rounds too low. If the channels frequently activate together, both errors can cancel at the output. We measure this with a matrix of uncentered activation products. The key test is whether the effect persists on **other** inputs.

### Objective and implementation

Let X contain rows of clean calibration inputs after the same gain and pair rotation used at inference. Apply the reciprocal gain and the same orthogonal rotation to the FP16 source weights to obtain the target W in these coordinates. For the error E = Q − W and G = XᵀX / n, the mean squared output residual summed over rows is `tr(E G Eᵀ)`. Its diagonal-only part is the error ignoring correlations. The remainder contains the cross terms.

For each output row with column error vector e, optimize the grid code for input i while holding the others fixed. Write `s` for its signed scale, and H for G with a diagonal penalty. The update is

```text
H = G + λ diag(G)
code[i] ← clip(round(code[i] − (H e)[i] / (s H[i,i])), 0, 15)
```

Here `diag(G)` denotes a matrix with the same diagonal and zero off-diagonal entries. Leave a zero-scale or zero-curvature coordinate alone. Each accepted change is visible to the next channel. At a 64-channel boundary we recompute the gradient using all current errors. The local controls restrict the metric to disjoint pairs or to each 64-channel block. The [NEON inner loop](sweep.cpp) works across output rows, so channels can still be visited sequentially. Conversion is offline. The deployed decoder uses the same operations as the input checkpoint.

This is discrete coordinate descent, related to [QuantEase](https://arxiv.org/abs/2309.01885). We compare how far to carry the residual in the AX coordinate system. The [enumeration test](check_sweep.py) independently evaluates all sixteen levels for 8,192 coordinate decisions. The builder checks rotation identities and the quadratic calculation against explicit projection errors on held-out inputs. Individual coordinate improvements do not guarantee a global optimum or better language-model output.

## What happened to the errors

We used 10,240 positions from 80 validation windows for fitting. The following ratios use an independent diagnostic set of 1,024 positions and the original guided atlas as 100%. We sum the per-matrix mean squared projection residuals on clean inputs. Large maps can dominate this sum. The column labeled “Diagonal only” removes cross terms when measuring the same solution.

| Rounding scope | Sweeps | λ | Changed codes | Diagonal only | Full output error |
|---|---:|---:|---:|---:|---:|
| Original | 0 | – | 0% | 100% | 100% |
| Pairs | 3 | 0 | 2.16% | 104.97% | 95.57% |
| Groups of 64 | 3 | 0 | 7.59% | 127.17% | 73.38% |
| Groups of 64 | 3 | 0.25 | 6.40% | 116.52% | 71.80% |
| Full projection | 1 | 0 | 13.48% | 175.50% | 61.48% |
| Full projection | 3 | 0 | 15.60% | 175.65% | 56.72% |
| Full projection | 1 | 0.25 | 10.86% | 147.00% | 55.25% |
| **Full projection** | **3** | **0.25** | **11.94%** | **140.44%** | **49.56%** |

For the chosen solution, the diagonal part grew from 19,229 to 27,005. The cross terms changed from −73 to −17,512. The combined residual fell from 19,156 to 9,494. The stronger diagonal penalty also improved the unpenalized result after three passes. Different paths through a discrete grid can reach different solutions. This measurement is specific to the teacher’s activations.

[Totals](results/errors.csv) · [All projections](results/atlas_guided-matrices.csv) · [Matched local control](results/matched-matrices.csv) · [Frozen output digests](results/atlas_guided-models.csv)

## Does that translate into better predictions?

We selected `ridge3` by lowest mean negative log-likelihood on [4,096 validation targets](results/check-quality.csv), among the six original settings. The [decision](results/choice.csv) preceded testing. We then added a 64-channel control with the same penalty and applied the chosen rule to plain affine Q4, scaling alone and the guided even grid. These are controls for attribution. We did not reselect the algorithm on the test data.

Every test window starts with an empty context and supplies 128 next-token targets. “Fresh” uses offsets 512 tokens after each prior AX test start. “AX” repeats the earlier test panel for comparison. [Offsets and checksums](results/panels.csv) and [input builder](panels.py) document disjoint token ranges. All quality rows below use MLX on the M1 Max. Each perplexity is the exponential of mean natural-log loss over 16,384 predictions.

| Conversion | Fresh perplexity ↓ | Correct / 16,384 ↑ | AX perplexity ↓ |
|---|---:|---:|---:|
| Original BF16 | 28.69 | 6,592 | 26.70 |
| Plain Q4 | 37.15 | 6,081 | 34.51 |
| AX guided atlas | 33.06 | 6,304 | 30.38 |
| Atlas + pair corrections | 32.85 | 6,329 | 30.30 |
| Atlas + group corrections | 32.92 | 6,309 | 30.28 |
| Atlas + group corrections, λ = 0.25 | 32.61 | 6,328 | 29.96 |
| Atlas + three full sweeps, λ = 0 | 32.41 | 6,312 | 29.68 |
| **Atlas + selected full rule** | **31.66** | **6,365** | **29.38** |
| Plain Q4 + same rule | 33.08 | 6,287 | 30.50 |
| Scaling alone + same rule | 31.88 | 6,338 | 29.45 |
| Guided even grid + same rule | 31.64 | 6,353 | 29.31 |

The fresh loss change against AX was **−0.04339 nats per target** (95% paired interval −0.05250 to −0.03388). The 61 extra correct tokens correspond to +0.372 percentage points, with an interval of −0.024 to +0.745. The evidence for lower loss is stronger than the evidence for higher top-1 accuracy. The loss change was −0.02963 against the matched 64-channel rule (−0.03874 to −0.02061) and +0.00058 against corrected even angles (−0.00432 to +0.00550). The latter covers zero.

On the previous AX panel the selected method gained 65 correct choices against its starting point. The loss change there was −0.03338 (−0.04225 to −0.02428). The intervals use 10,000 paired resamples of whole windows. Neighboring windows may come from the same article. These are descriptive intervals across many comparisons on one checkpoint and one corpus.

[Fresh windows](results/fresh-windows.csv) · [Previous panel](results/test-quality.csv) · [Paired estimates on that panel](results/test-paired.csv) · [Control models](results/). Plain Q4 has a smaller file because it has no rotation metadata.

## Follow-up · the shared vocabulary

Qwen uses one 151,936 × 1,024 matrix for both input embeddings and final scores. Reducing the output error of this table can perturb every input. We tested the tradeoff by applying three full sweeps to the vocabulary using clean final hidden states. We compared two penalties and three protection policies, leaving either no rows, rows seen at least four times or all observed rows unchanged. Selection used the same 4,096 validation targets. The [chosen variant](results/tied-choice.csv) updated all rows with λ = 2.0. It changed 12,251,742 of 155,582,464 codes while retaining the same scales and biases. Squared weight error against the FP16 source increased 26%, while the held-out projection residual declined 83%. The [diagnostic](results/tied-error.csv) isolates those two effects.

A **third disjoint test panel** starts 768 tokens after each prior AX start. Its token windows differ from the other panels, so compare only within each column of results. All rows here score the same 16,384 targets.

| Body and shared vocabulary | Perplexity ↓ | Correct ↑ |
|---|---:|---:|
| Original BF16 | 29.86 | 6,388 |
| Plain affine Q4 | 38.30 | 5,915 |
| AX guided atlas | 34.25 | 6,091 |
| AX atlas with just the vocabulary corrected | 33.66 | 6,147 |
| Atlas with internal corrections alone | 32.78 | 6,158 |
| **Atlas with both corrections** | **32.16** | **6,226** |
| Plain Q4 with both corrections | 33.79 | 6,156 |
| Scaling alone with both corrections | 32.34 | 6,204 |
| Guided even grid with both corrections | 32.23 | 6,190 |

Correcting the vocabulary on top of the internal change improved loss by 0.01908 nats (paired interval 0.01394 to 0.02432) and top-1 accuracy by 0.415 percentage points (+0.128 to +0.696). Against the original guided atlas, both changes together reduced perplexity **6.11%**, recovered **135** correct choices and preserved all file sizes. The gap to BF16 remains. The difference in loss against the corrected even grid was −0.00209 (−0.00776 to +0.00337). The controls use exactly the same new vocabulary codes after checking the original vocabularies were identical.

[Validation choices](results/tied-validation.csv) · [Held-out scores](results/confirm-quality.csv) · [Paired intervals](results/confirm-paired.csv) · [Shared-table controls](results/shared-quality.csv) · [Control intervals](results/shared-paired.csv) · [Code](tied.py) · [Control and oracle code](shared.py)

## ARM checks and generation

The [serial decoder](native.cpp) uses the [same ARM implementation](../../av-az/ax/cpu.hpp) on an M1 Max and Raspberry Pi 4B. We verified the first 32 targets in eight fresh windows for the original guided atlas, the unpenalized 64-channel control, the selected full rule and the final vocabulary variant. Each reference was computed independently using an MLX model with the same packed codes and floating-point tensors promoted to FP32. We compared the most likely token and the natural-log loss of the next token, without asserting bitwise equality of logits.

All **1,024 choices on each device** matched the corresponding FP32 oracle. Maximum absolute loss error was below 0.000213 nats. All **288** tokens generated in timed CPU trials agreed across devices, comparing each model only to itself. For each device the first prompt was a warm-up. The six other prompts cover all permutations of the three checkpoints. Each uses eight prompt tokens and sixteen greedy output tokens. Rates count the final fifteen outputs after the first token. The times include the full transformer, output projection and token choice. CPU weights are mapped before the timed trials.

| Device | Checkpoint | Median decode tokens/s | Median prompt + generation |
|---|---|---:|---:|
| Pi 4 | AX guided atlas | 1.802 | 11.716 s |
| Pi 4 | Groups of 64 | 1.802 | 11.715 s |
| Pi 4 | Full correction, internal | 1.797 | 11.739 s |
| M1 Max CPU | AX guided atlas | 17.080 | 1.237 s |
| M1 Max CPU | Groups of 64 | 17.056 | 1.240 s |
| M1 Max CPU | Full correction, internal | 17.065 | 1.238 s |

The paired decode ratios for the full internal correction versus the original guided atlas were 0.999× on the Pi (95% interval 0.995 to 1.004) and 0.999× on the Mac (0.997 to 1.0003). We resampled log time ratios by prompt, with 10,000 draws. Only six observations underlie each CPU interval. The Pi was shared, ran the tests at reduced scheduling priority and reported no thermal throttling at the checks. The final vocabulary variant has a separate correctness check here. Its generation measurements are part of [BC](../bc/README.md).

Mac GPU measurements use [AX’s adjacent-pair kernels](../../av-az/ax/specialize.py) for the applicable checkpoints. They matched the standard rotation path on all **100,277,760** logits checked over four conversions. The warmed trials have 24 prompt tokens, 32 generated tokens, one warm-up and 24 timed prompts per method. The median rates after the first token were 165.00 tokens/s for plain Q4, 140.37 for the initial guided atlas and 143.90 for the corrected internal atlas. The latter won 11 of 24 decode comparisons with its initial model. Its geometric mean paired speed ratio was 0.977× (paired 95% interval 0.898 to 1.059). The median and paired comparisons differ because they aggregate different quantities. We have no evidence of an inference speedup from offline rounding.

The [on-disk size](results/tied-choice.csv) includes the complete packed model. No extra learned tables are needed during inference. The cross-channel method requires more conversion work, including full second-moment matrices, multiple sweeps and a clean reference network. This suite is specific to one 0.6B base model and short contexts. It does not evaluate instruction following, larger models, power or cold-start speed.

[Mac CPU](results/m1-cpu.csv) · [Pi CPU](results/pi4-cpu.csv) · [Cross-device choices](results/cpu-agreement.csv) · [Vocabulary checks](results/tied-cpu.csv) · [GPU trials](results/metal-trials.csv) · [GPU checks](results/metal-check.csv) · [GPU summary](results/metal-summary.csv) · [Paired speed ratios](results/timing-paired.csv)
