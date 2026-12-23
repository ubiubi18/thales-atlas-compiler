# AW · Choosing scalar or polar codes with real activations

**Selecting polar codes for 21 of 42 inner matrices improved text likelihood on stories15M.** With cross-pair compensation, the mixed model reached 3.9507 perplexity on the replication panel vs 4.0026 for the strongest scalar control. Both used **7,895,567 bytes**. The mixed model got eight more of 32,768 next tokens right, too small a difference to establish an accuracy lead. Choosing layers by local reconstruction error alone had failed.

## Three stages of evidence

We used the first 64 eligible training prefixes (4,096 positions) for calibration and three distinct validation panels of 512 prefixes (32,768 positions) each. Only calibration entered the encoders. Each panel starts at a different offset and has a different FP32 baseline. Compare columns vertically. Lower perplexity is better. Each prediction uses the true preceding tokens.

| Compact strategy | Initial panel | Correlation study | Replication |
|---|---:|---:|---:|
| Original FP32, 60,816,028 bytes | 3.9077 | 3.8591 | 3.5079 |
| Affine INT4 | 4.9389 | — | — |
| Learned scalar at peak scale | 4.6806 | — | — |
| Scalar with calibrated scales | 4.5343 | 4.4937 | — |
| Grid chosen by weight error | 4.5425 | — | — |
| Grid chosen by projection error | 4.5657 | — | — |
| Initial layer selection by language loss | **4.5316** | 4.4761 | — |
| Scalar with cross-pair compensation | — | 4.4333 | 4.0026 |
| Scalar with equal layer-search budget | — | — | 4.0090 |
| Polar body, scalar vocabulary, compensation | — | 4.3879 | — |
| Same final grid choices, within-pair correction only | — | 4.4236 | 4.0370 |
| **Guided Thales, cross-pair compensation** | — | **4.3593** | **3.9507** |

Here and below the numbers in the main quality tables come from the M1 Max scorer. The Pi 4 repeated the [initial panel](results/pi4-quality.csv) and [replication](results/replicate-pi4-quality.csv) on the same files. We found **0 differences in 458,752 top-1 decisions** across the two devices ([first comparison](results/first-agreement.csv), [replication comparison](results/replicate-agreement.csv)). The largest absolute perplexity discrepancy was 2.79e-7 across these 14 conditions.

### What changed after the first experiment?

1. **Initial test.** Peak scaling plus frozen learned scalar levels already beats affine INT4. Finding a better scale using calibration inputs helps again. Selecting grids locally by projection error picks 20 polar matrices, but trails the calibrated scalar method in perplexity. A greedy whole-layer pass picked 34. At 4.5316 versus 4.5343 its loss advantage was inconclusive and it made 168 fewer correct predictions.
2. **Correlation study.** After seeing the first result, we added two passes of pairwise coordinate descent through each matrix. In a separate validation sample, the guided version beat the scalar version with the same correction by 109 correct predictions, 21,173 versus 21,064. The negative log-likelihood difference was −0.01682 nats per target (paired 95% interval −0.02149 to −0.01223). Both variants use the exact same tied vocabulary.
3. **Replication and search control.** The guided rule tests three layer assignments. An additional scalar-only search was allowed three candidate settings per layer and scored on a third sample. Guided Thales gave 21,951 correct versus 21,844 with equal search effort. The better scalar baseline here was the simpler corrected version at 21,943. Eight extra correct decisions are inconclusive (difference +0.024 percentage points, interval −0.253 to +0.299). The same comparison favored Thales on loss by 0.01307 nats per target (interval for Thales minus scalar −0.01751 to −0.00855). We matched the number of language-loss trials. The costs of conversion can still differ.

The final [calibration history](results/refined-calibration.csv) picked polar codes for blocks 0, 4 and 5, scalar for 1, 2 and 3. Each block contains query, key, value, attention output, gate, up and down projections. We kept the tied 32,000-row vocabulary scalar for every refined model. The single-grid and calibrated controls allow a separate judgment about the value of geometry.

## Why errors can cancel

For an activation matrix `X` and a rounded matrix `Ŵ`, let `E = Ŵ − W` and `G = XᵀX / n`. We estimate the mean squared output error with `tr(E G Eᵀ)`. For one output row, errors of two different input pairs can add or cancel. Looking at each pair alone omits these cross terms. When searching for codes, we add 3% of the mean diagonal to `G`’s diagonal for stability.

Starting from each grid’s calibrated scale, [refine.py](refine.py) tries the 256 possible codes for a pair. It updates the residual after accepting a change. The FP16 header stays fixed. One forward and one reverse pass run during conversion. The runtime has no covariance data, iteration loop or model-specific correction table. At each layer we score three choices on the calibration text, holding earlier decisions fixed and leaving subsequent layers scalar. The choices are all scalar, all polar, or the per-matrix winner on output error. [scalar_search.py](scalar_search.py) tries the scalar scale and two nearby alternatives with the same six rounds of three language-loss evaluations.

### Are cross terms useful on unseen inputs?

[The controlled comparison](coupling.py) freezes the final grid and scale decisions, then varies which channels can interact when selecting a code. The projection statistic averages squared errors normalized by each matrix’s reference output energy on the first 64 stories of the second validation panel. The cancellation ratio divides full error energy by the sum of the energies attributable to individual pairs. Below one means net cancellation. The last column uses the full 512 stories.

| Allowed updates | Mean relative MSE | Median cancellation ratio | Matrices below one | Perplexity |
|---|---:|---:|---:|---:|
| No code updates | 0.007280 | 1.002 | 19/42 | 4.4499 |
| Diagonal only | 0.006777 | 1.000 | 21/42 | 4.4171 |
| Within each pair | 0.006660 | 0.999 | 23/42 | 4.4236 |
| All input correlations | **0.004580** | **0.444** | **42/42** | **4.3593** |

Accounting for other pairs cut mean relative MSE by **31.23%** compared with within-pair updates. It also helped the all-scalar control, which showed net cancellation on all 42 matrices. This is a linear algebra property of the measured activations. No number-theoretic hypothesis enters this calculation. The polar-only body had a slightly better mean projection score yet worse perplexity than the guided model. This is another reason to keep language evaluation in the loop.

### Do the eigenvalues alone explain the effect?

We made a control that changes directions while keeping **every eigenvalue and every within-pair moment**. Let `D` be diagonal with one random sign shared by the two inputs in each pair. The conversion uses `D G D`. This is orthogonally similar to `G`, yet the signs of many correlations between pairs change. The inputs and the weights still use the original coordinates. We also retained just the leading eight directions `U₈ Λ₈ U₈ᵀ` plus the 2-by-2 diagonal blocks of the residual. Those directions account for a median 42.1% of the [activation energy](results/spectrum-matrices.csv) across the matrices.

| Conversion objective | Correct out of 32,768 | Perplexity |
|---|---:|---:|
| Each pair independently | 21,689 | 4.0370 |
| Top eight directions plus pair blocks, scrambled | 21,604 | 4.0477 |
| Top eight directions plus pair blocks, aligned | 21,790 | 4.0199 |
| Full spectrum, scrambled | 21,299 | 4.2246 |
| **Full correlations, aligned** | **21,951** | **3.9507** |

The Pi reproduced all five correct counts. The absolute perplexity differences between hosts were below 0.000001. Alignment mattered. The eight directions recovered about 20% of the full reduction in mean loss relative to pair-only correction. Disrupting the full alignment cost 652 correct predictions. The [paired difference](results/m1-spectrum-paired.csv) in loss for the full aligned control versus its scrambled counterpart was −0.0670 nats per target (95% interval −0.0739 to −0.0602). We kept the original grid choices, headers, byte budget and evaluation inputs fixed. The same seed generated the signs for the two scrambled controls. This follow-up reuses the replication panel and one realization of the signs. The intervals quantify variation across stories, without covering other signs or models. The low-rank implementation materializes a dense matrix for the experiment. No conversion speed or memory claim follows.

[Control code](spectrum.py) · [Packed-file checksums](results/spectrum-packs.csv) · [M1 Max measurements](results/m1-spectrum.csv) · [Pi 4 measurements](results/pi4-spectrum.csv)

## Direct inference on ARM

**We found no convincing throughput advantage for the mixed format.** All three readers matched the dense oracle on all 5,760 timed top-1 decisions per host. The largest per-target loss difference was under 0.000031 nats. The last column counts individual stories completed faster than the scalar control.

| CPU | Model | Median tokens/s | Geometric mean of paired speed ratios | Faster stories |
|---|---|---:|---:|---:|
| M1 Max | Scalar | 416.02 | 1.0000× | — |
| M1 Max | Polar body | 415.16 | 1.0023× | 16/30 |
| M1 Max | Guided Thales | 415.56 | 1.0024× | 14/30 |
| Pi 4 | Scalar | 50.46 | 1.0000× | — |
| Pi 4 | Polar body | 50.50 | 1.0028× | 16/30 |
| Pi 4 | Guided Thales | 50.52 | 1.0020× | 13/30 |

[Summary](results/native-summary.csv) · [M1 Max trials](results/m1-native.csv) · [Pi 4 trials](results/pi4-native.csv)

The [C++ reader](packed.hpp) works directly on the packed bytes. It builds three 256-entry tables of pairs, reads the FP16 header for each group, and computes one position at a time with NEON. It never expands the full checkpoint. The three timed networks use the same instructions. A more specialized scalar decoder could have a different cost.

[Native timing](native.cpp) uses the first 31 confirmation stories, discards one warm-up and balances the six orders of the three methods over 30 stories. Each model sees 1,920 positions. The timer includes input lookup, all layers, the complete vocabulary projection and argmax. The oracle comparison and loss calculation are outside it. One CPU thread, fixed 64-token teacher-forced sequences. Reported rates are medians, with paired ratios computed from elapsed times. This measures a reference reader. No production serving, free-running generation, GPU or power claim follows.

The packed file, network object (including lookup tables and KV storage) and reusable logit array are reported separately in the raw native CSV. Those sizes exclude allocator overhead, temporary stack, executable and framework memory. This harness loads three networks to alternate timing. File size and whole-process resident memory differ.

## Representation and reproducibility

Each matrix uses one byte per adjacent weight pair and FP16 center and scale per 256 weights. A group can cross a row boundary. A scalar byte holds two sign-and-magnitude nibbles. A polar byte holds five direction bits and three radius bits with angles `(i + ½)π/16`. The 8-byte magic, original 28-byte header, 64 bytes of shared levels, 43 grid identifiers, norms and legacy arrays are included. Every variant reserves the full header and both tables for a controlled comparison. Omitting unused constants from a dedicated scalar file could save 32 bytes. No tokenizer, text or runtime is counted.

The [two 8-element magnitude tables](levels.csv) were fixed before this test using 32 equally spaced rows from each of eight Qwen3-8B BF16 gate matrices. [Optional refit](refit.py) reproduces all 16 FP32 values. Each calibrated matrix tries 0.75, 0.85, 0.925, 1.0 and 1.1 times its per-group peak scale. Before refinement, the vocabulary score averages normalized output error and weighted input-lookup error. The initial local criterion uses the full FP32 activation moment matrix to **rank** independent encodings. Coordinate descent uses it to **change** the codes.

All quality tests load bytes back from disk. [NumPy scoring](model.py) expands them to FP32 and evaluates the complete network. [Paired intervals](evaluate.py) resample stories 10,000 times at fixed seed 20261220. They describe this sample, do not correct for multiple comparisons, and exclude between-checkpoint or training-seed variation. ASCII and prefix filters limit generalization. Each panel used the next 512 unique eligible rows from its declared offset. There is no overlap between encoded 64-token prefixes.

See [instructions](REPRODUCE.md), [licenses and related work](NOTICE.md), [initial results](results/m1-quality.csv), [second sample](results/confirm-m1-quality.csv), [replication](results/replicate-m1-quality.csv), [per-matrix coupling](results/coupling.csv) and [all result files](results/).
