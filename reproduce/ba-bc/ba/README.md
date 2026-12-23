# BA · Learning which vocabulary rows to score

**The 64-direction filter missed 33 of 12,288 choices made by the full Q8 draft.** In the optimized build it recovered 24 choices and lost six compared with a calibrated list. Scoring was faster on both CPUs, while the file grew from 1,204,256 to 2,218,008 bytes. The timing starts with hidden states already supplied. A separate target must still check the guesses.

This test uses 6,144 candidate rows and averages 524 full dot products. The [withdrawn 512-direction estimate](https://github.com/ubiubi18/thales-runner/blob/main/CLAIMS.md#why-the-filter-result-changed) came from a different model, filter and evaluation split.

[Source and reproduction](REPRODUCE.md) · [Rights and attribution](NOTICE.md) · [Summaries](results/summary.csv) · [Paired comparisons](results/paired.csv)

## How we defined success

The earlier [five-factor rule](../../av-az/ay/README.md#can-five-soft-factors-beat-the-same-number-of-fixed-candidates) often excluded the desired row. Here the reference is the highest-scoring token from **all 15,063 unique AY shared rows**, including the original tie rule. Agreement measures whether we preserve that choice. It differs from next-token accuracy, comparison to the FP32 model and target-verified generation. Each output head sees the same final hidden state from the packed AW stories15M network. Times include query quantization, projection, search, full rescoring and argmax. We exclude the transformer body, file reads, model creation and reference comparison.

We used 640 training prefixes for fitting (40,960 states), 128 other training prefixes for tuning (8,192 states), then two validation panels of 256 and 192 new prefixes. All prefixes have 64 positions, including a common first query at BOS. The [input builder](panels_ba.py) checks distinct first 16 tokens, excluding the previous AW and AY data. The [second panel](follow_panel.py) also excludes the first. Repeated earlier positions still induce correlations.

## First test · 512 final scores

Rank all rows by how often they win during fitting. Break ties using membership in the original 512 and 4,096 lists and then token ID. Reserve some high-priority rows and stripe the remainder across groups. Compute a small set of projections of the query once, score the preprojected keys in each group and select its leaders. The final 512 slots include reserved rows. Every remaining selected row is evaluated with the original 288 signed bytes and scale. The best full score wins.

| Method | Matches / 16,384 | M1 Max µs | Pi 4 µs |
|---|---:|---:|---:|
| Complete shared head | 16,384 | 101.41 | 1,901.39 |
| Original fixed 512 | 13,921 | 3.23 | 64.80 |
| Calibrated fixed 512 | 14,410 | 2.60 | 64.65 |
| First 32 coordinates | 14,928 | 11.22 | 192.82 |
| Random orthogonal 32 | 15,061 | 11.39 | 191.63 |
| Principal components, 32 | 15,845 | 11.61 | 190.08 |
| Score-weighted 32 | **15,871** | 11.09 | 190.41 |
| Score-weighted 64 | 16,216 | 13.38 | 248.93 |
| Eight leaders per group, 64 | 16,297 | 18.74 | 255.41 |
| Wide pool, four leaders per group, 64 | 16,325 | 26.26 | 427.18 |
| Original fixed 4,096 | 16,295 | 22.13 | 507.84 |
| Calibrated fixed 4,096 | 16,312 | 16.80 | 491.18 |

With the same 256 protected rows and the same groups, learning 32 score-weighted directions recovered **943** choices versus the first 32 channels. The difference from ordinary PCA was only 26 decisions (paired 95% interval −0.073 to +0.379 percentage points). The 8,192-row pool won on speed against the calibrated fixed list on the Pi. It was slower on the Mac. Its agreement advantage of 13 decisions on this panel was inconclusive.

[Original 72 settings](results/selection.csv) · [Frozen choices](results/frozen.csv) · [Multiple leaders](results/competition.csv) · [Selected settings](results/competition-frozen.csv) · [Model sizes](results/models.csv) · [Mac](results/m1-trials.csv) · [Pi 4](results/pi4-trials.csv)

### What the directions learn

Let G be the uncentered second moment of the draft’s dequantized Q8 input, with a ridge of 0.00001 times its average diagonal. Let W contain dequantized output rows. PCA uses the leading axes of G on both sides. For score weighting, take the leading orthonormal columns U of `G^(1/2) Wᵀ W G^(1/2)`. Project a row query with `G^(−1/2) U` and the keys with `G^(1/2) U`. The paired directions are complementary. At full rank in real arithmetic their product recovers the original dot product. At low rank they retain the directions contributing most to squared output scores on the fitting distribution.

Other controls weight the rows by the square root of their win counts, or regress onto indicators of the winning row. [fit.py](fit.py) compares 16, 32 and 64 columns, fits once, then selects the number of protected entries by tuning-set survival. For the single-leader learned choices it compares score weighting, winner weighting and supervised regression. All 32-column controls use the same protection count. A subsequent search permits 1, 2, 4 or 8 leaders per group with 4,096 or 8,192 screened rows. We chose the largest tuning count, breaking ties by lower rank, fewer leaders, fewer protected rows and method name. No validation labels entered these searches.

The [reader](selector.hpp) uses integer dot products. Each axis is scaled to signed bytes. We transfer that scale to its key column before applying one common key scale. Each query projection vector is rescaled to ±127 with nearest rounding. The final scores retain the original per-row scales. Quantization, rank truncation, candidate exclusions and group collisions can all affect agreement.

## Follow-up · let the score distribution set the number of survivors

The next experiment uses 64 principal directions. For each query compute the mean and population standard deviation of its approximate scores. Keep scores at least `mean + τ × standard deviation` and rescore all survivors. An empty set falls back to one projected maximum. This rule allows an easy query and a difficult query to have different costs. There is no guaranteed bound below the pool size.

[Calibration](cut.py) uses the standardized score of the true draft winner when present in the pool. Pick the largest cutoff meeting a specified tuning count, rounded down to four decimals. We screened rank, span and threshold choices on the tuning inputs, including absolute and relative score gaps. The standardized rule reduced full rescoring. We used the original calibrated list’s tuning count (8,165) as the goal in smaller pools and 8,172 in larger ones. The selected 6,144-row case retained every available tuning winner at τ = 1.3098. All four settings were frozen before scoring this panel. They share inputs, so the best of them still merits replication.

| Method in optimized build | Matches / 12,288 | Mean full scores | M1 Max µs | Pi 4 µs |
|---|---:|---:|---:|---:|
| Complete shared head | 12,288 | 15,063 | 100.80 | 1,637.56 |
| Original fixed 4,096 | 12,234 | 4,096 | 21.62 | 443.26 |
| Calibrated fixed 4,096 | 12,237 | 4,096 | 16.55 | 415.78 |
| Wide pool, four leaders per group | 12,255 | 512 | 22.90 | 375.56 |
| Threshold, 4,096 rows | 12,224 | 368 | 11.28 | 231.88 |
| Threshold, 5,120 rows | 12,221 | 216 | 11.14 | 215.99 |
| **Threshold, 6,144 rows** | **12,255** | **524** | **15.34** | **333.23** |
| Threshold, 8,192 rows | 12,229 | 239 | 14.86 | 304.59 |

The 6,144-row filter recovered **24** choices and lost **6** against the calibrated fixed list. The net gain was 0.146 percentage points (paired 95% interval +0.041 to +0.260). It scored up to 835 full rows on a single query. Paired speed ratios were 1.079× on the Mac and 1.245× on the Pi. The file grew from **1,204,256 to 2,218,008 bytes**, including the retained rows, IDs, scales and projection data. The fixed heads have different memory layouts and kernels. Their timing difference includes both effects.

In the first build the threshold loop visited matches directly in groups of four. It took 17.99 µs against 16.57 µs for the calibrated list on the Mac and 341.04 µs against 414.00 µs on the Pi. The [optimized build](cut.cpp) gathers ascending IDs from eight-lane NEON masks before rescoring and prefetches eight survivors ahead. It adds a 4,352-byte constant table and a 16 KiB temporary index array. All methods ran again in the second build. The optimization changed no choices. Neither the projection table nor the retained dense rows fit the 8 KiB index budget of AY.

[Search results](results/cut-search.csv) · [Thresholds and bytes](results/cut-models.csv) · [Original Mac](results/m1-cut.csv) · [Original Pi](results/pi4-cut.csv) · [Optimized Mac](results/m1-pack.csv) · [Optimized Pi](results/pi4-pack.csv)

## Verification and limitations

Both processors used the **same frozen Mac-built files**. During each panel we rotate method order across positions and windows. Window zero warms the kernels and contributes agreement only. Durations are arithmetic means per query over the other 255 or 191 windows. Speedups are geometric means of paired window ratios. The intervals in [paired.csv](results/paired.csv) resample whole windows 10,000 times at a fixed seed and omit corrections for comparing multiple variants. Shared hosts, cache interactions, a small vocabulary and one model limit generalization.

The [independent matrix implementation](oracle.py) checked all **245,760** selections per device on the first panel. [The follow-up oracle](cut_oracle.py) checked **98,304** choices per device, including the number of rescored rows per window. Both used complete Q8 dot products, token tie-breaking and a separate sort or threshold implementation. There were zero mismatches. We also compared all token IDs after changing how rows are collected. [First check](results/agreement.csv) · [Second check](results/cut-agreement.csv) · [Input digests](results/inputs.sha256) · [Original panels](results/panels.csv) · [Follow-up panel](results/follow.csv)
