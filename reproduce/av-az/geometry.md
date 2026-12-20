# What the tensor power example predicts for Thales

**There is a shared selection idea. The quantity being multiplied is different.** A strong response stays large while several weaker responses shrink. That distinction matters when the best token can fail even one of the tests.

## Figure 1.3 and the eight directions

In [Step 3 of the Tate preprint](https://github.com/openai/math/blob/da599f2cecbc41da346df8a6f7af76ef37f27771/preprints/The-Tate-conjecture-for-divisors-in-positive-characteristic-December-19-2026/build/main.tex#L503-L568) a candidate shift is weighted by a matrix. The rank fraction is its rank divided by its number of columns. Both rank and the number of columns multiply under a tensor product, so the fractions multiply exactly. That identity requires no independence assumption. Its use in the proof involves distinct constructions on disjoint data. In [Figure 1.3](https://github.com/openai/math/blob/da599f2cecbc41da346df8a6f7af76ef37f27771/preprints/The-Tate-conjecture-for-divisors-in-positive-characteristic-December-19-2026/paper.pdf#page=5), one shift keeps fraction 1 and each of four others falls from ½ to 1/32. The four together fall from 2 to ⅛. These fractions measure relative algebraic dimensions. They have no probabilistic interpretation here.

The [proof outline](https://github.com/openai/math/blob/da599f2cecbc41da346df8a6f7af76ef37f27771/preprints/The-Tate-conjecture-for-divisors-in-positive-characteristic-December-19-2026/build/main.tex#L292-L311) uses a hypothetical communication saving to derive a contradiction. It explicitly builds on [Arithmetic tensor geometry](https://github.com/openai/math/blob/2c4c41bc28c6b9ea621a8ca587988cfff55c269c/preprints/Arithmetic-tensor-geometry-December-11-2026/paper.pdf). The communication procedure is part of an impossibility argument. It does not supply a working compressor for arbitrary inputs.

The [AN implementation](../arm-atlas/code/an_model.py) chooses one of eight unoriented axes by absolute dot product and stores a signed coefficient. For nonzero input v and an axis u the score

`s(u,v) = (u·v)² / ((u·u)(v·v))`

has the same axis ordering. It equals the squared inner product after normalization. The overlap of r-fold tensor powers is exactly `s(u,v)^r` by the product rule for inner products. This gives a concrete link without assuming that rank measures angular similarity.

A useful check is to try the other quantity on the same pair. Let `Pᵤ = uuᵀ` be the projection onto a unit vector u. Then `PᵤPᵥ = (u·v)uvᵀ`. Its rank is one for **any** nonorthogonal pair in the plane. An exact match and a 45° mismatch would both have rank fraction ½. Substituting these projectors directly into the rank test would lose the distinction we need.

| Candidate for horizontal input | Squared overlap | Fifth power |
|---|---:|---:|
| Horizontal (1, 0) | 1 | 1 |
| Near (12, 5) | 144/169 | 0.449137 |
| Diagonal (1, 1) | 1/2 | 0.031250 |
| Near vertical (5, 12) | 25/169 | 0.000071 |
| Vertical (0, 1) | 0 | 0 |

For a query exactly on **each** of the eight axes, the sum of the seven other scores after five powers lies between 0.960916 and 0.976606. In all eight cases the first integer power that reaches a sum at or below ⅛ is **18**. The illustration in the preprint uses four equal competitors. Our seven have different overlaps. For inputs halfway between two neighboring axes a tie persists through every positive power. For off-axis inputs even the best overlap can shrink. In exact arithmetic a positive power applied to the same nonnegative scores preserves the ordering, ties included. Building a larger tensor to pick the same maximum would waste work.

Run `python3 -B reproduce/av-az/power.py` from the repository root. This [standard-library check](power.py) reads AN’s actual axis list, constructs all 64 fifth-power comparisons with exact rational arithmetic and checks the formula. Its small diagonal rank example illustrates the figure independently of the preprint’s proof.

## What carried over to the models

- **[Earlier resonance codec](../arm-atlas/RESONANCE.md)** predicts the next 16 signed outputs using past values and a bank of damped oscillators, then pays for residuals and predictor identifiers. In the replication, Thales and even angles each took 3,555.84 bytes per position at the reported precision. Seven simple lags took 3,525.02. On a synthetic tone matched to a Thales angle, its predictor did win. These are measurements of temporal prediction. The rank product gives no criterion for a frequency to recur.
- **[AY filtering](ay/README.md#does-multiplying-filters-preserve-the-winner)** used five disjoint groups of 16 channels. Requiring all five partial scores to pass left about 216 of 15,063 rows on average, yet preserved the draft’s best row in only 239 of 1,024 cases. Bypassing the filters for the 512 most frequent rows raised this to 949. The simpler 4,096-row list kept 1,018. A useful selector needs evidence that the desired answer survives, alongside rejection of incorrect candidates. The target model still verified speculative output.
- **[Same-size shortlist test](ay/README.md#can-five-soft-factors-beat-the-same-number-of-fixed-candidates)** gave a factor of one to a passing partial dot product and ½ otherwise. On 1,152 additional query states, the highest-scoring 4,096 candidates retained the best draft token 1,011 times. Reserving 512 of the 4,096 slots for high-priority rows raised this to 1,144. A fixed list kept 1,151 and took 25.52 µs on the Mac and 472.14 µs on the Pi, against 140.08 µs and 2,807.86 µs for the protected product. The classifier can reject many rows cheaply in score space while reading more weights than the shortlist. This is a neural analogy to the figure, with no rank guarantee.
- **[AW alignment](aw/README.md)** used a separate control motivated by the question of constructive and destructive interactions. The [symmetric-powers preprint](https://github.com/openai/math/blob/25d68c071b4859f800ddbe07a3d51f37830104d2/preprints/The-Riemann-hypothesis-for-elliptic-curves-over-Q-and-their-symmetric-powers-December-19-2026/paper.pdf#page=1) studies cancellation in weighted sums of Frobenius traces. In a neural layer, correlations between activation channels control how weight errors add. Changing signs between pairs in the calibration matrix preserves its eigenvalues and pairwise diagonal blocks. It changed held-out perplexity from 3.9507 to 4.2246 and cost 652 correct predictions. That experiment tests the importance of directions in the actual activation coordinates. No theorem about number-theoretic sums is required.

The two papers are mathematical context for these comparisons. This note makes no claim of influence, proof verification, or a new inference result in either paper.
