# Can a recurring signal compress the return path?

**Ordinary bit packing cut traffic by 13.70% on both test samples.** A predictor that could reuse older results saved another 51–52 bytes per position. The Thales angle set and an evenly spaced set performed almost identically. We implemented [the simpler packer in the ULX3S design](PACKED.md) because it needs no memory of previous positions.

[Reproduce](RESONANCE-REPRODUCE.md) · [Per-seed trials](results/m1/resonance-trials.csv) · [Replication](results/m1/resonance-followup-trials.csv) · [Attribution](NOTICE.md)

## What crossed the link

A frozen [AN byte transformer](AN.md) calls eight linear maps at each position. The accelerator returns 896 signed integers before the host applies output gains. The experiment encodes each matrix, decodes it using only previously reconstructed values and checks every integer. This measures a lossless change in transport for an already quantized model. Model quality and parameter size stay fixed.

Each number below is a mean over five Thales-trained networks. It includes both directions, mode and width fields, residuals, padding, checksums and cycle counts. Lower is better. The one-time upload is separate here and included in the [full table](results/resonance-summary.csv).

| Encoding | First sample, bytes/position | Replication | Replication with time shuffled |
| --- | ---: | ---: | ---: |
| Fixed 30-bit receiver | 4,144.00 | 4,144.00 | 4,144.00 |
| Signed width per 16 values | 3,576.12 | 3,576.11 | 3,576.11 |
| Previous value or raw | 3,553.86 | 3,553.42 | 3,566.87 |
| Linear predictor bank | 3,539.12 | 3,541.21 | 3,560.07 |
| **Seven lags or raw** | **3,524.20** | **3,525.02** | **3,543.51** |
| Thales angles | 3,556.44 | 3,555.84 | 3,569.31 |
| Evenly spaced angles | 3,556.44 | 3,555.84 | 3,569.31 |
| Six slow frequencies added for the replication | — | 3,561.07 | 3,577.04 |

The first sample ranged from 3,573.25 to 3,579.54 bytes per position for plain packing. Packing also saved 13.70% on the evenly spaced direction model and 18.87% on the dense 8-bit model, whose fixed receiver uses 23-bit sums. The model's direction set and the codec's predictor set are separate choices.

![A repeatable low frequency loses most of its energy share after correcting for position. Simple lags give the smallest packets.](results/resonance.svg)

## What the spectral peak tells us

We removed each channel's mean within each 64-position sequence, summed squared Fourier magnitudes over channels and sequences, and counted both frequency halves except at Nyquist. For each matrix and seed we selected the strongest nonzero bin on validation. We measured the same bin on the test data without selecting it again.

In the first layer's query, key and value projection, the selected bin was one cycle per window for all five Thales seeds. Its mean share of nonconstant energy on the second sample was **31.33%**. Shuffling position order brought that to **3.15%**. Subtracting the validation mean for each channel and position before measuring the ordered sample brought it to **2.51%**. The denominator changes after subtraction. A position-dependent pattern can therefore explain much of the peak. One cycle in a finite window provides little evidence of a repeating oscillator.

A [positive control](code/resonance.cpp) used a generated undamped tone at a matching angle with cosine 5/13 and staggered channel phases. The Thales predictor used 127,906 bytes over 64 positions, against 148,738 for even angles and 182,796 for lags. This checks that the experiment can detect an advantage when a matching tone is present.

## Can we amortize a position table?

We fitted separate templates to the validation means and used a third, disjoint test sample. A tile chooses between the template and raw values with one bit. The shifted control reuses the fitted sine and cosine coefficients with the basis displaced by 16 positions. A quadratic trend uses the same parameter and selector budget.

| Method | Template bytes | Total bytes/position including setup over 8,192 positions |
| --- | ---: | ---: |
| Plain packing | 0 | 3,581.16 |
| Previous value | 0 | 3,559.04 |
| Seven lags | 0 | **3,529.10** |
| Channel mean | 3,584 | 3,559.13 |
| Mean plus sine and cosine | 11,008 | 3,552.95 |
| Same coefficients, shifted basis | 11,008 | 3,561.00 |
| Mean plus linear and quadratic terms | 11,008 | **3,547.53** |
| All 64 positions | 229,376 | 3,573.90 |

Phase alignment helped. An equally sized quadratic fitted the data better. The full table gave the smallest steady-state cost among the templates, but its upload consumed most of that saving on this run. [Template measurements](results/resonance-templates.csv) · [Raw trials](results/m1/resonance-position.csv) · [Spectral peaks](results/resonance-peaks.csv)

## Decision

We required exact reconstruction first. An oscillator also had to save at least 1% over the best ordinary alternative on every Thales seed after overhead, with a larger benefit in true order than in shuffled order. Neither angle set qualified. The slow bank was a follow-up after the initial peak, tested on new windows. These are engineering thresholds for this study.

Plain packing cleared our 5% threshold for a circuit experiment. The lag bank saved the most traffic, but a direct streaming implementation retaining 32 positions needs 107,520 bytes per endpoint even at 30 bits per value, or 114,688 bytes at 32 bits. The extra 51.09 bytes saved per position on the replication would account for about 0.51 ms at 1 Mbaud. The [fourth image](PACKED.md) uses the current matrix alone. A faster interface, another model or a different context length could change this choice.
