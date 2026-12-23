# Claim archive

[Current findings](README.md) · [Evidence review](EVIDENCE.md) · [Experiment catalog](CATALOG.md) · [Illustrated guide](GUIDE.md) · [4B review](https://github.com/ubiubi18/thales-atlas-compiler/issues/7)

The original measurements stay in the repository. This page separates what a result shows from the explanation we initially considered.

## The Qwen3 headline

**Retired as a general claim.** The [historical opening animation](archive/01-thales-circle.gif) combined a smaller Qwen3-0.6B-Base file, higher throughput on one CPU workload and more correct English next tokens. Each number belongs to a particular test. The [benchmark record](reproduce/qwen3-thales/BENCHMARK.md) gives the controls.

| Measurement | Scope and countercheck |
|---|---|
| 12.37% smaller weight file | 335,450,600 → 293,966,496 bytes against our plain Q4 conversion. The lossy conversion combines rotations, joint rounding and a shared basis for 102,784 vocabulary rows. Runtime memory and setup are separate. |
| Higher CPU throughput | Four short conversations on one M1 Max, using **direct arithmetic**. The first six pairs gave +8.2%, the 12-pair repeat +5.7% and a 12-pair download check +4.8%. The separate GPU comparison gave −3.3%. |
| 521 more correct predictions | 12,305 → 12,826 of 32,768 English targets against plain Q4. Better rounding alone narrowed the gap to 118. Evenly spaced rotations tied the total and the original BF16 model got 422 more right. New positions in the English corpus gave +256/16,384 against plain Q4. The German check gave −56/8,192. |

The custom weights are outside this repository. Reproducing those results requires a copy of that checkpoint. [Public MLX checkpoints](reproduce/qwen3-thales/DIRECTIONS.md) use a different format. In a separate comparison on the custom weights, explicit direction lookup fell from 16.31 to 2.32 tokens/s. The [Runner review](https://github.com/ubiubi18/thales-runner/issues/1) examines execution on ordinary Base Q4.

## Other interpretations we retired

| Claim or hypothesis | Evidence and current limit |
|---|---|
| A right angle is what saves the calculation. | The [poem scorer](reproduce/poem/) uses deliberately proportional weights and identical inputs. Linearity allows the shared sum. An integer length is unnecessary. |
| A better fit to individual weights means better text. | In the [1.7B rounding study](reproduce/bd-be/bd/), lower local projection error accompanied worse perplexity, 24.20 to 24.36, before the vocabulary correction. We evaluated the [initial table errors](EVIDENCE.md#how-the-four-tables-fit-4b-weights) and [full model predictions](EVIDENCE.md#what-the-full-model-changed) separately. |
| The 76.5% saving applies to any pretrained model. | The [six-sphere archive](reproduce/thales-spheres/) restored one integer model trained for that alphabet. It also used shared projections and lossless packing. A grid ran just as fast and predicted better. The [memory study](reproduce/thales-spheres/ram/) measures different costs. |
| Two radii explain the 4B advantage. | Each design won [two of four original fits](reproduce/weight-transfer/#when-the-fitting-method-changed-the-winner). Directions and radii changed together. [Adding the missing gain fit](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7965229146) improved the grid to 25.47 perplexity. Two shells achieved 23.29 and free odd triples reached 21.04 at identical weight-file size. |
| Two spheres are the best way to spend one byte on a triple. | In the [character model](reproduce/thales-spheres/grids/), two shared spheres beat the earlier grid in six of eight runs but won only two against the tuned grid. |
| Two radii generally improve prediction. | The [0.6B Chat test](https://github.com/ubiubi18/thales-runner/issues/1#issuecomment-7950360703) favored free lengths on fixed directions. Our [4B Base comparison](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7992565053) also favored independent lengths on the same 30 rays in all six paired fits. That decoder used 6.129 GB of model tensors. |
| A layer that wins on local error should replace the original. | In a [32-article check](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7992565053), switching just the final feed-forward block to two shells gained one first-position hit and lost 66 later hits. Both directions of the swap hurt without refitting. |
| A shorter sign index compresses existing FP4 weights. | On [62,914,560 DeepSeek codes](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7984428701), 10.138% of sign bytes qualified for the 26-word table, close to chance. The simple flag scheme needed over 33⅓%. Even the entropy-coded variant grew by 489 bytes. A prime/composite selector also increased size. |
| Reading compact weights directly reduces total RAM and speeds up the GPU. | In the [4B Metal comparison](reproduce/weight-transfer/#storage-and-execution) MLX peak allocation fell but process RSS rose. Generation slowed at both 12 and 128 input tokens. The counters overlap. |
| A 102× faster adapter switch makes the reply arrive much sooner. | The [sum of three switches](reproduce/pte-switch/live/results/summary.csv) fell from 99.428 to 0.979 ms. The full cycles took 116.820 and 117.282 seconds. The original switches accounted for roughly 0.085% of the wait, comparing separate medians. |
| The faster TAB1 loader beats the ordinary format. | The [6.59× Mac and 3.13× Pi gains](reproduce/av-az/az/) compare with the original wrapper. Ordinary PTWM loaded faster on both hosts. Indexed TAB1 saved 5.15% on disk. |
| An 8 KiB index is the entire cost of speculative decoding. | The [0.6B CPU study](reproduce/ba-bc/bc/) needed 947,220 bytes for the compact predictor and index before the policy. Full requests finished sooner on this panel, while the first token arrived later. |
| Following a stronger model more closely guarantees better answers. | A [596M student](reproduce/weight-transfer/transfer.csv) improved agreement with the teacher, yet the selected export got 746 science questions right against 757 originally. The [reading experiments](reproduce/weight-transfer/#reading-in-two-languages) also separate agreement and correctness. |
| A repeating pattern guarantees useful prediction. | The [oscillator](reproduce/arm-atlas/RESONANCE.md) tracked a matching synthetic tone. A simpler delay saved more space on actual model outputs. The time-order effect in [channel selection](reproduce/weight-transfer/#when-the-fitting-method-changed-the-winner) did not repeat at 4B. |

## Which comparison could change the conclusion?

We have run the [matched table, scalar and fixed-direction comparisons](reproduce/weight-transfer/#what-the-new-controls-show). For these weights the flexible tables are worth testing when disk space is scarce. The scalar reader used less physical memory. The two-shell restriction has no demonstrated advantage over the flexible tables.

Two questions remain. Would directions learned specifically for two lengths reverse the result when both length rules are tested on both direction sets? Can a flexible reader avoid expansion and beat a tuned scalar allocation on memory or elapsed time while preserving predictions? Use new documents, count all tables and metadata, and time complete requests. At a fixed group scale only three directions of the original odd-grid table permit a second legal length, so the first test requires a decoder that can actually vary the lengths.

[Earlier overview and full historical rankings](https://github.com/ubiubi18/thales-atlas-compiler/blob/b870eae7af9341c1417b17dc25c4915149de013e/README.md)
