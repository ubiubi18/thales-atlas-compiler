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

The custom checkpoint is private during research. [Public MLX checkpoints](reproduce/qwen3-thales/DIRECTIONS.md) use a different format. In a separate comparison on the custom weights, explicit direction lookup fell from 16.31 to 2.32 tokens/s. The [Runner review](https://github.com/ubiubi18/thales-runner/issues/1) examines execution on ordinary Base Q4.

## Other interpretations we retired

| Claim or hypothesis | Evidence and current limit |
|---|---|
| A right angle is what saves the calculation. | The [poem scorer](reproduce/poem/) uses deliberately proportional weights and identical inputs. Linearity allows the shared sum. An integer length is unnecessary. |
| The 76.5% saving applies to any pretrained model. | The [six-sphere archive](reproduce/thales-spheres/) restored one integer model trained for that alphabet. It also used shared projections and lossless packing. A grid ran just as fast and predicted better. The [memory study](reproduce/thales-spheres/ram/) measures different costs. |
| Two radii explain the 4B advantage. | Each design won [two of four fits](reproduce/weight-transfer/#when-the-fitting-method-changed-the-winner). Directions and radii changed together. Neither ordinary fit received the normalization step. The result is specific to the fitted models. |
| Two radii generally improve prediction. | The [0.6B Chat test](https://github.com/ubiubi18/thales-runner/issues/1#issuecomment-7950360703) favored free lengths with directions held fixed. In a [separate comparison using legal odd triples](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7953441893), the reviewer reports that both alternatives beat our two shells on all 24 passages. The [4B Base comparison](EVIDENCE.md#the-two-sphere-claim) used a different checkpoint and fitting procedure. |
| Reading compact weights directly reduces total RAM and speeds up the GPU. | In the [4B Metal comparison](reproduce/weight-transfer/#storage-and-execution) MLX peak allocation fell but process RSS rose. Generation slowed at both 12 and 128 input tokens. The counters overlap. |
| A 102× faster adapter switch makes the reply arrive much sooner. | The [sum of three switches](reproduce/pte-switch/live/results/summary.csv) fell from 99.428 to 0.979 ms. The full cycles took 116.820 and 117.282 seconds. The original switches accounted for roughly 0.085% of the wait, comparing separate medians. |
| Following a stronger model more closely guarantees better answers. | A [596M student](reproduce/weight-transfer/transfer.csv) improved agreement with the teacher, yet the selected export got 746 science questions right against 757 originally. The [reading experiments](reproduce/weight-transfer/#reading-in-two-languages) also separate agreement and correctness. |
| A repeating pattern guarantees useful prediction. | The [oscillator](reproduce/arm-atlas/RESONANCE.md) tracked a matching synthetic tone. A simpler delay saved more space on actual model outputs. The time-order effect in [channel selection](reproduce/weight-transfer/#when-the-fitting-method-changed-the-winner) did not repeat at 4B. |

## Which comparison could change the conclusion?

For Qwen3-4B-Base, give all four [candidate tables](EVIDENCE.md#what-the-reviewer-found-on-qwen3-06b-chat) equal budgets. For each, fit normalization gains after ordinary updates and after stabilized updates. Select the schedule using validation data only. Test several fitting seeds on documents held out before tuning. Report paired text loss, task answers, total bytes and execution costs separately.

To isolate radius sharing, freeze the same directions in both alternatives and use a format that supports variable lengths. At a fixed group scale, only three directions in the actual 30-entry shell table can change length while retaining legal Q4 coordinates. [Table definitions and proposed controls](https://github.com/ubiubi18/thales-atlas-compiler/issues/7) · [Discussion of the missing control](https://github.com/ubiubi18/thales-runner/issues/1#issuecomment-7952460122)

[Earlier overview and full historical rankings](https://github.com/ubiubi18/thales-atlas-compiler/blob/b870eae7af9341c1417b17dc25c4915149de013e/README.md)
