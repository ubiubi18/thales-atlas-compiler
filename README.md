# Thales Atlas Compiler

We want small computers to run useful language models. **The clearest gains came from reusing identical inputs, allocating less memory for short requests and rounding related weights together.** So far, none of our controlled tests establishes that Thales’ theorem itself makes an ordinary language model smaller, faster and more accurate.

[Evidence review](EVIDENCE.md) · [Run experiments](reproduce/) · [Illustrated guide](GUIDE.md) · [All studies](CATALOG.md) · [Claim archive](CLAIMS.md) · [Thales Runner](https://github.com/ubiubi18/thales-runner)

## What helped on small computers

| Goal | Measured result | Limit |
|---|---|---|
| **Finish related requests sooner** | On a Pi 4, reusing 40 of 70 prompt positions cut a three-request Qwen3 session from **7.55 to 5.08 seconds**. On the M1 Max it went from **559 to 399 ms**. [Same worker, reuse off and on](reproduce/arm-atlas/results/au2-session.csv) | The opening must match exactly. Unrelated requests skipped no work. |
| **Use less RAM for short prompts** | Starting the Qwen3 cache at 256 positions instead of 4,096 cut [peak worker memory](reproduce/arm-atlas/AU.md#short-requests-and-memory) from **848 to 427 MiB** on the Pi 4 and **957 to 536 MiB** on the Mac. All eight answers matched. | The cache grows for longer requests. The model file stays the same size. |
| **Improve prediction at a fixed size** | Correcting rounding errors in the body and then in the shared vocabulary improved WikiText-2 perplexity on Qwen3 Base at [0.6B](reproduce/ba-bc/bb/results/confirm-quality.csv), [1.7B](reproduce/bd-be/bd/results/a/quality.csv) and [4B](reproduce/bd-be/bd/results/b/quality.csv). At 4B it fell from **18.11 to 17.21**. Lower is better. | Evenly spaced angles scored **17.22**. These tests support correcting rounding errors across weights. They leave the choice of angles open. |
| **Save disk space and recover every byte** | A [trained integer model](reproduce/thales-spheres/#exact-recovery-speed-and-memory) fit into **25,885 bytes** and expanded back to **110,203**. A separate [4B archive](reproduce/weight-transfer/#storage-and-execution) saved **14.24%** of an existing Q4 folder. | The tiny model saved 76.5% on disk but only 6.5% in fast model memory against the uncached expanded version. The 4B archive increased setup from 0.52 to 5.55 s. Neither recovers weights discarded during quantization. |

## Did the geometry help?

**Reusing a score works when the weights line up and the input is the same.** The reason is linearity. In our [six-word poem model](reproduce/poem/) we deliberately created this pattern. The scorer processed 5.9% more choices per second. On [public Qwen3 weights](reproduce/qwen3-thales/DIRECTIONS.md), looking up directions reduced four-stream CPU throughput from 14.85 to 2.16 tokens/s.

**The best comparison depends on what else we allow the model to learn.** In a [tiny character model](reproduce/thales-spheres/grids/), two spheres beat the original grid in six of eight training runs. They beat a tuned grid in only two. A different [six-sphere layout](reproduce/thales-spheres/) ran as fast as a grid that predicted better in every pair.

### Weight transfer and local inference

On Qwen3-4B-Base, two equally sized weight tables changed places when we refitted the model’s normalization gains. Both model folders used **1,765,753,718 bytes**. Each row scores the same 32,768 next tokens.

| Fit | Grid perplexity ↓ | Two spheres ↓ |
|---|---:|---:|
| Initial assignment | 187.23 | **129.22** |
| Five ordinary updates | **40.66** | 164.60 |
| Five updates with late stabilization | **50.91** | 73.06 |
| Same stabilized codes, normalization gains refitted | 25.74 | **23.29** |

The larger calibrated Q4 model scored 17.38. The last row gave the spheres 332 more correct next tokens than the grid, with inconclusive differences on science and reading questions. **Both tables have 30 distinct directions.** This test changed the available directions and lengths together. It never tested doing one sum for several lengths of the same arrow.

In a [separate 0.6B Chat test](EVIDENCE.md#what-the-reviewer-found-on-qwen3-06b-chat), an independent reviewer reported perplexity of **23.4** for a freely selected table, **24.9** for a symmetric alternative and **36.0** for our two shells. Both alternatives use 25 directions for 30 entries. We have not reproduced those language scores.

Our [4B check on 98,304 weights](EVIDENCE.md#how-the-four-tables-fit-4b-weights) found **29.3% and 28.0% lower initial squared weight error** for those two alternatives compared with the shells. Both improved on all eight sampled layers. Whether either helps the model finish a sentence after training remains open.

[All four fits](reproduce/weight-transfer/#when-the-fitting-method-changed-the-winner) · [Scores by task](EVIDENCE.md#weight-transfer-and-answer-quality) · [Remaining controls in Atlas #7](https://github.com/ubiubi18/thales-atlas-compiler/issues/7)

**What would change our view?** Fit gains after both ordinary and stabilized updates for each table. Include both alternative tables at the same byte and tuning budgets. To isolate radius sharing, keep directions fixed and allow each direction its own length in the control. Look for an advantage that repeats across training seeds and unseen documents. Time complete requests separately.

> **AI-assisted research.** We reviewed recorded trials and controls. Some studies include runnable code. Others publish only measurements. The custom Qwen3-0.6B checkpoint is private during research. [What can be reproduced](reproduce/)

<a name="two-ideas-in-plain-words"></a>

## Geometry and resonance in plain words

### The Thales circle

Draw a line across a circle through its middle. Pick a third spot on the rim and join it to both ends. You always get a square corner there. That’s Thales’ theorem.

Now draw arrows for three words. The first arrow goes three steps right and four up. The next two are twice and three times as long. With the same two clues, 2 and 1, the first word scores `3 × 2 + 4 × 1 = 10`. The others score 20 and 30. The trick works because **doubling every weight doubles the sum**. The circle helps draw the example. The computer only needs the shared sum.

<img src="assets/guide/08-three-scores.gif" width="460" alt="The same two clues give sight 10 points, night 20 and light 30 before the phrase bonus.">

The [six-word poem model](reproduce/poem/) was designed to have these arrows. On ordinary Qwen3, [looking up directions took longer](reproduce/qwen3-thales/DIRECTIONS.md) than doing the arithmetic directly. [See the circle in motion](GUIDE.md#05-the-right-angle) · [One projection, three lengths](thales.svg)

### The Thales globe

Spin the circle around that line. Its rim traces a sphere. Put a box in the middle with all eight corners on the surface. Each corner has three numbers. Our [tiny character model](GUIDE.md#13-six-spheres) can use a byte to choose a box and corner for three weights. A straightforward grid ran just as fast and predicted better in all eight paired runs. The 4B study above uses a different table.

<details>
<summary>Watch one byte select three weights in the six-sphere model</summary>

<img src="assets/findings/six-spheres.gif" width="480" alt="Six spheres with 32 boxes. The rebalanced table maps 01001011 to the weights 24, −48 and −48.">

</details>

### Resonance

Imagine clapping twice, then four times, then twice. If you expect four claps next and hear five, you only need to tell a friend who knows the pattern “one more.” We tried predicting a model’s numbers this way and saving the correction. A repeating artificial tone worked well. On actual model outputs, [copying an earlier number and sending the difference](reproduce/arm-atlas/RESONANCE.md) saved more space.

## More findings

[Browse the complete experiment catalog](CATALOG.md) for studies, negative results, comparisons and hardware details. Each entry in the [five surprises](#five-most-spectacular-findings) and [five practical results](#five-most-useful-findings) links to an animation, an example and the evidence. New results start in the catalog.

### Qwen3-0.6B on a small computer

The [custom Q4 checkpoint](reproduce/qwen3-thales/) is private during research. Its conversion combined rotations, joint rounding and vocabulary sharing. The [comparison](CATALOG.md#qwen3-06b-on-a-small-computer) found a smaller file, mixed language results and different CPU and GPU outcomes. For an accessible starting point, [try ordinary MLX checkpoints](reproduce/qwen3-thales/DIRECTIONS.md).

### Qwen3-8B page adapters

[Prepared adapter views](CATALOG.md#qwen3-8b-page-adapters) reduced switching time. Generating the answers still dominated the session.

### ARM inference and projection reuse

[CPU, GPU and simulation studies](CATALOG.md#arm-inference-and-projection-reuse) separate shared projections, cache layout, lookup overhead and exact recovery.

### Qwen3 on Raspberry Pi 4

[GGUF comparisons](CATALOG.md#qwen3-on-raspberry-pi-4) report first-token time, decoding rate and perplexity separately.

### DeepSeek V4.1 Flash 1214

[Selected experts and Engram rows](CATALOG.md#deepseek-v41-flash-1214) test storage and arithmetic. The full model’s throughput and answer quality remain open.

### TinyStories on Apple M1 Max

[Shared vocabulary and hybrid models](CATALOG.md#tinystories-on-apple-m1-max) compare ordinary grids, circle directions and dense controls. [Hybrid Q8 and Q4 results](CATALOG.md#hybrid-q8-and-q4-with-a-shared-vocabulary)

## Five most spectacular findings

These surprises include cases where a large improvement in one operation barely affected the user’s wait.

1. [Exact recovery of a trained integer model](GUIDE.md#13-six-spheres) from a 25,885-byte archive.
2. [Why faster adapter switching left the wait at 117 seconds](GUIDE.md#14-faster-switches).
3. [3.723 bits per weight](GUIDE.md#15-four-bits) on 18 DeepSeek expert matrices, including scales.
4. [Bigger rounding errors, better totals](GUIDE.md#16-when-errors-cancel) in one vocabulary table.
5. [An 8 KiB index replaced a 1.20 MB draft table](GUIDE.md#17-two-storytellers) while keeping the tested tokens identical. The full draft model still took extra space.

## Five most useful findings

1. [Correct rounding across weights](GUIDE.md#18-foot-or-tail) at a fixed four-bit file size.
2. [Allocate a smaller initial cache](GUIDE.md#19-short-chats) for short prompts.
3. [Unpack weights once for multiple requests](GUIDE.md#20-four-requests) when several are ready together.
4. [Train with shared weights or pack existing tables](GUIDE.md#21-shared-weights). Retraining saved 37% of cached model memory and changed 21.7% of first choices. Packing the original preserved all choices and saved 22.9%.
5. [Reuse a common prompt prefix](GUIDE.md#22-one-library) in related requests.

## License

The [MIT License](LICENSE) covers original contributions by `ubiubi18`,
including any rights held in `weights.npz`. Third-party code, models and
datasets retain their own terms. See the notices in each experiment directory.

The [weight-transfer study](reproduce/weight-transfer/#sources-and-licenses)
provides measurements and attribution. Model weights and evaluation text are excluded.

The modified [Qwen3 checkpoint](reproduce/qwen3-thales/)
and original tokenizer retain the
[Apache License 2.0](reproduce/qwen3-thales/LICENSE-QWEN). See the
[conversion notice and attribution](reproduce/qwen3-thales/NOTICE).

The classifiers use scikit-learn’s `load_digits` subset of
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49),
by E. Alpaydin and C. Kaynak, UCI (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
