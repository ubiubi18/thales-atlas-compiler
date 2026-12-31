# Thales Atlas Compiler

We test ways to fit language models on small computers. **Reusing prompt prefixes saved time. Smaller caches saved memory. Joint rounding and flexible groups of three weights improved predictions in separate tests.** We found no consistent advantage specific to Thales circles or spheres.

[Run the experiments](reproduce/) · [Check the evidence](EVIDENCE.md) · [Study catalog](CATALOG.md) · [Claim archive](CLAIMS.md) · [Thales Runner](https://github.com/ubiubi18/thales-runner)

<a name="what-helped-on-small-computers"></a>

## Results timeline

Each row describes a separate test. The first row links to a research report with aggregate results. The older rows link to measurements in this repository.

| December 2026 | What helped | What it cost |
|---|---|---|
| **23 · Predictions at a fixed size** | At about **1.759 GB** on Qwen3-4B-Base, a [table of 30 weight triples](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7984425309) got **225 of 256** science questions right vs **201** for our stronger mixed-bit scalar control. Text perplexity improved from **24.33 to 22.17**. | The table expanded to 2.263 GB of model tensors vs 1.759 GB for the control. Each won four of eight timing rounds at each stream count. Larger Q4 predicted text better at 18.30 perplexity. |
| **22 · Disk space** | A [Qwen3-4B archive](reproduce/weight-transfer/#storage-and-execution) shrank the folder from **2.270 to 1.947 GB**. It restored every byte of the four-bit model. | Setup took 5.55 seconds instead of 0.52, excluding compilation. The earlier conversion to four bits stays lossy. |
| **21 · Rounding** | On [Qwen3-4B-Base](reproduce/bd-be/bd/), correcting the body and shared vocabulary gave **261 more correct predictions out of 32,768** on WikiText-2 against our initial conversion at the same file size. [1.7B](reproduce/bd-be/bd/results/a/quality.csv) gained 215. | The difference between Thales and evenly spaced angles was just three predictions at 4B. |
| **20 · Repeated prompts** | On a Pi 4, three questions sharing a passage took **7.55 → 5.08 seconds** with [prefix reuse](reproduce/arm-atlas/AU2.md#consecutive-prompts) in the same Qwen3 worker. On the M1 Max they took **559 → 399 ms**. | We skipped 40 of 70 input positions. Unrelated requests skipped none. |
| **19 · Memory** | Starting the Qwen3 cache at 256 positions instead of 4,096 cut [peak process memory](reproduce/arm-atlas/AU.md#short-requests-and-memory) from **848 to 427 MiB** on the Pi and **957 to 536 MiB** on the Mac. | All eight short answers matched. Longer prompts can still need the larger cache. |

<a name="did-the-geometry-help"></a>
<a name="two-ideas-in-plain-words"></a>
<a name="geometry-and-resonance-in-plain-words"></a>

## What did the geometry contribute?

**With the same 30 directions, flexible lengths predicted better.** In a [controlled Qwen3-4B-Base comparison](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7992565053), letting each arrow have its own length reduced perplexity from 25.00 to 22.45 with stabilized updates. Independent lengths gave lower loss on 47 of 48 articles after we averaged three fits per article. The experimental decoder used 6.129 GB of model tensors. These tests give us no reason to favor the two-length constraint.

[Which claims changed and why](CLAIMS.md) · [Measured tradeoffs](reproduce/weight-transfer/#what-the-new-controls-show) · [Open research questions](CLAIMS.md#which-comparison-could-change-the-conclusion)

A short code can save storage even when looking up that code costs more time than multiplying directly.

### The Thales circle

Join the ends of a diameter to any other point on the circle. You get a right angle. In the [poem example](reproduce/poem/), three arrows point the same way. If the short one scores 10, arrows twice and three times as long score 20 and 30 for the same clues. **Linearity** lets us reuse the sum. The circle illustrates it.

That shortcut helped the deliberately constructed scorer. On [ordinary Qwen3 Base Q4](reproduce/qwen3-thales/DIRECTIONS.md) with four CPU streams, direct arithmetic delivered **14.85 tokens/s** and direction lookup **2.16**.

### The Thales globe

Spin the circle around its diameter to make a sphere. Our tiny character model uses corners of boxes on spheres to represent groups of three weights. We [recovered all 110,203 integer bytes](reproduce/thales-spheres/#exact-recovery-speed-and-memory) from one 25,885-byte archive. The model learned this format during training. A simple grid ran just as fast and predicted better in all eight paired runs.

### Resonance

If a song repeats, you can tell a friend which part to replay and what changed. We tested this idea on model outputs. [Copying an earlier value and saving the difference](reproduce/arm-atlas/RESONANCE.md) used fewer bytes than predicting the rhythm with the Thales angles.

<details>
<summary>Watch one shared sum and one six-sphere example</summary>

<img src="assets/guide/08-three-scores.gif" width="360" alt="The same clues give sight, night and light 10, 20 and 30 points before the phrase bonus.">
<img src="assets/findings/six-spheres.gif" width="360" alt="In the rebalanced six-sphere table, 01001011 selects the three weights 24, −48 and −48.">

[Illustrated guide](GUIDE.md) · [Train the poem model](reproduce/poem/) · [Build the six-sphere model](reproduce/thales-spheres/REPRODUCE.md)

</details>

### Weight transfer and local inference

In the [four-table test](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7965229146), a short code selects three values together. The same 30 free triples chosen on Qwen3-0.6B Chat transferred to 4B Base. We still had to fit the order of the weights, the code for each group, scales and gains on 4B. The two-shell version beat the rectangular grid on text after gain fitting, yet both trailed the flexible tables.

**What to try next.** Test whether the flexible table can stay compact in memory. Compare complete replies against the strongest scalar reader at the same file size, and measure peak physical memory on the same machine. Check each decoder against its own reference and score both on fresh questions.

<details>
<summary>Which other shortcuts fell short?</summary>

* [Direction lookup](reproduce/qwen3-thales/DIRECTIONS.md) cost more than direct multiplication in the Qwen3 CPU tests. The [Runner GPU benchmark](https://github.com/ubiubi18/thales-runner/blob/main/BENCHMARKS.md#direction-lookup) also favored direct arithmetic.
* [Hadamard sign patterns](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7984428701) occurred about as often as random signs in the sampled DeepSeek FP4 weights. Adding the sign model or selecting tables by prime class increased the encoded size.
* The two-shell model beat free triples on local error in just one feed-forward block. Inserting that block into the free model gained one correct initial prediction and lost 66 later ones on [32 more articles](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7992565053).

</details>

## More findings

[DeepSeek prefix retention](reproduce/deepseek-prefix/) compares a cache eviction policy with native vLLM prefix caching. The dual RTX 5090 benchmark is ready for hardware testing.

[Integer KV sharing on CUDA](reproduce/cuda-kv/) includes a one- and two-GPU verification harness for the RTX 5090. NVIDIA hardware results are pending.

[Bit-exact KV prefix sharing](reproduce/shared-kv/) saved **2,160 MiB** on 16 identical 512-token prompts. With four output tokens per stream, the M1 Max finished **14.04×** as fast for identical prompts, **1.78×** for half-shared prompts and **1.00×** for unrelated prompts. The code includes a standalone Metal benchmark.

[Browse all studies](CATALOG.md) or [see which conclusions changed](CLAIMS.md). The custom Qwen3-0.6B runs require separate access to the checkpoint. The 4B study publishes measurements and methods. Its full fitter is outside this release.

<details>
<summary>Studies by model and device</summary>

<a name="qwen3-06b-on-a-small-computer"></a>
<a name="qwen3-8b-page-adapters"></a>
<a name="arm-inference-and-projection-reuse"></a>
<a name="qwen3-on-raspberry-pi-4"></a>
<a name="deepseek-v41-flash-1214"></a>
<a name="tinystories-on-apple-m1-max"></a>

* [Qwen3-0.6B](CATALOG.md#qwen3-06b-on-a-small-computer) · [Qwen3-8B adapters](CATALOG.md#qwen3-8b-page-adapters)
* [ARM kernels](CATALOG.md#arm-inference-and-projection-reuse) · [Raspberry Pi 4](CATALOG.md#qwen3-on-raspberry-pi-4)
* [DeepSeek expert samples](CATALOG.md#deepseek-v41-flash-1214) · [TinyStories](CATALOG.md#tinystories-on-apple-m1-max)

</details>

<details>
<summary>Earlier reading lists with the strongest controls</summary>

## Five most spectacular findings

1. [The six-sphere archive](GUIDE.md#13-six-spheres) restored a trained integer model exactly. The grid predicted better.
2. [Faster adapter switches](GUIDE.md#14-faster-switches) left a full cycle near 117 seconds.
3. [3.723 bits per weight](GUIDE.md#15-four-bits) included scales on 18 DeepSeek expert matrices.
4. [Larger local rounding errors](GUIDE.md#16-when-errors-cancel) improved a vocabulary table’s total score.
5. [An 8 KiB index](GUIDE.md#17-two-storytellers) replaced a 1.20 MB draft table. The draft still cost extra memory.

## Five most useful findings

1. [Correct rounding errors across weights](GUIDE.md#18-foot-or-tail) at a fixed size.
2. [Start a short request with a smaller cache](GUIDE.md#19-short-chats).
3. [Unpack weights once for multiple ready requests](GUIDE.md#20-four-requests).
4. [Pack an existing table](GUIDE.md#21-shared-weights) to preserve choices. Retraining changed 21.7% of first choices.
5. [Reuse an identical prompt prefix](GUIDE.md#22-one-library).

</details>

> We used AI tools to develop and review these studies. Check the linked measurements and limits before relying on a result.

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
