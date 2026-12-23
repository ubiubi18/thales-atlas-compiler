# BC · Verifying a draft on Qwen3-0.6B-Base

**On 20 additional prompts, the compact draft shortened complete CPU requests and delayed the first token.** The Pi 4 median fell from 21.10 to 18.57 seconds, while the first token took 3.456 instead of 3.430 seconds. The M1 Max CPU went from 2.164 to 1.966 seconds, with a first token at 350 instead of 330 ms. All 640 generated tokens matched the greedy target on each CPU.

The 8 KiB index and predictor together took 947,220 bytes before the policy. The first panel used a larger predictor and different prompts. In a separate Metal comparison, asynchronous greedy generation beat the fastest draft, 218.74 vs 192.11 tokens/s.

[Reproduction commands](REPRODUCE.md) · [Rights and credit](NOTICE.md) · [Primary CPU trials](results/summary.csv) · [Compact CPU trials](results/follow-summary.csv) · [Metal controls](results/stream-summary.csv)

## How a token gets verified

The target is the complete [BB Qwen3-0.6B-Base conversion](../bb/README.md#follow-up--the-shared-vocabulary) with corrected internal weights and tied input/output vocabulary. It keeps all 28 blocks, all 151,936 output rows and the same Q4 weights in every CPU run. The [earlier TinyStories draft](../../av-az/ay/) has a different tokenizer. We trained a new predictor for this target.

Suppose the last verified token is A. We have already computed features for the token immediately before A. The predictor uses those features and the embedding of A to guess B. The complete model evaluates the two inputs [A, B] in one pass. Each matrix is read and unpacked once for two positions. Attention remains causal, so the first decision is independent of the guess.

* If the full model also chooses B after A, emit B and the second verified output. Both cache entries and the second position’s features are valid.
* Otherwise, emit the full model’s correction. Discard the second output. The next call overwrites the speculative cache slot before it can affect attention. Continue from the first position’s features.
* With only one output left, or when the policy declines a guess, do one ordinary target step. Honor the smaller token ID on tied logits.

All target decisions still use the full vocabulary. The **draft** alone can consult a subset. That is why a draft that gets roughly half the guesses right can preserve every final greedy token. The result is specific to greedy decoding. We did not test sampling.

[Target and batched projections](target.hpp) · [Draft readers](draft.hpp) · [Verification loop](decode.hpp) · [Paired workload](bench.cpp)

## Learning the draft and the index

On the Mac, the Q4 target generated 32 tokens for each of 4,096 distinct 12-token WikiText-2 training prefixes. At each step we recorded features after layers 4, 16, 26 and final normalization. We paired the **previous** position’s four vectors with the current token embedding. The predictor has 5,120 inputs, one 640-unit hidden layer with RMS normalization and SiLU, and 1,024 outputs. It learns to approximate the next hidden vector and the teacher’s distribution over the shortlisted rows. The [training code](train.py) uses 122,880 transitions to fit the model and 8,192 to choose the epoch. Epoch 18 matched 4,217 held-out choices in the mixed-precision training evaluation.

The first [candidate list](shortlist.py) used 10,240 real input positions. The [final list](results/learned.csv) ranks IDs by how often they win during the predictor’s training trajectories. The first list breaks frequency ties, then smaller IDs win. The final list covers 117,987 of the 122,880 training choices. The predictor still has to choose the right row from that list.

A direct unsigned 16-bit list would lose **148** selected IDs above 65,535. Sorting the IDs leaves a maximum gap of 25,419. We store the first ID and 4,095 positive differences in little-endian 16-bit words. The reader validates the order and bounds. An incompatible list with a gap above 65,535 is rejected. This encoding is lossless for the selected list.

On 24 separate development prompts, the full and learned-index versions of the predictor each got 414 of 768 individual next-token choices right. The original index got 408. The [early-exit diagnostic](results/exits.csv) also checks a direct readout from intermediate target layers. At layer 16 it matched 88 choices. Even the final-layer replay differs in four positions from cached MLX generation, which uses another floating-point execution path. These development counts do not measure verified output speed.

The [policy search](tune.py) uses these development prompts only. It simulates the actual advance after acceptance, including the bonus token, and prices the extra forward position at 35% of a single call. The [paired kernel test](results/check.csv) measured a second position at about 33% extra on both CPUs. A top-two score margin of 1.0 was selected for neural proposals. The copy-only policy uses the most recent occurrence of the longest matching context suffix, with at least two tokens required. The mixed policy copies for suffixes of length at least four and otherwise asks the predictor. Both full and restricted views use the same cutoffs.

[Training sources and checksums](results/teacher.csv) · [Learning curve](results/fit.csv) · [Per-position costs and hit indicators](results/development.csv) · [All policies](results/selection.csv) · [Frozen choices](results/frozen.csv)

## Primary CPU comparison

Each run uses one ARM CPU thread. There is one warm-up and 16 distinct timed prompts. Each prompt has 12 input tokens and 32 verified output tokens. Timings include prompt work, all scoring, checks, failed guesses, unused work and any fallback. Aggregate throughput divides **512 emitted tokens** by total elapsed time. The paired ratios below use the geometric mean of per-prompt time ratios. They can differ from ratios of aggregate rates.

| Method | Accepted / offered | Pi 4 tokens/s | M1 Max CPU tokens/s |
|---|---:|---:|---:|
| Ordinary greedy | – | 1.543 | 14.74 |
| Full draft head | 179 / 326 | 1.537 | 14.36 |
| Indexed draft head | 178 / 327 | 1.777 | 16.54 |
| Full draft with margin check | 145 / 199 | 1.521 | 14.37 |
| Indexed draft with margin check | 146 / 204 | 1.784 | 16.76 |
| Copy only | 88 / 118 | 1.694 | 16.09 |
| Copy and full draft with margin check | 158 / 213 | 1.601 | 15.14 |
| **Copy and indexed draft with margin check** | **158 / 217** | **1.819** | **16.99** |

The indexed mixed policy made **354 target calls** to emit 512 tokens. It copied 65 proposals and ran the predictor 279 times. Of those neural guesses, 127 failed the margin check. The target evaluated 571 positions in total, including 59 discarded positions. Every timed method reproduced the greedy answers, and the two CPUs [agreed across all 512 output positions](results/primary-agreement.csv).

| Indexed mixed policy vs | Pi 4 paired speed ratio (95% interval) | Mac CPU paired speed ratio (95% interval) |
|---|---:|---:|
| Ordinary greedy | 1.185× (1.127–1.247) | 1.159× (1.104–1.220) |
| Full vocabulary, same mixed policy | 1.131× (1.105–1.155) | 1.118× (1.093–1.141) |
| Copy only | 1.072× (1.027–1.119) | 1.055× (1.013–1.097) |
| Indexed draft with margin check alone | 1.020× (0.995–1.053) | 1.014× (0.987–1.048) |

The indexed mixed policy beat ordinary greedy on 15 of 16 prompts on each device. It beat the same policy with the full draft vocabulary on all 16. The gain from adding phrase copying to the indexed margin policy was less certain. Aggregate throughput rose by **17.9% on the Pi** and **15.3% on the Mac CPU** relative to greedy. There is a first-token cost. Median time to the first token rose from 3.393 s to 3.542 s on the Pi and from 330 to 350 ms on the Mac CPU.

[Per-prompt Pi trials](results/pi4-trials.csv) · [Per-prompt Mac trials](results/m1-trials.csv) · [All paired intervals](results/paired.csv) · [CPU totals](results/summary.csv)

## Compact predictor and direct gap scan

The original predictor adds 7,920,148 bytes including parameters, normalization data and its header. Its 8,192-byte index expands to 16,384 bytes of IDs on the first CPU path. The smaller [reader](compact.hpp) accumulates each gap as it scans, so the deployed list occupies 8,192 bytes in memory as well as on disk. A compile-time size check enforces this.

We retrained at width 256 using the same teacher data and index. We then applied the BB three-pass correction to its two matrices, using every twelfth training position for calibration and the same affine weight grids for the two Q4 controls. The following diagnostic evaluates all four variants with the same NumPy FP32 arithmetic on the same held-out trajectories. Its rounding differs slightly from the mixed-precision epoch scores.

| Predictor | Predictor bytes | With index | Matched / 8,192 |
|---|---:|---:|---:|
| 640 hidden units, FP16 weights | 7,920,148 | 7,928,340 | 4,215 |
| 256 units, FP16 weights | 3,200,020 | 3,208,212 | 4,012 |
| 256 units, plain Q4 | 939,028 | 947,220 | 3,975 |
| 256 units, corrected Q4 | 939,028 | 947,220 | 3,977 |

The [two held-out projection residuals](results/compression.csv) fell from 24.17 to 12.16 and 5.30 to 3.54. That recovered just two more top choices. The narrower predictor accounts for much of the accuracy tradeoff. The final predictor and index occupy **88.05% fewer bytes** than their 640-unit counterparts. A separate 12-byte text file holds policy thresholds. The target’s 337,236,640-byte file and 10,368-byte offset index are common to every CPU method. A compact configuration with all four files and the policy therefore takes **338,194,240 bytes**. This figure excludes code, tokenizer, runtime scratch buffers and KV state. The benchmark process keeps several alternatives resident for comparison.

We tested on **20 other prompts**, after one excluded warm-up. These prompts are disjoint from the primary CPU panel. We kept the same copy policy, score threshold and full target. The two Q4 variants and the wide FP16 predictor all read the same 8 KiB table directly in this panel.

| Method | Accepted / offered | Pi 4 tokens/s | M1 Max CPU tokens/s |
|---|---:|---:|---:|
| Ordinary greedy | – | 1.521 | 14.78 |
| Copy only | 58 / 85 | 1.590 | 15.34 |
| Wide predictor | 168 / 247 | 1.746 | 16.50 |
| Small predictor, plain Q4 | 165 / 258 | 1.733 | 16.35 |
| **Small predictor, corrected Q4** | **168 / 256** | **1.742** | **16.42** |

The small corrected version beat greedy on **20 of 20 prompts on each CPU**. Aggregate throughput rose by **14.6% on the Pi** and **11.1% on the Mac**. The paired speed ratios were 1.147× (95% interval 1.120 to 1.179) and 1.113× (1.087 to 1.142). Median time for the complete request fell from 21.10 s to 18.57 s on the Pi and from 2.164 s to 1.966 s on the Mac CPU. Median time to the first token increased from 3.430 s to 3.456 s on the Pi and from 330 to 350 ms on the Mac.

The small version retained nearly all the wide version’s throughput. Its paired ratios against the wide predictor were 0.998× (0.981 to 1.015) on the Pi and 0.996× (0.980 to 1.011) on the Mac. The speed difference between plain and corrected Q4 also remains uncertain. The principal benefit here is smaller storage. Both CPUs produced the same [640 timed greedy tokens](results/follow-agreement.csv), with all five methods matching each host’s own baseline. A preliminary Mac trial used expanded row IDs. The recorded follow-up measures the direct gap scan, which reproduced its output byte for byte.

[Full compact totals](results/follow-summary.csv) · [Pi follow-up](results/pi4-follow.csv) · [Mac follow-up](results/m1-follow.csv) · [Harness](follow.cpp)

[Size and hold-out checks](results/compact.csv) · [Smaller model training](results/narrow-fit.csv) · [Independent reader checks](results/compact-check.csv) · [Cross-device differences](results/cross-reader.csv) · [Compact timing pairs](results/follow-paired.csv)

## M1 Max GPU

The [first Metal panel](gpu.py) tested 20 timed prompts. It used the full BB model with the AX specialized rotation implementation. The custom Metal readout accesses Q4 words directly through the index. Indexed prediction averaged 139.18 tokens/s against 128.27 for the synchronous baseline. Its paired interval included a tie (1.107×, 95% interval 0.997 to 1.234). This motivated a second panel with a stronger reference.

The [follow-up](stream.py) used 24 other prompts and four balanced repeats per prompt. For ordinary streaming we submit one greedy step asynchronously before reading the previous token. For the chained draft, we keep the proposed ID on device until the target verifies the pair. Every method uses a single prompt, a 12-token prefill and 32 output tokens. Timings include host and device synchronization.

| Metal path | Aggregate tokens/s | Median first token |
|---|---:|---:|
| Synchronous greedy | 177.50 | 9.76 ms |
| **Asynchronous greedy** | **218.74** | 13.96 ms |
| Full draft with host decision | 160.04 | 10.19 ms |
| Indexed draft with host decision | 167.80 | 10.84 ms |
| Full draft with on-device decision | 182.19 | 10.17 ms |
| Indexed draft with on-device decision | 192.11 | 10.16 ms |

Keeping the indexed decision on device improved paired throughput **1.132×** over the same draft with a host decision. It also beat the chained full view by 1.055× (1.028 to 1.079). Against asynchronous greedy it achieved only **0.889×** (0.863 to 0.917), winning 2 of 24 prompts. All five alternatives reproduced the Metal reference’s 3,072 timed tokens each, including repeats. Absolute GPU rates varied between panels. Compare contemporaneous runs. The CPU and GPU have distinct numeric paths, timing boundaries for the first decision and greedy references.

[Metal head validation](results/metal-check.csv) · [Initial trials](results/metal-trials.csv) · [Initial pairs](results/metal-paired.csv) · [Repeated trials](results/stream-trials.csv) · [Repeated pairs](results/stream-paired.csv)

## What the checks establish

[check.cpp](check.cpp) compares with the original AX reader on eight prompts. Each check starts with a four-position prefill and then verifies two token decisions. The two-position verifier checks both complete logit vectors. The single-position path checks its final vector and both decisions. All **3,646,464 logits per CPU** were numerically equal to the corresponding AX values. The [draft oracle](results/draft-check.csv) separately compares 16 native examples against NumPy across three vocabulary views. On 16 shared inputs, all three draft readers chose the same IDs on both hosts. Of 49,152 query components, 1,030 differed across CPUs and the maximum absolute difference was 0.00000763. The top two scores differed by at most 0.00000382. The gap scan matched the expanded view exactly on each host. Greedy continuations are checked in every timed and warm-up run.

The intervals are percentile intervals from 10,000 paired resamples of prompts. We first average log ratios within each repeated Metal prompt. These are exploratory comparisons across many variants. All prompts come from one English corpus, the Pi runs shared services, and the short fixed workloads continue past EOS. No claim follows for sampling, long chats, other models, other inference engines or energy use.
