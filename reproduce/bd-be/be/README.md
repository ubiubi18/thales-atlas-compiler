# BE · Verifying a proposed token on 1.7B and 4B Qwen3 Base

**At 4B on the Pi 4 the indexed draft improved the rate from 0.1357 to 0.1592 tokens/s.** A 32-token reply still took several minutes. Both paths included [moving eight layers through storage](../REPRODUCE.md). Each CPU comparison includes prefill and checks every output against the same target.

With a 256-unit predictor, an 8 KiB index and the policy, the extra files totaled 1,885,216 bytes at 1.7B and 2,354,208 at 4B. The paired speed ratios against greedy decoding were 1.094× and 1.111× on the Mac and 1.039× and 1.172× on the Pi. The isolated benefit of the index at 4B on the Pi was uncertain.

On the M1 Max GPU, asynchronous greedy decoding reached **124.13 and 88.78 tokens/s** at the two sizes. The fastest speculative configuration at 4B was `chain_index` at 73.92 tokens/s. See the confidence intervals and differences in generated tokens before choosing a backend.

## How the proposal is checked

The [BD conversion](../bd/) with corrected body and vocabulary is the target for each size. The exact and speculative CPU methods use the same Q4 weights, attention code, complete vocabulary and KV representation. The compact model never makes a final decision. Given the previous verified hidden features and the current token embedding, it suggests the next token. The [BC verifier](../../ba-bc/bc/decode.hpp) can evaluate the current token and this guess together, unpacking each weight once for both positions.

If the guess matches the target's first greedy choice, the decoder emits that token and the verified bonus token. If it misses, the decoder returns the target's correction. The stale KV slot gets overwritten before attention can use it. A low-confidence guess or a single remaining output takes an ordinary one-position step. Context starts over for each request. The [paired logit test](../../ba-bc/bc/check.cpp) checks causal ordering and the [benchmark](bench.cpp) rejects any CPU continuation that differs from its greedy reference.

## Predictors and controls

We train separately for each model and each predictor width on the Mac. The [training code](fit.py) keeps BC's optimizer, seed, 18 epochs, 512-example batches and validation rule. The 1.7B run captures outputs of layers 4, 16 and 26. The 4B run uses layers 5, 21 and 33 at similar relative depths. Both add the target's final normalized state and the current token embedding. A single hidden layer with RMS normalization and SiLU maps five hidden vectors to one predicted vector.

[Teacher trajectories](../../ba-bc/bc/teacher.py) start from 4,096 distinct 12-token WikiText-2 training prefixes. Training excludes exact matches to the development and benchmark prompts. Each prefix supplies 32 transitions. We use 122,880 transitions to fit the predictor and choose the earliest best epoch on 8,192 others. These are agreements with the Q4 teacher during fitting. They have a different interpretation from BD's next-token accuracy on the corpus.

The [index](../../ba-bc/bc/train.py) ranks vocabulary rows by how often they win on the fitting trajectories. Ties use a 10,240-position validation list and then token ID. We sort the chosen 4,096 IDs and store their unsigned 16-bit gaps. An ID can exceed 65,535 as long as each gap fits. The [native reader](../../ba-bc/bc/compact.hpp) accumulates those gaps directly. The table occupies **8,192 bytes** in the file and in memory. All widths for a given target use the same table.

| CPU method | How it proposes a token |
|---|---|
| `exact` | Always run one target position during decoding. |
| `copy` | Copy the continuation of the longest matching suffix of at least two tokens. |
| `wide` | Use a 640-unit FP16 predictor and the packed index. |
| `small_full` | Use a 256-unit corrected Q4 predictor and score all 151,936 possible draft rows. |
| `small` | Use the same 256-unit predictor and the packed index. |
| `tiny` | Use the packed index and a corrected Q4 predictor with 128 units for 1.7B or 64 for 4B. |

Every neural CPU method first tries a matching suffix of at least four tokens. Otherwise it asks the predictor and requires a top-two margin of at least 1.0. These thresholds transfer unchanged from [BC](../../ba-bc/bc/). Only the draft readout changes between `small_full` and `small`. BD's correction is also applied to the two smaller predictors' matrices. We retain uncorrected Q4 as a separate holdout control. The size table counts the bytes needed for one configuration, including its policy when used. The benchmark process keeps several alternatives resident for comparison.


## Results

### Qwen3-1.7B-Base

On the 8,192 reserved transitions, the wide model matched **4,100** teacher decisions. For FP16, ordinary Q4 and corrected Q4 respectively, the 256-unit predictor matched **3,873 / 3,877 / 3,877** decisions and the 128-unit predictor matched **3,714 / 3,695 / 3,696**. See [256-unit](results/a/compact-compact.csv) and [smaller predictor](results/a/tiny-compact.csv) checks.

The target and its CPU offset index total 971,252,704 bytes. The table counts the extra bytes needed by each configuration. CPU rates include prefill. The speed ratios in brackets use paired prompt times relative to greedy decoding.

| Method | Extra bytes | M1 CPU tok/s | Paired × [95%] | Pi 4 tok/s | Paired × [95%] |
|---|---:|---:|---:|---:|---:|
| `exact` | 0 | 5.099 | 1.000 | 0.4977 | 1.000 |
| `copy` | 12 | 5.273 | 1.036 [1.014, 1.061] | 0.5032 | 1.012 [0.996, 1.030] |
| `wide` | 15,845,920 | 5.623 | 1.104 [1.080, 1.128] | 0.5158 | 1.038 [1.013, 1.063] |
| `small_full` | 1,877,024 | 5.010 | 0.985 [0.958, 1.013] | 0.4589 | 0.924 [0.899, 0.952] |
| `small` | 1,885,216 | 5.572 | 1.094 [1.068, 1.121] | 0.5165 | 1.039 [1.015, 1.063] |
| `tiny` | 999,968 | 5.476 | 1.076 [1.048, 1.104] | 0.5092 | 1.025 [0.999, 1.050] |

| CPU | Accepted / pairs, wide | 256 full | 256 indexed | Smallest | 256 indexed vs full × [95%] |
|---|---:|---:|---:|---:|---:|
| M1 Max | 193 / 310 | 177 / 291 | 178 / 292 | 167 / 298 | 1.112 [1.101, 1.120] |
| Pi 4 | 193 / 310 | 177 / 291 | 178 / 292 | 167 / 298 | 1.124 [1.114, 1.137] |

On each CPU the paired causal test matched all 2,430,976 logits and the single-step check matched a further 1,215,488. The independent predictor checks found zero decision mismatches. Comparing the two CPUs gave **0 different positions out of 768** in the timed greedy output. Every speculative CPU configuration matched its own target throughout.

Across the timed Pi requests the process reached 959.4 MiB peak RSS and read 0.000 GB from storage. The host registered 9,984 pages swapped out during those measurements. The minimum reported available memory at a request boundary was 2140.7 MiB. This count includes reclaimable file pages.

| M1 Max Metal | Tokens/s | Median first token, ms | Paired × vs sync [95%] | Paired × vs stream [95%] | Different tokens / 3,072 |
|---|---:|---:|---:|---:|---:|
| `sync` | 97.37 | 20.17 | 1.000 | — | 0 |
| `stream` | 124.13 | 28.62 | 1.261 [1.234, 1.287] | 1.000 | 0 |
| `full` | 83.42 | 25.35 | 0.859 [0.816, 0.901] | 0.681 [0.653, 0.710] | 0 |
| `index` | 81.04 | 26.98 | 0.830 [0.791, 0.871] | 0.659 [0.634, 0.685] | 0 |
| `chain_full` | 90.00 | 24.52 | 0.928 [0.892, 0.967] | 0.736 [0.707, 0.767] | 0 |
| `chain_index` | 95.15 | 22.30 | 0.979 [0.936, 1.023] | 0.777 [0.748, 0.805] | 0 |

See [CPU times and work counts](results/a/summary.csv), [paired CPU comparisons](results/a/timing-pairs.csv), [resource use](results/a/resources.csv), [Metal trials](results/a/stream-trials.csv), [paired Metal comparisons](results/a/stream-paired.csv) and [all measurements](results/a/).

### Qwen3-4B-Base

On the 8,192 reserved transitions, the wide model matched **3,957** teacher decisions. For FP16, ordinary Q4 and corrected Q4 respectively, the 256-unit predictor matched **3,808 / 3,784 / 3,793** decisions and the 64-unit predictor matched **3,424 / 3,402 / 3,415**. See [256-unit](results/b/compact-compact.csv) and [smaller predictor](results/b/tiny-compact.csv) checks.

The target and its CPU offset index total 2,268,871,888 bytes. The table counts the extra bytes needed by each configuration. CPU rates include prefill. The speed ratios in brackets use paired prompt times relative to greedy decoding.

| Method | Extra bytes | M1 CPU tok/s | Paired × [95%] | Pi 4 tok/s | Paired × [95%] |
|---|---:|---:|---:|---:|---:|
| `exact` | 0 | 2.190 | 1.000 | 0.1357 | 1.000 |
| `copy` | 12 | 2.276 | 1.040 [1.021, 1.062] | 0.1459 | 1.073 [1.039, 1.116] |
| `wide` | 19,804,704 | 2.461 | 1.126 [1.098, 1.155] | 0.1638 | 1.203 [1.149, 1.273] |
| `small_full` | 2,346,016 | 2.298 | 1.052 [1.023, 1.082] | 0.1565 | 1.150 [1.091, 1.226] |
| `small` | 2,354,208 | 2.428 | 1.111 [1.083, 1.141] | 0.1592 | 1.172 [1.126, 1.230] |
| `tiny` | 694,560 | 2.397 | 1.097 [1.071, 1.125] | 0.1584 | 1.163 [1.113, 1.227] |

| CPU | Accepted / pairs, wide | 256 full | 256 indexed | Smallest | 256 indexed vs full × [95%] |
|---|---:|---:|---:|---:|---:|
| M1 Max | 213 / 326 | 200 / 319 | 200 / 321 | 178 / 288 | 1.056 [1.053, 1.059] |
| Pi 4 | 213 / 326 | 200 / 319 | 200 / 321 | 178 / 288 | 1.019 [0.983, 1.039] |

On each CPU the paired causal test matched all 2,430,976 logits and the single-step check matched a further 1,215,488. The independent predictor checks found zero decision mismatches. Comparing the two CPUs gave **0 different positions out of 768** in the timed greedy output. Every speculative CPU configuration matched its own target throughout.

Across the timed Pi requests the process reached 1822.4 MiB peak RSS and read 1982.868 GB from storage. The host registered 1,758,348 pages swapped out during those measurements. The minimum reported available memory at a request boundary was 2086.1 MiB. This count includes reclaimable file pages.

| M1 Max Metal | Tokens/s | Median first token, ms | Paired × vs sync [95%] | Paired × vs stream [95%] | Different tokens / 3,072 |
|---|---:|---:|---:|---:|---:|
| `sync` | 77.81 | 34.46 | 1.000 | — | 0 |
| `stream` | 88.78 | 34.47 | 1.141 [1.138, 1.144] | 1.000 | 0 |
| `full` | 70.27 | 34.75 | 0.905 [0.882, 0.929] | 0.793 [0.773, 0.815] | 0 |
| `index` | 72.77 | 34.44 | 0.937 [0.914, 0.962] | 0.821 [0.800, 0.844] | 0 |
| `chain_full` | 71.40 | 34.40 | 0.920 [0.897, 0.943] | 0.806 [0.786, 0.827] | 0 |
| `chain_index` | 73.92 | 34.50 | 0.952 [0.928, 0.978] | 0.835 [0.812, 0.858] | 0 |

See [CPU times and work counts](results/b/summary.csv), [paired CPU comparisons](results/b/timing-pairs.csv), [resource use](results/b/resources.csv), [Metal trials](results/b/stream-trials.csv), [paired Metal comparisons](results/b/stream-paired.csv) and [all measurements](results/b/).

## Why the device matters

At 1.7B the 256-unit draft can reuse the target vocabulary through an 8 KiB index. Comparing `small` with `small_full` holds the draft network fixed. The indexed version took less time on both CPUs. Its acceptance count changed by just one pair on this panel. At 1.7B the full-vocabulary version fell below greedy throughput on the Pi. Its M1 Max CPU estimate was slightly below greedy with an interval spanning parity.

At 4B we chose to leave headroom for other processes on the Pi. The [reader](../bd/release.inc) and [launcher](../native.sh) release pages of the last eight layers after each pass for every method. We did not test a fully resident 4B Pi run. The CPU timing includes reads during generation. Verifying two target positions per weight pass can save storage traffic as well as computation. The result depends on the device's memory pressure and storage speed. The unpaged Mac timings answer a different deployment question.

At 4B the wide 640-unit predictor was fastest among the tested CPU methods. On the Pi it reduced the number of target calls from 768 to 555 and measured storage reads from 401.36 to 296.63 GB across 24 requests. The compact indexed method used 2.35 MB of extra storage and read 306.86 GB. Its 1.019× comparison against the same full-vocabulary predictor on the Pi has a 95% interval spanning parity. The 1.172× result compares the complete method with ordinary greedy decoding. Each took several minutes to generate 32 tokens on this device. The result is useful as a test of resource tradeoffs. These 4B rates are too low for an interactive Pi assistant.

On Metal an asynchronous greedy baseline already overlaps the device work and host synchronization. The CPU method's reduction in weight passes alone cannot predict the benefit on this backend. Use the paired column against `stream`, alongside differences from the local greedy output, when deciding which Metal option to run.


## Measurement and limits

The [harness](bench.cpp) uses row 22 from the frozen speed panel for an excluded warm-up. Rows 23 through 46 supply 24 distinct timed requests per method. Each has 12 input and 32 verified output tokens, including any tokens after EOS. A balanced schedule rotates all six methods through each execution slot four times. Shared prefill processes the first eleven inputs in groups of 4, 4, 2 and 1, then the twelfth input participates in the first decision. Timings cover prefill, proposal, copy search, vocabulary scoring, target work, acceptance, correction and rejected work. Loading, checksum checks, file output, final equality checks and tokenization are outside the timed interval.

Total throughput divides 768 emitted tokens by summed wall time. A paired ratio uses the geometric mean of per-prompt control time divided by candidate time. Values above one favor the candidate. Ranges are percentile intervals from 10,000 paired prompt resamples. They cover prompt variation within this experiment. Many comparisons share prompts and targets. The tests do not establish energy savings, sampling correctness, long-context performance or results for other engines.

The [resource counters](../bd/metrics.hpp) report process peak RSS and major faults outside the timed sections. Linux also reports process storage reads and changes in the host-wide swap-out counter. Values of −1 indicate unavailable counters. Host activity can affect these figures. The maximum RSS is cumulative within a process and cannot isolate one predictor's footprint. Use the serialized file totals for storage comparisons.

The [Metal comparison](../../ba-bc/bc/stream.py) has its own numeric path and greedy reference. It uses the wide FP16 predictor, keeps the full verification vocabulary, and compares the dense and indexed proposal heads with and without a host decision. Its chained variant keeps the proposed token on device until the target verifies the pair. It proposes on every eligible step without the CPU copy or confidence gates. The asynchronous greedy baseline submits the next step before retrieving the previous output. Four balanced passes over the same 24 prompts yield 3,072 timed positions per method. The paired analysis averages log ratios within a prompt before resampling.
