# AY · Which vocabulary should a speculative draft use?

**The 8 KiB index saved 0.27% of combined storage.** Its 4,096 token IDs let the 7,895,567-byte draft reuse its input table. On the second panel the Pi 4 generated 5.99 tokens/s with the target alone, 10.78 with the indexed draft and 10.90 with a separate 1.20 MB Q8 shortlist. The corresponding M1 Max rates were 96.33, 102.09 and 107.40. Every verified continuation matched the greedy target. Verifying several guesses together helped on the Pi. The six-field head showed no consistent advantage over a simple shortlist.

[Reproduction](REPRODUCE.md) · [Raw trials](results/) · [Notices and related work](NOTICE.md)

## Two models and one fixed output rule

The target is the complete FP32 `stories110M` checkpoint with a 32,000-token output layer tied to the input embedding. We keep it unmodified. At 438,381,596 bytes, it already includes its 98,304,000-byte vocabulary. The [AW draft](../aw/) is a 7,895,567-byte packed `stories15M` with the same vocabulary and token numbering. We keep its input table and all its inner weights fixed. The first experiment adds a separately serialized Q8 head. The follow-up also reads the input table directly, so we can count the cost of having an extra head.

At each step the draft greedily proposes up to three tokens. The [target](target.hpp) reads each FP32 matrix once for up to four positions, using causal attention and the same arithmetic for each output as its one-token path. The [verification loop](greedy.hpp) emits the matching prefix followed by the target’s first correction or a bonus token. Any stale cache positions are overwritten before use. The draft must catch up on a fully accepted block. The benchmark charges that step, the discarded work, the prompt and all output tables to the corresponding method. There is no sampling and no early exit at EOS.

The panels contain 16 distinct timed prompts each. Eight in each panel include at least one token absent from our small frequency table, labeled *rare*. All 11 text tokens in each of the other prompts were observed. The frequency sample is the same 90 ASCII training stories as [the original table experiment](../../stories15m/README.md). Absence from that sample does not imply absence from training. Every prompt starts with an additional BOS token and generates exactly 32 new tokens. We selected unique prefixes from AW's replication panel, disjoint across the two generation panels and the separate filter diagnostic.

## First panel · changing the draft output head

| Draft output | Extra head bytes | Total model bytes | Accepted / proposed | M1 Max tok/s | Pi 4 tok/s |
|---|---:|---:|---:|---:|---:|
| Target only | 0 | 438,381,596 | — | 101.13 | 6.02 |
| Full Q8 | 9,344,024 | 455,621,187 | 330 / 509 | 104.97 | 10.68 |
| Shared Q8 | 4,462,420 | 450,739,583 | 330 / 509 | 105.86 | 10.99 |
| Fixed Q8 list, 4,096 | 1,204,248 | 447,481,411 | 330 / 509 | 107.01 | 10.94 |
| 12-bit anchor | 1,260,056 | 447,537,219 | 330 / 509 | 106.48 | 11.10 |
| Six Thales fields | 1,544,728 | 447,821,891 | 330 / 509 | 106.29 | 11.05 |
| Fixed Q8 list, 512 | 150,552 | 446,427,715 | 317 / 551 | 100.99 | 10.44 |
| Five filters + 512 protected | 4,477,803 | 450,754,966 | 319 / 542 | 100.16 | 10.60 |

The [head converter](build.cpp) uses the original Q8 quantization and priority ordering. The fixed lists copy the highest priority rows and their token IDs. Shared Q8 maps 16,938 near-duplicates to a single representative and keeps all 32,000 output addresses. The anchor uses 4,096 rows with a 16-bit index per token. The six fields represent each half using a 12-bit anchor, an 8-bit residual and a 4-bit residual. Address folding is a permutation. The extra residual books and addresses cost 284,672 bytes over the anchor alone. All primary figures count the 24-byte header in each head file. The [reader](heads.hpp) uses ARM dot instructions where available and widening multiplies on the Pi.

The full Q8, shared Q8, 4,096-row list, anchor and six-field versions each accepted 330 of 509 proposals. They emitted 512 verified tokens from 182 target calls, or 2.81 tokens per call. The draft spent 591 post-prefill steps on proposals and cache catch-up. There were 84 rejection events and 179 discarded proposals, including tokens beyond the first disagreement. Verification evaluated 691 target positions. Vectorizing those positions matters more here than minimizing the count alone.

The 4,096-row Q8 list delivered **1.835×** paired end-to-end speed on the Pi relative to target-only (95% interval 1.702–1.993) and **1.068×** on the Mac (0.998–1.142). The preliminary Pi pass put the list ahead of the anchor and six-field heads. The final pass reversed that small lead. The three do comparable work, and the difference between them is too small to treat as a stable ranking. Time to first token increased from 559 to 693 ms on the Pi and 50 to 74 ms on the Mac, measured by the median.

The same list accepted 174 of 232 proposals on common prompts and 156 of 277 on rare prompts. Its paired speed ratios were 1.976× and 1.704× respectively on the Pi, 1.146× and 0.996× on the Mac. The strata have just eight prompts each.

[Per-stratum results](results/summary.csv) · [M1 Max trials](results/m1-decode.csv) · [Pi 4 trials](results/pi4-decode.csv) · [Preliminary pass](results/preliminary.csv)

## Does multiplying filters preserve the winner?

On 32 separate prefixes we fed 32 true tokens each to the draft, giving 1,024 query states. For each of five disjoint groups of 16 channels from the first 80 channels, compare the partial dot product with its average across the 15,063 unique shared rows. A row must pass every filter up to the stated stage. We also test bypassing all filters for the top 512 rows. The best row is the one selected by the complete shared Q8 draft head on the same state. It can differ from both the target and the next token in the dataset.

| Tests passed | Mean surviving rows | Best kept / 1,024 | Mean rows with 512 protected | Best kept with protection |
|---:|---:|---:|---:|---:|
| 0 | 15063.0 | 1024 | 15063.0 | 1024 |
| 1 | 7377.9 | 514 | 7742.7 | 986 |
| 2 | 3806.0 | 427 | 4248.9 | 981 |
| 3 | 1619.5 | 313 | 2094.4 | 971 |
| 4 | 431.6 | 257 | 919.0 | 954 |
| 5 | 216.3 | 239 | 712.2 | 949 |

Both hosts gave the same best-row counts. The displayed row means come from the M1 Max.

Five filters remove most alternatives and often remove the winner too. Protecting frequent tokens helps. The fixed 512-row list alone kept the best row on 893 positions. The 4,096-row list did so on 1,018. The fifth-stage protected version pays for traversing the shared table, the 512-row mask, the mean vector and partial scores before scoring survivors. Its serialized mask is one byte per unique row. The amount of candidate reduction alone overstates the saving.

A tensor product multiplies rank fractions exactly. Our observed row-retention fractions depend on the input and correlations between groups. The neural network supplies no guarantee that a correct choice survives each stage. The first filter retained the best row in only 514 cases despite retaining about half of all rows. Repeating the same binary test would leave that set unchanged.

[Comparison with Figure 1.3](../geometry.md) · [Diagnostic](probe.cpp) · [Counts per stage](results/probe-summary.csv) · [M1 Max](results/m1-probe.csv) · [Pi 4](results/pi4-probe.csv)

## Can five soft factors beat the same number of fixed candidates?

We also tested a closer numerical analogy to [Figure 1.3](../geometry.md). Each above-average or equal group score gets a factor of one and each miss gets ½. A row failing `k` of the five tests receives `2⁻ᵏ`. Thus an exact product ranking needs only the number of failures. The same 80 channels provide a continuous control that ranks by the sum of the five partial dot products. The partial sum and the product are two different scores.

For each query we take **exactly 4,096 rows** and then compute their complete 288-channel Q8 scores. Ties in the screen favor membership in the fixed 4,096-entry list, then the smaller row number. In the protected variant 512 rows have reserved slots within that same budget. All dynamic variants use the shared Q8 rows. We verified that the fixed list contains 4,096 distinct rows with the same weights, scales and representative token IDs. Equality below means agreement with the complete shared draft head’s chosen token. It says nothing about whether that token was the next one in the story.

| Selection | Same choice / 1,152 | Recovered vs fixed | Lost vs fixed | M1 Max µs | Pi 4 µs |
|---|---:|---:|---:|---:|---:|
| All 15,063 shared rows | 1,152 | 1 | 0 | 113.29 | 1,752.66 |
| Fixed 4,096 | **1,151** | — | — | **25.52** | **472.14** |
| Five factors | 1,011 | 1 | 141 | 141.17 | 2,778.48 |
| Five factors, 512 protected | 1,144 | 1 | 8 | 140.08 | 2,807.86 |
| Partial sum | 1,140 | 1 | 12 | 242.79 | 3,179.32 |
| Partial sum, 512 protected | 1,149 | 1 | 3 | 248.71 | 3,217.51 |

We used 36 additional prefixes (18 in each frequency stratum) from the same AW replication file. We excluded every previous AY prefix and filter window by the first 11 token IDs. Each window contributes 32 teacher-forced choices including the shared BOS start. They are correlated observations. All six methods see exactly the same hidden state at each position. The devices gave the same per-window counts. **The protected product recovered the one case missed by the fixed list, but sacrificed eight other choices.** The gap between the protected sum and the fixed list is only two choices, too small for a general quality claim.

These are mean single-thread head times. Each method occupies every timing position equally often. Query quantization, collecting scores, screening and final selection are inside the timer. The draft body, setup and comparison are outside. Five tests on 15,063 rows already read 1,205,040 quantized weights, more than the 1,179,648 in the complete static list. The dynamic methods then score the 4,096 survivors in full. Protection skips screening the 512 reserved rows. The product uses twelve priority buckets. The partial sum uses `std::nth_element`, so their times include different selection costs. Neither timed path materializes tensor products.

The dynamic screen uses the 4,477,803-byte gated head and 8,192 bytes of fixed IDs, **4,485,995 bytes** in total. The implementation uses the equivalent ID list from the loaded fixed head for tie-breaking. It builds a representative table, membership mask and scratch arrays at runtime. The fixed baseline stores **1,204,248 bytes** including its Q8 vectors. Running all six comparisons together requires additional memory. This diagnostic tests a selection rule separately from the two generation panels. It provides no speedup for this workload.

[Implementation](weighting.cpp) · [Summary](results/weighting.csv) · [M1 Max times](results/m1-weighting.csv) · [Pi 4 times](results/pi4-weighting.csv)

## Second panel · reuse the input table directly

The [tied reader](views.cpp) uses the draft’s existing packed four-bit rows for the output. The full view requires zero extra stored bytes. The restricted view needs just 4,096 unsigned 16-bit IDs, the same IDs as the auxiliary Q8 shortlist. The precision and memory access patterns differ. This is a new panel. Its comparison with a separate Q8 shortlist takes place within this panel.

| Draft output | Extra head bytes | Total model bytes | Accepted / proposed | M1 Max tok/s | Pi 4 tok/s |
|---|---:|---:|---:|---:|---:|
| Target only | 0 | 438,381,596 | — | 96.33 | 5.99 |
| Fixed Q8 list, 4,096 | 1,204,248 | 447,481,411 | 336 / 489 | 107.40 | 10.90 |
| Full tied input table | 0 | 446,277,163 | 332 / 501 | 92.06 | 9.82 |
| 4,096 tied rows | 8,192 | 446,285,355 | 331 / 504 | 102.09 | 10.78 |

The tied list saves **1,196,056 bytes**, or 99.32% of the auxiliary Q8 head. On the Pi, its paired speed ratio was 1.812× versus target-only (95% interval 1.722–1.904) and 0.991× versus the separate Q8 list. The corresponding ratios on the Mac were 1.064× (1.013–1.114) and 0.950×. The tied list still requires the complete draft and target. Its 8 KiB index reduces the combined storage by only 0.27% compared with the separate Q8 list. Use the extra Q8 table if those last few percent of Mac throughput matter. The tied list is attractive on the memory-constrained device.

[Second panel](results/views-summary.csv) · [M1 Max trials](results/m1-views.csv) · [Pi 4 trials](results/pi4-views.csv)

## Checks, timing and limitations

The [independent NumPy reference](oracle.py) and the C++ verifier matched on all 128 teacher-forced choices per host. The largest absolute loss difference was 0.00001609 nats. Changing the C++ batch width from one to two, three or four changed **zero of 4,096,000 logits** per host. Across both panels each device then checked 5,120 speculative tokens against its own ordinary greedy continuations. All matched. Direct [comparison of the two devices](results/agreement.csv) found 0 differences over 1,024 timed target tokens. [Verification summary](results/verification.csv) · [Mac](results/m1-verify.csv) · [Pi](results/pi4-verify.csv)

Each host runs single-threaded on the CPU. We balance execution order within each prompt class, use a separate warm-up and reset logical KV state per prompt. Timings include serial draft prefill, batched target prefill, verification of all proposed positions, the final partial block, and greedy decisions. Conversion, model loading, tokenization, comparison with the target-only answer and writing the private result file are outside the timer. The time to the first token includes verification of the first batch. Aggregate verified throughput divides all emitted tokens by total wall time. Speed ratios use the geometric mean of paired time ratios, with percentile intervals from 10,000 paired prompt resamples. Intervals describe 16 inputs on a shared machine, without corrections for multiple comparisons.

The first-pass [Mac](results/preliminary-m1.csv) and [Pi](results/preliminary-pi4.csv) data are retained separately. The shared loop was extracted for the second panel. The main table uses measurements from the final implementation. Both passes use the same prompts, so they are not independent replications. Storage counts the target and one chosen draft configuration. The harness keeps multiple comparison heads in memory. KV state, work arrays, allocator overhead, the tokenizer and executable are not part of the serialized sizes. Timings here cannot predict the benefit for a modern instruction model, a GPU engine or a stochastic sampler.
