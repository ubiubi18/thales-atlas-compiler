# Weight transfer and local inference

[Project overview](../../README.md#weight-transfer-and-local-inference) · [Reading](#reading-in-two-languages) · [Execution](#storage-and-execution) · [DeepSeek](#deepseek-and-engram) · [Attribution](#sources-and-licenses)

**The best choice depended on the limit.** On Qwen3-4B-Base, flexible triples predicted better than our mixed-bit scalar controls at nearly the same file size. Scalar groups of 128 used less peak physical memory during generation. Larger Q4 predicted text better than either compact format.

This directory contains aggregate tables from the original studies. The newer findings below link to public research reports. The full fitting code, checkpoints and evaluation text are outside this release. [Thales Runner](https://github.com/ubiubi18/thales-runner) has its own supported models and benchmarks.

## What the new controls show

We tested four ways of storing three weights together. A 30-entry table can use a rectangular grid, points on two spheres, freely selected odd triples or a set closed under coordinate permutations. All four use **1,758,699,690 weight-file bytes**. The two newer tables came unchanged from Qwen3-0.6B Chat. We still needed to fit the 4B model's code choices, order, scales and normalization gains.

| Qwen3-4B-Base | Weight GB | Perplexity ↓ on 16,384 additional targets | ARC correct / 256 |
|---|---:|---:|---:|
| Larger Q4 with gains | 2.263 | 18.30 | 227 |
| Free odd triples | 1.759 | 22.17 | 225 |
| Symmetric odd triples | 1.759 | 22.50 | 226 |
| Two shells | 1.759 | 24.16 | 204 |
| Mixed-bit scalar groups of 128 | 1.759 | 24.33 | 201 |
| Mixed-bit scalar groups of 64 | 1.759 | 25.26 | 198 |
| Rectangular grid | 1.759 | 25.90 | 207 |

The [four-table comparison](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7965229146) used the same 16 orders, five weight updates and 512 gain steps. We chose between update schedules by divergence from the teacher on eight validation windows. The [scalar and serving comparison](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7984425309) added two allocations of two- and three-bit weights. Scalar 128 used 1,010 fewer bytes than the free table. Free triples lowered loss in all 16 text blocks against scalar 128, fixed 30 science answers and spoiled six. The one-question gap between free and symmetric tables cannot establish a winner. We added the scalar comparison after seeing the table results and reused the same panels. The extra 16,384 targets come from separate positions in the same WikiText-2 corpus.

**Loading changed the tradeoff.** The free table expanded to 2.263 GB of model tensors vs 1.759 GB for scalar 128. Median peak physical footprint through generation on an M1 Max was 3.090 vs 2.911 GB. With the question workload included, the medians rose to 3.962 vs 3.361 GB. Host peak RSS alone ranked them the other way at 1.368 vs 1.960 GB. Both methods won four of eight timing rounds with one stream and four of eight with four streams. Each stream had 12 input and 32 generated tokens. These results support a prediction advantage over the two scalar allocations tested. They show no consistent speed lead.

### Do the lengths themselves matter?

The [fixed-direction experiment](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7992565053) kept all 30 original rays and their shell memberships. With two lengths we fitted one multiplier per shell. With independent lengths we fitted one per ray. Each experimental file used 1,758,700,080 bytes. Both used the same decoder, which expanded to **6.129 GB** of model tensors. Neither is the ordinary Q4 reader.

| Fitting rule after gain recovery | Two lengths, perplexity | Independent lengths, perplexity | Articles favoring independent |
|---|---:|---:|---:|
| Ordinary updates | 25.26 | 23.11 | 45 / 48 |
| Stabilized updates | 25.00 | 22.45 | 47 / 48 |

The 48 WikiText-2 articles were outside our fitting spans. We cannot exclude exposure during pretraining. We averaged three fitting samples within each article before resampling articles. The stabilized loss change was −0.1076 nats/token with a 95% interval of −0.1274 to −0.0882. Even against the stronger original two-shell file, independent lengths saved 0.0805 [0.0611, 0.0997] nats/token. On this same article panel the original free odd triples reached 21.94 and larger Q4 reached 18.53. Those last comparisons change the decoder.

**A local win can mislead.** The final feed-forward block was the only one of 36 where two shells beat free triples on local relative squared output error. That win disappeared when we excluded the initial position. On 32 additional articles we inserted just that block into the free model and left all normalization gains unchanged. One extra first-target hit came at the cost of 66 later hits, a net loss of 65 in 8,192 predictions. Reversing the swap also worsened mean loss.

The evidence favors flexible lengths on these directions. It leaves open how other direction sets, rounding rules or retraining would perform. The linked follow-ups have yet to be independently reproduced.

## What survives at a fixed size?

We kept the packed Q4 codes and fitted the scale and offset of each feed-forward group. We weighted each column by its mean squared input activation on the calibration examples. We then recalibrated normalization gains. The resulting model uses the ordinary Q4 inference path. The weighted and calibrated files each contain **2,263,023,224 bytes**, including the header. The weighted folder adds 29,263 bytes for configuration and notes.

| Qwen3-4B-Base variant | Weight GB | KL to parent ↓ | Perplexity ↓ | Parent match | Correct next token | ARC / 1,024 | Tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original BF16 | 8.045 | 0 | 16.48 | 100% | 46.01% | 955 | 31.30 |
| Calibrated Q4 | 2.263 | 0.10440 | 17.38 | 84.48% | 45.37% | 947 | 73.49 |
| **Weighted Q4** | **2.263** | **0.07341** | **17.07** | **85.96%** | **45.34%** | **949** | **73.74** |
| Weighted three-bit feed-forward layers | 1.885 | 0.25669 | 19.55 | 75.74% | 43.57% | 918 | 68.59 |
| Narrower 3.35B Q4 | 1.885 | 0.28503 | 19.42 | 75.33% | 43.35% | 766 | 73.34 |

Weighted Q4 used **71.9% fewer weight bytes** than BF16. The paired throughput ratio was **2.358×** against BF16 and **1.004×** against calibrated Q4, with 95% intervals of 2.329–2.384 and 0.994–1.014. The 29.7% drop in KL against calibrated Q4 measures a closer fit to the parent. It gave 484 more top-token matches and 11 fewer correct next tokens. On science questions the same change fixed 11 answers and spoiled nine. The accuracy differences are unresolved.

The two smaller models have exactly 1,884,695,552 tensor bytes each. Keeping the channels yielded 152 extra correct science answers and 6.7% lower paired throughput. The narrower model had slightly better text perplexity. A later fit on science prompts reached 846/1,024 for the narrower model at 75.1 tokens/s in a separate session.

**How to read the tables**

* [Text predictions](text.csv) use 32,768 held-out WikiText-2 positions with the reference prefix supplied at each step. Forward KL and negative log likelihood are in nats per token. Match compares the most likely token with the parent's pick. Accuracy compares it with the observed text. In the table above, use series `same` and methods `teacher`, `deploy-norm-full`, `deploy-norm-weight4`, `deploy-norm-weight3` and `deploy-norm-small`.
* [Inference and science](inference.csv) pairs each method with its own timing run. The table above uses `budget`. We scored 512 Easy and 512 Challenge four-choice ARC test questions with a fixed letter prompt. This diagnostic panel has seen repeated use. These are custom scores. [Paired science and speed](budget-pairs.csv) uses 10,000 resamples within difficulty for questions and paired prompt resampling for throughput.
* Batch size was one on a 32 GiB M1 Max with a 24-core GPU. We ran 24 fixed 12-token prompts twice in opposite orders after warm-up. Overall tokens/s counts 32 generated tokens per request and includes prompt processing. Decode counts the last 31. Setup is separate. GB and MB are decimal. Peak MLX bytes are the median of pass peaks for `student` and `budget` and the maximum for `grid`. In `grid` the speed and complete continuation reference is calibrated Q4. The other two series use their BF16 parent. Science gains and losses use the parent throughout.
* [Paired text comparisons](controls.csv) give the first method minus the second. For text we resampled 128 regions. Intervals describe these inputs with the fitted weights held fixed. Multiple comparisons and variation across training runs can make small differences look more reliable than they are.

<a id="where-geometry-helped"></a>

## When the fitting method changed the winner

Each compact group stores **64 feed-forward weights in 24 bytes**. Twenty-one bytes each select a signed triple. A further byte stores the last scalar and a permutation index. Two bytes hold a local gain. Both alternatives have 30 positive triples, 16 permutations and 1,114 bytes of tables. One uses a Cartesian product of 5 × 3 × 2 levels. The other draws triples from two radii in normalized coordinates. We start from BF16 feed-forward weights and keep the calibrated Q4 attention and vocabulary.

The two folders use **1,765,753,718 bytes each**, including the tables. The [signed series](text.csv) scores the same 32,768 WikiText-2 targets. Lower perplexity is better.

| Fit | Grid perplexity | Two-sphere perplexity | Grid hits | Two-sphere hits |
|---|---:|---:|---:|---:|
| Initial assignment | 187.23 | **129.22** | 7,380 | 7,930 |
| Five ordinary updates | **40.66** | 164.60 | 11,293 | 6,944 |
| Five updates with late stabilization | **50.91** | 73.06 | 10,598 | 9,300 |
| Stabilized codes with normalization gains refitted | 25.74 | **23.29** | 13,069 | 13,401 |

**What changed?** The ordinary and stabilized fits share their first three updates. Stabilizing the last two increased grid loss by 0.225 nats/token and decreased sphere loss by 0.812. In this original series only the stabilized codes received the 512 normalization updates. In the [later ordinary-grid refit](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7965229146), perplexity dropped from 40.66 to 25.47. That improved on the stabilized grid's 25.74 but still trailed the stabilized shells at 23.29.

After normalization fitting the two-sphere model reduced loss by 0.100 nats/token relative to the grid. The paired 95% interval was 0.087–0.113 across 128 sampled regions with the weights fixed. It does not cover variation across fitting seeds or new documents. The larger calibrated Q4 reference scored 17.38 perplexity. On ARC, the two-sphere model fixed 83 errors and introduced 75 compared with the grid, for **852 vs 844 of 1,024**. The difference is inconclusive.

**What did we isolate?** The original tables change directions and lengths together. Each contains 30 distinct positive directions. At a fixed group scale only three directions in the two-sphere table admit a second length in our four-bit format. The later [fixed-direction comparison](#do-the-lengths-themselves-matter) needed a more flexible format. The old grid result cannot establish an advantage from radius sharing or computation reuse.

The [reviewer's alternatives](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7953441893) each have 25 positive directions for 30 entries. The symmetric alternative has nine lengths. Our 16 permutations reorder the whole group of 64 weights, so they can change which three weights become neighbors even with a symmetric table. [Table definitions and controls](../../EVIDENCE.md#the-two-sphere-claim)

The [inference series `grid`](inference.csv) measures generation after expansion to Q4. The [direct reader](#storage-and-execution) was slower, and peak MLX allocation and resident process memory moved in opposite directions.

**Thales and resonance controls.** For each retained channel we considered rotating its input direction toward a correction estimated from removed channels. The Thales grid samples points on a unit circle using `((1−t²)/(1+t²), 2t/(1+t²))`. The correction is folded into the weights before inference. In the matched `balanced75` comparison, the Thales fit reduced KL relative to ridge by 3.3% at 1.7B and 4.7% at 4B. A power-of-two grid gave nearly the same results. Our resonance score rewards lag correlations that repeat with the same sign in two calibration subsets. We checked the channel ranking by shuffling time inside each window. The shuffle increased text loss by 0.00580 nats at 1.7B. At 4B the change was −0.00013 with a 95% interval from −0.00450 to +0.00417. The larger model did not confirm the effect.

**Character models.** In a separate [16-character experiment](spheres.csv), grouping triples across positions let a single radius of 186 beat the shared step-20 grid on both TinyStories panels. Under a [27,000-byte limit](sphere-limit.csv) including table costs, the position-specific Cartesian grid led on the plays at 2.4987 bits per character versus 2.5018 for the size-constrained single sphere. The [earlier implementation](../thales-spheres/grids/) centers each signed 16-bit cache column and restores its offset in a 32-bit bias. A span over 65,535 triggers exact uncached execution. That limit applies to a particular cache representation.

## Smaller students and teacher reuse

* **Retaining channels.** Full-width 1.7B Q8 matched 31,225 of 32,768 parent choices, including all 6,105 positions where the parent assigned over 80% to one token. Only eight of 24 free-running 32-token continuations matched completely. The model scored 887/1,024 at 81.4 tokens/s. Full-width Q4 used 968 MB for 855 answers at 100.3 tokens/s. The task-trained 819 MB student gave 667 at 102.9 tokens/s.
* **Direct or staged cuts.** Halving only the 1.7B feed-forward width left a 1.192B-parameter model. A local circle constraint protected the calibration error but had worse full-model KL than the unrestricted residual correction (0.77272 versus 0.74105 in `circle50`). With training, a direct cut matched 65.65% of parent choices versus 65.44% for a staged cut through an intermediate width (`cascade`). Both scored 240/1,024 on science.
* **Training after narrowing.** Reducing the step size to one quarter for the 3.35B fit lowered parent KL from 0.19791 to 0.17361 before quantization. After Q4 conversion and comparable gain fitting it fell from 0.28467 to 0.26572. The refined result scored 775/1,024. The [text table](text.csv) separates `slow75` and `slowq` from the task-specific fits.
* **Transferring across sizes.** We started with an independently pretrained 596M model. [Four seeds](transfer.csv) of 4B supervision lowered average perplexity from 29.27 to 24.82 with the ordinary mean update. Fitting the sparse 30B Q4 teacher raised average agreement with that teacher from 59.44% to 63.56%. The selected export scored 746 science answers versus 757 for the original 596M model. A local projection constraint during training gave no general quality guarantee. In the table `cross` uses the 4B parent, `tutor` uses the sparse 30B Q4 reference, and `info` tests projection against two teachers.
* **Replaying fixed prefixes.** [Stored states and one readout](reusable-trace.csv) took 451,855,120 bytes, counting the shared `head_bytes` once. They reproduced all 10,268,442,624 checked scores from the sparse teacher. The stored states cover those prefixes only. The teacher is still needed for new prefixes.
* **Small control.** With [stories15M](tiny.csv), sharing nearly identical rows kept all 4,096 tested next-token choices and ran at 1.198× the original CPU rate. The probability distributions changed slightly. Removing feed-forward channels changed 982 choices.

## Can a second pass repair a decision?

The half-width 1.7B derivative chose A on 1,018 of the original 1,024 questions and got 240 correct. Scoring the answer words with a baseline adjustment raised that to 356. We accepted a first answer when its conditional probability reached 50% and its lead reached 20 percentage points. For the other 819 questions we rescored the options with three independently sampled explanations of up to 96 tokens each, without consulting the teacher.

**The three explanations reduced the score to 322.** They repaired 57 answers and spoiled 91. Precision among accepted answers went from 77/205 to 98/278. The earlier improvement on 256 questions did not repeat. Across the complete diagnostic run, 3,038 of 3,072 samples hit the length limit. [Policies](notes.csv) · [Paired changes](note-pairs.csv) · [Sampling cost](note-cost.csv)

Two alternatives worked better on the tested models.

1. [Train on the teacher's predictions for unlabeled science prompts](science-transfer.csv). On 512 new questions the selected 819 MB fit went from 105 to 338 correct. The 1.885 GB student went from 386 to 427. The validation choices were `full` and `question` respectively. Both worsened teacher KL on prose. A separate rule kept each update inside two balls, each spanning zero and one proposed update. This often shrank the step too far. The [384-question follow-up](update-length.csv) recovered much of the 1.7B loss by restoring step length. Reassigning the factors across blocks worked similarly.
2. [Rotate the options when either threshold fails](retry.csv). Align the four orders by answer identity and average the log scores. On 1,347 disjoint questions, 1,273 of them Easy, the task-trained 819 MB student improved from 977 to 1,022 correct forced answers. Weighted 4B Q4 improved from 1,285 to 1,298. Precision among accepted answers decreased slightly. Applying all four orders everywhere with exploratory 65% and 40-point cutoffs gave weighted Q4 1,239 correct among 1,255 accepted and 92 abstentions.

## Reading in two languages

We paired all 900 German and 900 English Belebele questions by source passage and question number. They share 488 passage groups. We used the most likely answer letter in a plain completion prompt, without examples or retries. In a separate text test, 256 passages per language contributed 64 next-token predictions each.

**Weighted Q4 came closer to the 4B parent on the held-out passages in both languages.** At the same weight-file size, its KL fell by 39.5% in German and 44.3% in English versus calibrated Q4. The reading scores differed by just two German answers and one English answer in favor of calibrated Q4.

| 4B family | German / 900 | English / 900 | German KL ↓ | English KL ↓ |
|---|---:|---:|---:|---:|
| Original BF16 | 775 | 803 | 0.00000 | 0.00000 |
| Calibrated Q4 | 734 | 787 | 0.14236 | 0.12179 |
| Weighted Q4 | 732 | 786 | 0.08609 | 0.06790 |
| Weighted three-bit feed-forward layers | 689 | 754 | 0.30536 | 0.22353 |
| Narrower Q4, smaller training steps | 603 | 683 | 0.78135 | 0.33716 |
| Cartesian | 585 | 673 | 0.97361 | 0.59809 |
| Two spheres | 575 | 660 | 0.93319 | 0.50525 |

**At 1.885 GB, retaining all feed-forward channels mattered more.** The full-width model with three-bit feed-forward weights answered 86 more German and 71 more English questions correctly than the refined 3.35B Q4 student. The models have equal tensor payloads and different fitting procedures. The paired reading differences were +9.56 percentage points in German (95% interval +6.31 to +12.85) and +7.89 in English (+4.88 to +10.75). The separate task-trained student narrowed those gaps to 28 and 14 answers.

Two spheres lowered KL relative to Cartesian in both languages. Top-token agreement decreased by 0.92 percentage points in German and increased by 1.24 in English. The sphere model answered ten fewer German and thirteen fewer English questions correctly. Both paired reading intervals included zero.

The [deployed 4B models](deployment.csv) use the original BF16 parent and all 151,936 logits for text comparisons. The [paired differences](deployment-pairs.csv) use 10,000 resamples of passage groups with weights held fixed. Here `reading` is question accuracy and `accuracy` is next-token accuracy. We reused the original question outcomes for the parent, calibrated Q4 and the refined narrower model. All four other checkpoints were fixed before this comparison.

**Transferring science behavior.** The 819 MB student chose A on all 900 German questions, with zero ties for the top score. Fitting the English teacher predictions reduced that count to 637. At the same weight size, German hits rose from 206 to 333 and English hits from 207 to 445. The full-width 968 MB model had 582 and 641 correct. The 1.885 GB task student improved from 635 to 661 in German and from 697 to 740 in English.

The [primary study](reading.csv) and [task follow-up](reading-extra.csv) use the sparse Q4 model as their text reference over 151,665 shared symbols. In these files `agreement` concerns the reading answers and `matches` concerns next-token choices. The [paired comparisons](reading-pairs.csv) group related questions by source. Three students trained to follow the sparse model moved closer to its probabilities in both languages while all six losses against the actual text got worse. The 596M export lost 27 correct English answers.

### Larger models on the same Mac

| MLX Community Qwen3 | Weights GB | German / 900 | English / 900 | First token, ms | Decode tokens/s |
|---|---:|---:|---:|---:|---:|
| 8B Q4 | 4.608 | 774 | 810 | 502 | 56.2 |
| 14B Q4 | 8.308 | **818** | **844** | 899 | 30.5 |
| 14B Q6 | 12.000 | — | — | 960 | 18.9 |
| 30B-A3B Q4 | 17.175 | 793 | 821 | 364 | **69.7** |

The 14B Q4 model answered the most reading questions correctly. The sparse 30B model decoded fastest on short prompts. It activates only part of its network per token and used more memory. Unlike the Base students these are separate pretrained and post-trained builds. The [Mac timing study](mac.csv) used three repeats per condition, 64 generated tokens and fresh or cached requests up to 8,192 input tokens. This table uses fresh 128-token prompts. Its decode rates exclude prefill. The 14B Q6 build was timed separately and omitted from reading. Swap activity is system-wide.

## Storage and execution

A compact file, a smaller active allocation and a faster response are separate outcomes. We measured them independently.

**Reversible storage.** The [conditional archive](archives.csv) reduced the complete weighted Q4 folder from 2,270,170,444 to 1,946,962,402 bytes, a **14.24%** saving. It restored every Q4 byte, including the scales. Conversion from BF16 to Q4 remains lossy. [Startup](loading.csv) took 5.55 seconds for the archive versus 0.52 seconds for ordinary loading, excluding the decoder build. [Loading one matrix at a time](stream.csv) cut the 4B calibrated reference's setup RSS by 40.2% versus a full buffer. Both loaders reconstruct full Q4 in working memory.

**Exact reuse at runtime.** [Sharing scale metadata and retaining exceptions](live.csv) reduced the calibrated 4B folder by 6.60%, with slower generation. For vocabulary reuse alone, [alternating the timing order](live-pairs.csv) gave a 1.005× ratio with a 95% interval of 0.992–1.027. The early speed gain did not hold up.

**M1 Max GPU.** Across [six Metal comparisons](metal.csv) every pair matched on all 116,686,848 checked BF16 logit bit patterns and 13,824 timed greedy token decisions in total. The comparison for each compact representation was its own expanded or ordinary Q4 version. Those checks say nothing about scores lost when fitting the smaller model.

| Two-sphere reader | Input tokens | Peak MLX GB | Process peak RSS GB | Overall tokens/s |
|---|---:|---:|---:|---:|
| Expand once | 12 | 2.306 | 1.644 | 54.29 |
| Read codes directly | 12 | 1.842 | 2.114 | 35.08 |
| Expand once | 128 | 2.343 | 1.644 | 53.24 |
| Read codes directly | 128 | 1.912 | 2.114 | 32.88 |

In this [matched scheduling control](metal-memory.csv) both implementations finish each feed-forward block before proceeding. The direct reader expands one projection temporarily during prompt processing and reads the signed triples inside the single-token multiplication. Each prompt length used six paired requests with 96 new tokens each. All 1,152 choices and 40,718,848 checked logits matched. Direct reading cut peak MLX allocation by **20.1%** and **18.4%**. The process high-water mark increased. The metrics overlap and cannot be added. For throughput, expanding at startup was faster.

**Prompt reuse.** In an [earlier context test](context.csv) of full-width 4B Q4 before gain calibration, the first token took 23.21 seconds for a fresh 8,192-token request and 0.21 seconds for a 32-token follow-up with the previous cache. The follow-up processed much less new text. Narrowing the feed-forward layers left the attention cache unchanged at 1,152 MiB for 8,192 tokens.

**ARM CPUs.** A [single-threaded reader](arm.csv) ran the same 1.7B-derived Q4 files with their original normalization gains on both machines. Narrowing from 6,144 to 4,608 feed-forward channels increased overall speed from 4.816 to 5.738 tokens/s on the M1 Max CPU and from 0.487 to 0.571 on Raspberry Pi 4. Each model made the same decisions on the two machines. Switching to the narrower model changed every one of the 24 complete continuations. These are separate from the task-trained models and the GPU timings.

## DeepSeek and Engram

The [pinned release](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) lists 510.30 GB across 48 weight shards. These tests read selected tensors and ranges. We did not build a standalone smaller DeepSeek model.

**An unsuccessful sign codec.** In a separate [Hadamard sign test](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7984428701) on 62,914,560 sampled FP4 weights, the 26-word table matched 10.138% of sign bytes. Random signs predict 10.156%. Modeling those matches added 489 bytes over the matched literal-sign codec. Selecting tables by prime class added 2,880 bytes. This tests sign coding on the sample. It does not settle the underlying mathematical proposal.

**Preserve the lookup rows exactly.** We sampled 1,024 new rows per head across 48 heads of DeepSeek-V4.1-Flash-1214. Two [independent files with 64-row groups](engram.csv) recovered all 12,976,128 source bytes in random access order from 10,241,574 bytes, including headers, indexes and both sets of frequency tables. That saves **21.07%** on the sample.

* [Extrapolating](engram-size.csv) the scale-conditioned codec to both complete banks gives **159.96 GB** from 202.76 GB. This is a storage estimate. It still exceeds the M1 Max's 32 GiB of unified memory.
* A [separate SSD layout](engram-ssd.csv) used packets of four rows inside 16 KiB pages. The median for a cold batch of 48 rows was 1.449 ms including decoding, versus 0.975 ms for original rows over 128 batches. These times do not measure random access to the denser 64-row format.
* The [lossy experiments](lookup-error.csv) used a different sample. At 88 bytes per record a one-bit dependency between triples reduced relative squared projection error from 3.891% to 3.678%. A radial split reached 3.638%. These errors concern a projection. They cannot establish final prediction accuracy. The layout is related to [trellis-coded quantization](https://arxiv.org/abs/2406.11235).
* In the [first feed-forward block](experts.csv), direct selection of 12 experts left 17.13% relative squared response error on prose and 20.12% on science text. Repeated selection gave 19.82% and 22.99%. A [shared correction](expert-repair.csv) fitted on both domains reduced science error from 18.74% to 12.43% versus a prose-only repair, at a cost of 0.87 percentage points on prose.
* A separate [three-token prefix](prefix.csv) reached all 40 blocks by reading the required weight ranges. All 13 paths chose the same last prediction, with probabilities from 61.95% to 99.20%. This checks the calculation on one input. Full-model throughput, perplexity and the feasibility of an accurate Mac-sized student remain open.

## Sources and licenses

Independent experiments by `ubiubi18`. The [project MIT license](../../LICENSE) applies to original project work. Upstream models, tokenizers, corpora and software retain their own terms. No provider has reviewed or endorsed these results. This release contains documentation and aggregate measurements only. The separate [0.6B conversion study](../qwen3-thales/) includes CPU runner source and measurements. Its model weights are outside this repository.

* The Qwen team released [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd), [1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1) and [4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539) under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The MLX Community conversions of [8B Q4](https://huggingface.co/mlx-community/Qwen3-8B-4bit/tree/545dc4251c05440727734bcd94334791f6ab0192), [14B Q4](https://huggingface.co/mlx-community/Qwen3-14B-4bit/tree/a4d9b2df59d2c150bef02fcbe0d91046b7ca33a4), [14B Q6](https://huggingface.co/mlx-community/Qwen3-14B-6bit/tree/4dfa4204be611f9779647ca0f218bd1568cde77e) and [30B-A3B Q4](https://huggingface.co/mlx-community/Qwen3-30B-A3B-4bit/tree/d388dead1515f5e085ef7a0431dd8fadf0886c57) also use Apache 2.0.
* [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) and its [Engram reference](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/engram.py) are from DeepSeek, © 2023 DeepSeek, [MIT](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/LICENSE). Our local GPU readers draw on [Apple MLX 0.33.0](https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/kernels/quantized.h), © 2023–2024 Apple Inc., [MIT](https://github.com/ml-explore/mlx/blob/v0.33.0/LICENSE).
* [WikiText-2 raw](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) by Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher derives from Wikipedia contributors. Its [dataset card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) lists CC BY-SA 3.0 and GFDL and mentions CC BY-SA 4.0 in the description. Consult the source terms before reusing text.
* [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453) by Peter Clark and colleagues and [Belebele](https://huggingface.co/datasets/facebook/belebele/tree/c8e56b6fb6e58e7000e648ffb8828375ac7c059b) by Bandarkar et al. use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). We formatted questions locally and report aggregate scores.
* Andrej Karpathy's [TinyLlamas](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add) lists MIT. See the [earlier notices](../stories15m/NOTICE.md) for the reference code and separate Llama 2 tokenizer terms. [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) by Ronen Eldan and Yuanzhi Li uses [CDLA-Sharing-1.0](https://cdla.dev/sharing-1-0/). Character tests also used Karpathy's [Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt) and William Shakespeare's [Sonnets](https://www.gutenberg.org/ebooks/1041) from [Project Gutenberg](https://www.gutenberg.org/policy/license.html).
