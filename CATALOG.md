# Experiment catalog

[Current findings](README.md) · [Evidence review](EVIDENCE.md) · [Methods and limitations](reproduce/) · [Claim archive](CLAIMS.md) · [Illustrated guide](GUIDE.md)

These are separate studies. Each link gives the relevant baseline. The measured rates cannot be combined across different checkpoints, hardware, precision or workloads.

[4B and transfer](#weight-transfer-and-local-inference) · [0.6B](#qwen3-06b-on-a-small-computer) · [8B](#qwen3-8b-page-adapters) · [ARM](#arm-inference-and-projection-reuse) · [Pi 4](#qwen3-on-raspberry-pi-4) · [DeepSeek](#deepseek-v41-flash-1214) · [TinyStories](#tinystories-on-apple-m1-max)

## Weight transfer and local inference

**For Qwen3-4B-Base, keeping all the channels and fitting the four-bit weights
preserved more of the parent's predictions than narrowing the network.**
We fitted each group's scale and offset, giving more weight to inputs with
larger activations, then recalibrated the normalization gains. Compared with
calibrated Q4, the weighted fit cut divergence from the original model by
**29.7%** at the same weight-file size and nearly identical speed.

| 4B experiment on M1 Max | Weight GB | Teacher match | Science / 1,024 | Tokens/s |
|---|---:|---:|---:|---:|
| Original BF16 | 8.045 | 100% | 955 | 31.30 |
| Calibrated Q4 | 2.263 | 84.48% | 947 | 73.49 |
| **Weighted Q4** | **2.263** | **85.96%** | **949** | **73.74** |
| Weighted three-bit feed-forward layers | 1.885 | 75.74% | 918 | 68.59 |
| Narrower 3.35B Q4 | 1.885 | 75.33% | 766 | 73.34 |

Teacher match counts how often the model picked the same next token as the
BF16 parent. On 32,768 held-out English positions, weighted Q4 matched the
parent 484 more times than calibrated Q4 and predicted 11 fewer actual
tokens correctly. The 949 versus 947 science scores are too close to call.
Against BF16, weighted Q4 used **71.9% fewer weight bytes** and ran **2.36×**
as fast. Timing includes processing a 12-token prompt and generating 32
tokens after warm-up.

* **Reading.** Weighted Q4 reduced divergence from the parent by 39.5% on
  German passages and 44.3% on English passages. It answered 732 and 786
  questions correctly out of 900 per language, versus 734 and 787 for
  calibrated Q4. At 1.885 GB, the full-width model answered 86 more German
  and 71 more English questions correctly than the refined 3.35B Q4 model.
* **Geometry.** The [original grid and two spheres](reproduce/weight-transfer/#when-the-fitting-method-changed-the-winner)
  each won two of four related fits. [Matching the gain fit](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7965229146)
  brought the grid to 25.47 perplexity vs 23.29 for the shells and 21.04
  for free odd triples. Lower is better. On [48 separate articles](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7992565053),
  giving the same 30 directions independent lengths improved predictions.
  Neither compact layout in the original comparison clearly led on reading.
* **At about 1.759 GB on disk.** The [free table and scalar control](https://github.com/ubiubi18/thales-atlas-compiler/issues/7#issuecomment-7984425309)
  scored 225 and 201 on the same 256 additional science questions. The
  scalar reader used less physical memory. Each won four of eight timing
  rounds at each stream count. These reports give aggregate results.
* **[Shared KV cache](reproduce/shared-kv/).** The integer reader stored a common
  prefix once per batch. At 16 × 512 with four output IDs per stream, sharing
  256 input tokens reduced the median request from 47.049 to 26.428 seconds.
  The checked logits and IDs matched. The release includes the Metal kernels
  and a model-free attention benchmark.
* **Execution.** Reading sphere codes directly on Metal cut peak MLX
  allocation from 2.306 to 1.842 GB on short prompts. Peak process RSS went
  from 1.644 to 2.114 GB and throughput fell from 54.29 to 35.08 tokens/s.
  A separate lossless archive saved 14.2% of the weighted Q4 folder and
  restored every byte of that Q4 conversion.
* **Transfer.** An 819 MB student started by choosing A on all 900 German
  reading questions. Training on the teacher's English science predictions
  lifted its German score from 206 to 333 and its English score from 207 to
  445, with unchanged weight size. The 968 MB full-width Q4 scored 582 and 641.
* **Retries.** On a separate set of 1,347 mostly easy science questions,
  rotating the choices on uncertain answers gave weighted Q4 13 more correct
  answers. On the student with half the 1.7B parent's feed-forward width,
  scoring the answer words alone gave 356/1,024. Adding three independently
  generated explanations reduced that to 322.
* **Local model choice.** On the same reading test, Qwen3-14B Q4 scored
  818/900 in German and 844/900 in English, ahead of the sparse 30B Q4
  model's 793 and 821. The sparse model generated faster on the Mac.

[Study and measurement tables](reproduce/weight-transfer/) ·
[German and English results](reproduce/weight-transfer/#reading-in-two-languages) ·
[Storage and execution](reproduce/weight-transfer/#storage-and-execution) ·
[When retries helped](reproduce/weight-transfer/#can-a-second-pass-repair-a-decision)

[Thales Runner](https://github.com/ubiubi18/thales-runner) is the separate
inference project. The 4B numbers above come from our research implementations.
The released measurements exclude the student weights.

## Qwen3-0.6B on a small computer

This repository contains the CPU runner and benchmark results. Repeating the custom-model runs requires separate access to the weights. The ordinary MLX checkpoints have a separate comparison.

[CPU runner source](reproduce/qwen3-thales/) · [Benchmark](reproduce/qwen3-thales/BENCHMARK.md) · [Try public MLX checkpoints](reproduce/qwen3-thales/DIRECTIONS.md)

The custom conversion combines pair rotations, joint rounding and a shared
vocabulary representation. Its weight file used 293,966,496 bytes, down from
335,450,600 for our plain Q4 conversion. The model is lossy.

| Panel | Difference from plain Q4 |
|---|---:|
| Original English WikiText-2 targets | +521 / 32,768 |
| Fresh positions in the same English corpus | +256 / 16,384 |
| German confirmation | −56 / 8,192 |

On the first panel, a better-rounded Q4 control narrowed the lead to 118.
Evenly spaced rotations tied the 12,826 hits, and BF16 got 422 more right.
These controls have different vocabulary layouts. No experiment here isolates
a unique advantage from Thales angles.

The M1 Max CPU measured +5.7% throughput in a 12-pair repeat and +4.8% in
another 12 pairs with the downloaded release. Both used four short
conversations and direct arithmetic. The GPU measured −3.3%. On that
custom file a separate four-pair [lookup test](reproduce/qwen3-thales/DIRECTIONS.md)
reached 2.32 tokens/s against 16.31 with direct math.

On an unchanged public Base checkpoint the direct CPU runner produced
15.64 tokens/s versus 4.89 for MLX-LM on CPU with FP32 arithmetic. All 96
tokens matched. MLX-LM on the GPU reached 390.73 tokens/s. This separate
software comparison used the public weights throughout.
[See the lookup animation](GUIDE.md#12-qwen3) · [Why we retired the combined headline](CLAIMS.md#the-qwen3-headline)

## Qwen3-8B page adapters

<details>
<summary>Live adapter switching and the Pi 4 gate benchmark</summary>

[**Live generation patch and benchmark**](reproduce/pte-switch/live/) · On an ARM64 Linux VM, three adapter switches per cycle fell from **99.43 to 0.98 ms** with identical tokens and logits. Full-cycle time including generation was 116.82 s versus 117.28 s.

[**Raspberry Pi 4 gate benchmark**](reproduce/pte-switch/) · Pre-mapped views cut the median
base → SQL → math → base cycle from **2.664 s to 0.860 s (3.10×)** including three
passes through eight gate matrices. All 6,193,152 timed outputs matched the reference
bit for bit. This measures a gate workload with synthetic inputs.

</details>

## ARM inference and projection reuse

<details>
<summary>Thales spheres, Cartesian grids, memory, CPU and GPU results, and FPGA simulations</summary>

[**Fixed and adaptive directions**](reproduce/#adaptive-atlas) · The [fixed table example](thales.svg)
shows how the same projection can give three outputs. Rounding a weight
pair to the table can change it. The adaptive version shares one 1 KiB table
per training fold and fits one scale per test matrix.

[**Less RAM for a character model**](reproduce/thales-spheres/ram/) ·
On an M1 Max, retraining with shared weights cut the cached model from
103,504 to **65,204 bytes** and made sampled generation **7.8% faster**.
Mean accuracy went from 49.118% to 49.112%, with different predictions.
Keeping the original weights and predictions took **79,774 bytes** and
cost 3.3% in throughput. Both layouts recovered their own integer weights
byte for byte. [Check the measurements](reproduce/thales-spheres/ram/#check-the-measurements).

[**One and two spheres versus Cartesian grids**](reproduce/thales-spheres/grids/) ·
Two shared spheres beat the original grid on six of eight seeds and the
tuned grid on two. Centering the lookup values kept 14 more models on the
fast path without increasing the 16-bit cache or changing predictions.

[**Six Thales spheres · one byte per recent weight triple**](reproduce/thales-spheres/) ·
The decoder recovered 110,203 bytes of one trained integer character model from a
25,885-byte archive. Across eight rebalanced checkpoints on the M1 Max, sampled generation was **1.73×**
as fast as the expanded network with the same cache. An ordinary grid
was just as fast and predicted better in all eight paired runs.

[**BD–BE · Qwen3-1.7B-Base and Qwen3-4B-Base**](reproduce/bd-be/) ·
Correcting the four-bit codes for the body and shared vocabulary lowered
perplexity from **24.20 to 22.82** at 1.7B and **18.11 to 17.21** at 4B
at unchanged file sizes. The [generation study](reproduce/bd-be/be/) measures
when a small draft helps on the Pi 4 and M1 Max, including the cost of paging.

[**BA–BC · Learning projections, rounding Q4 and verifying guesses**](reproduce/ba-bc/) ·
On a new Qwen3-0.6B-Base panel, correcting errors across channels lowered perplexity
from **34.25 to 32.16** at the same model size. The [compact speculative decoder](reproduce/ba-bc/bc/)
adds a 939,028-byte predictor and an 8 KiB index. On 20 prompts, verified throughput rose
**14.6% on the Pi 4** and **11.1% on the M1 Max CPU**. Asynchronous greedy led on Metal.

[**AV–AZ · Pi 4 and M1 Max**](reproduce/av-az/) · A small speculative draft reused its input
table through an 8 KiB index. On the Pi 4, verified greedy generation rose from **5.99 to
10.78 tokens/s** on the second TinyStories panel. The series also covers an ARM arithmetic
correction, calibrated polar codes, a full Qwen3 conversion and lossless expert loading.

[**Pi 4 and M1 Max experiments**](reproduce/arm-atlas/) · Four simultaneous Qwen3-0.6B-Base completions
improved paired aggregate decode throughput by **22.8% on the Pi and 27.6% on the Mac** over
matched stock CPU runs. Sharing decoded weights was one contributor. The study also tests
direction-constrained training, stronger Q4 controls and simulated FPGA designs.
[Run one to eight prompts locally](reproduce/arm-atlas/LOCAL.md) · [Simulated FPGA transfers and measured CPU costs](reproduce/arm-atlas/FEEDBACK.md)

[**Qwen3 cache worker**](reproduce/arm-atlas/AU.md) · Reusing vocabulary weights improved paired
decode throughput over the previous shared runner by **23.5% on the Pi 4 at four requests**
and **23.9% on the M1 Max at eight**. Both used the same quantized file and matched all checked logits.
[Metal on small byte models](reproduce/arm-atlas/AR.md) reduced parameter buffers by 35.56%.
A tuned dense GPU path still generated faster.

[**Qwen3 cache worker follow-up**](reproduce/arm-atlas/AU2.md) · With eight independent prompts
and two CPU threads, AU2 improved paired decode throughput over AU by **19.7% on the M1 Max**
and **1.6% on the Pi 4**. For three short requests, enabling reuse in AU2
reduced median time from 7.55 to 5.08 seconds on the Pi and 559 to 399 ms on the Mac.
The earlier AU worker took 7.51 seconds and 614 ms respectively.

[**Pi 4 tuning**](reproduce/arm-atlas/AU2-A72.md) · In a separate test with eight equal-length
requests, the optional Cortex-A72 build improved paired decode throughput over AU by **10.6% at
two threads** and **14.6% at three**. The three-thread median was **15.83 aggregate tokens/s**.

[**Atlas4 vs Q3 at 67,996 bytes**](reproduce/arm-atlas/AS2.md) · In the two-layer byte model,
Atlas4 generated **16.9% faster on the Pi 4 and 24.1% faster on the M1 Max** in paired trials.
Both used 68,608 bytes of active parameters. Next-byte accuracy rose from **47.67% to 48.77%**
over five matched seeds. The [plain four-bit control](reproduce/arm-atlas/results/as2-output.csv)
was faster still and reached 48.76%. Most of the quality gain came from reallocating bits.

[**Learned projection sharing**](reproduce/arm-atlas/AS.md) · At an equal 67,996-byte budget,
learned projections beat fixed Thales directions on all five training seeds.
Ordinary three-bit rows predicted better on all five. The separate lossless Qwen3
experiment saved less than 1% of the model's size in equivalent bytes and slowed decoding.

[**ULX3S return packing**](reproduce/arm-atlas/PACKED.md) · In a separate byte model,
lossless packing reduced simulated serial time from **41.66 to 35.97 ms per position**.
[Three test samples](reproduce/arm-atlas/RESONANCE.md) compare simple predictors and oscillators.
Physical board timing is pending.

</details>

## Qwen3 on Raspberry Pi 4

<details>
<summary>File sizes, speed and prediction quality for Qwen3-0.6B</summary>

[**Compact 349.79 MB benchmark**](reproduce/qwen-pi/compact/) · On the same Qwen3-0.6B-Base file,
our ARM kernels increased median decode speed from **5.94 to 6.78 tokens/s (+14.16%)** over stock llama.cpp.
All 4,861,952 checked logits matched. WikiText-2 perplexity was 14.6267, above the 14.50 target.
The comparison below used a separate timing run.

[**Benchmarks, code and reproduction**](reproduce/qwen-pi/) · Qwen3-0.6B-Base, two CPU threads, matched runners.

| Model | GGUF MB | Decode tok/s | First token ms | WikiText-2 perplexity ↓ |
| --- | ---: | ---: | ---: | ---: |
| Arm Q4_K_M | 434.38 | 5.61 | **861** | **14.225** |
| Fixed mix | **378.03** | 6.59 | 913 | 14.788 |
| Adaptive mix | 378.77 | **6.82** | 893 | 14.378 |

The adaptive file was 12.8% smaller and decoded 21.5% faster than Arm’s file in six warm runs per model.
Arm delivered the first token sooner. We evaluated precision allocation and NEON kernels separately from
the arithmetic experiment, where Thales and Cartesian coordinates selected identical swaps.

</details>

## DeepSeek V4.1 Flash 1214

On the M1 Max we [tested a separate lossless Engram archive](reproduce/weight-transfer/#deepseek-and-engram).
It saved **21.07%** across 49,152 rows from all 48 heads, including the indexes
and tables. All 12,976,128 source bytes came back. A first-block test also
favored selecting twelve experts directly over repeated cuts. One short
prefix reached all 40 blocks. The full model's speed and accuracy remain open.

<details>
<summary>Expert weights, FP4 calculations and lossless storage</summary>

| CPU benchmark | Measured result |
| --- | --- |
| [Fused MXFP4 scales](reproduce/fused.md) | Six experts, simulated FP8 inputs. **5.05% smaller weight payload**. Median CPU time 5.823 → 5.703 ms vs interleaved native scales. Bit-identical outputs in 384 pairs. |
| [MXFP4 projections](reproduce/#matrix-specific-tables) | Two nine-matrix samples. Per-matrix tables matched 99.02% and 98.28% of pairs. With corrections, all decoded weights matched at 1.28× and 1.20× shared-atlas throughput. |
| [MXFP4 storage](reproduce/#fp4-block-packets) | 4.250 → **3.723 bits/weight** on 18 full matrices, 3.732 on 40 held-out slices. All codes and scales recovered exactly. |
| [Engram storage](reproduce/#lossless-storage) | 393,216 FP8 rows, byte-exact random access. 103.81 → 84.81 MB (−18.30%). |

[22-point FP4 atlas](reproduce/difference.md) · 128 → 22 projections.
Exact on tested FP8 inputs. Six experts took 17.2% longer than mirrored lookup on Xeon.

**Research only.** Single-thread tests with simulated activations. Table above uses EPYC.
Fused scales won 262/384 expert trials. Native scales were faster for INT8 VNNI.
INT16 VNNI beat the corrected atlas. Engram decoding was slower than raw copies.
The [separate Apple Silicon storage test](reproduce/weight-transfer/engram-ssd.csv)
measured SSD reads and decoding on small batches of rows.

</details>

## TinyStories on Apple M1 Max

<details>
<summary>Shared vocabulary tables, hybrid models and prediction quality</summary>

[**stories15M benchmark and reproduction**](reproduce/stories15m/) · 32 stories, 2,048 next-token predictions, five timed passes.
In this first benchmark only the tied vocabulary changes. The six transformer layers stay in FP32.

| Table method | Model MB | Tokens/s | vs FP32 | Top-1 accuracy | Perplexity ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 60.82 | 707 | 1.00× | 74.02% | 3.0266 |
| Row-wise Q8 | 33.30 | 1,193 | 1.69× | 73.93% | 3.0295 |
| Shared rows + Q8 | 28.41 | 1,346 | 1.90× | 73.93% | 3.0295 |
| 12-bit anchor | 25.21 | 1,498 | 2.12× | 73.49% | 3.2035 |
| Two 12+8+4-bit groups | 25.50 | 1,400 | 1.98× | 73.54% | 3.1790 |

**Shared rows + Q8** cut model storage by 14.66% and raised throughput by 12.81% over row-wise Q8.
Both chose the same token at every tested position. The six-field variant gained one correct
prediction over the smaller, faster 12-bit control. This comparison does not establish a
benefit from the circle geometry. [Method, limitations and third-party terms](reproduce/stories15m/README.md).

### Hybrid Q8 and Q4 with a shared vocabulary

[**Hybrid benchmarks and local build**](reproduce/hybrid/) · [**Optimization and controls**](reproduce/hybrid/reuse.md)

These models also quantize the 42 inner matrices. Sizes include the tokenizer.
The speed comparison below uses one CPU thread and the same 2,048 positions
in five shuffled rounds. The final path selects a token directly from the
shared rows.

| Model | File size before → after | Standard → greedy tokens/s | Correct / 4,096 additional predictions |
| --- | ---: | ---: | ---: |
| A · Q8 body | 11.52 → **9.36 MB** | 3,664 → **4,536** | 3,196 |
| B · Q4 body | 8.53 → **6.38 MB** | 3,807 → **4,681** | 3,126 |

All tested logits matched each model’s quantized predecessor bit for bit.
Most of the speedup came from token selection. With the same SIMD maximum
and full logits, sharing additional dot products gained 1.71% and 0.78%.
The Cartesian grid beat both fixed and learned circle directions in speed
and perplexity. In this hybrid study, larger checkpoints were evaluated for vocabulary storage only.
[Third-party terms and attribution](reproduce/hybrid/licenses/NOTICE.md).

</details>
