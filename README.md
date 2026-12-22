# Thales Atlas Compiler

> **AI-assisted research · No guarantees**
>
> We use AI tools to help write code, design experiments and interpret results. Mistakes can slip through at any stage. We cannot guarantee correctness, performance or reproducibility. Review the code and verify the results on your own hardware before relying on them.

**Can we shrink a model and reuse the math it needs to make predictions?**

Thales Atlas Compiler tests ways to store neural network weights compactly and share calculations across predictions.

- **[Thales points](#the-thales-circle)** mark directions on a circle. In our [tiny poetry model](reproduce/poem/), three rhyming words share one direction. For the same input, one sum gives all three scores by scaling.
- **[The Thales globe](GUIDE.md#13-six-spheres)** turns a box corner into three weights. In a tiny model trained for this layout, one byte selects a corner. The six-sphere archive saved **76.5% on disk** and restored the trained integer model exactly.

**The tradeoff.** Looking up a result can take longer than calculating it. In our character model, a simple grid ran just as fast as the spheres and predicted better.

[![License MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE) ·
[Most spectacular](#five-most-spectacular-findings) · [Most useful](#five-most-useful-findings) ·
[Two ideas in plain words](#two-ideas-in-plain-words) · [More findings](#more-findings) ·
[Reproduce](reproduce/) · [Illustrated guide](GUIDE.md) · [Qwen3 model and CPU runner on Hugging Face](https://huggingface.co/Ubiubi18/Qwen3-0.6B-Base-Thales-Q4)

The [latest weight-transfer results](#weight-transfer-and-local-inference) compare
what survives compression, how fast it runs and which answers change.

## Five most spectacular findings

1. **[A 25,885-byte file rebuilt a 110,203-byte model.](reproduce/thales-spheres/)**
   The six-sphere archive saved **76.5% on disk** and restored every integer weight.
   Across eight M1 Max runs, the compact runner generated **1.73×** as many characters
   per second as the expanded runner with the same cache. A Cartesian grid was just
   as fast and predicted better.

   <details>
   <summary>Where do shared calculations and six spheres help? (GIF)</summary>

   <img src="assets/findings/six-spheres.gif" width="540" alt="Thales’ circle becomes a sphere. One shared sum gives 28, 56 and 84. A byte selects three weights on a sphere. The archive restores all 110,203 bytes of the integer model.">

   </details>

2. **[Qwen3-8B switched adapters about 102× faster.](reproduce/pte-switch/live/)**
   Preparing the adapters ahead of time cut three switches from **99.43 to 0.98 ms**
   on an ARM64 Linux VM. All 24 requests matched their reference tokens and scores.
   Generating the text still took almost the entire **117-second** cycle.

   <details>
   <summary>Why did a 102× faster switch barely change the wait? (GIF)</summary>

   <img src="assets/findings/adapter-switching.gif" width="540" alt="Preparing three adapter views in advance cuts switching to under one millisecond. Both complete cycles still take about 117 seconds.">

   </details>

3. **[Four-bit weights averaged less than four bits even with scales.](reproduce/#fp4-block-packets)**
   On 18 DeepSeek expert matrices, storage fell from **4.250 to 3.723 bits per weight**
   on average. All 212,336,640 codes and 6,635,520 scales came back exactly.
   Forty held-out slices averaged 3.732 bits. This measures storage only.

   <details>
   <summary>How can four bits take less space? (GIF)</summary>

   <img src="assets/findings/four-bit-storage.gif" width="540" alt="Short codes for common patterns reduce average storage to 3.723 bits per weight including scales. Every weight and scale is restored.">

   </details>

4. **[Less accurate weights produced more accurate scores.](reproduce/ba-bc/bb/#follow-up--the-shared-vocabulary)**
   In Qwen3-0.6B’s vocabulary table, a rounding change increased squared weight
   error by **26%** and cut squared output error on held-out inputs by **83%**.
   The errors can cancel when the model adds up the contributions.

   <details>
   <summary>How can a bigger rounding mistake help? (GIF)</summary>

   <img src="assets/findings/error-cancellation.gif" width="540" alt="Rounding 2.4 and 3.4 to 2 and 4 gives a closer sum. In a Qwen3 table, squared score error fell by 83% even though squared weight error rose.">

   </details>

5. **[An 8 KiB index replaced a 1.20 MB table.](reproduce/av-az/ay/#second-panel--reuse-the-input-table-directly)**
   A small draft model reused its input table to suggest tokens. The larger model
   checked several guesses at once. On 16 TinyStories prompts, the Pi 4 went from
   **5.99 to 10.78 tokens/s** with all 512 tokens unchanged. Keeping the separate
   table gave 10.90 tokens/s.

   <details>
   <summary>How can two AIs finish a story faster? (GIF)</summary>

   <img src="assets/findings/story-draft.gif" width="540" alt="A small model suggests the next pieces of a fox story. The larger one checks them together. An 8 KiB index lets the draft reuse its own table.">

   </details>

## Five most useful findings

1. **[Improve four-bit predictions without making the files bigger.](reproduce/bd-be/bd/)**
   Better rounding of internal weights and the shared vocabulary helped at all
   three Qwen3 Base sizes. WikiText-2 perplexity fell from **34.25 to 32.16**
   at [0.6B](reproduce/ba-bc/bb/), **24.20 to 22.82** at 1.7B and **18.11 to 17.21**
   at 4B. Lower perplexity means better next-token predictions on average.

   <details>
   <summary>Why did Qwen3 give Mia’s cat a foot? (GIF)</summary>

   <img src="assets/findings/better-rounding.gif" width="540" alt="A counting game shows why rounding weights together can give a better total. In the Qwen3 example, the top guess changes from foot to tail. Both four-bit files use 337,236,640 bytes.">

   </details>

2. **[Reserve memory for the request at hand.](reproduce/arm-atlas/AU.md#short-requests-and-memory)**
   For eight short prompts, starting with 256 token positions instead of 4,096 cut
   peak Qwen3-0.6B worker memory from **848 to 427 MiB** on the Pi 4 and **957 to
   536 MiB** on the M1 Max. All answers matched. A long request can grow the buffer
   for the rest of the session.

   <details>
   <summary>How much room does a short chat need? (GIF)</summary>

   <img src="assets/findings/short-requests.gif" width="540" alt="The AI starts with space for 256 tokens and grows when needed. Eight short prompts used 427 MiB of peak worker memory on the Pi 4, down from 848 MiB. All answers matched.">

   </details>

3. **[Unpack weights once for several requests.](reproduce/arm-atlas/AU.md#full-model-with-a-fixed-4096-position-context)**
   Compared with stock llama.cpp on the same Qwen3-0.6B file, our CPU runner
   increased total decode throughput by **68.8%** across four requests on the Pi 4
   and **67.6%** across eight on the M1 Max. These gains include faster CPU kernels.

   <details>
   <summary>How can four requests share the same weights? (GIF)</summary>

   <img src="assets/findings/batching.gif" width="540" alt="Four requests reuse a row of weights while keeping separate scores. Together with faster CPU code, this raised total decoding throughput by 68.8% on the Pi 4.">

   </details>

4. **[Train the model to share weights when RAM is tight.](reproduce/thales-spheres/ram/)**
   On the M1 Max, retraining a character model cut its cached model data by
   **37.0%** and raised sampled throughput by **7.8%**. Accuracy went from 49.118%
   to 49.112%, yet the top choice changed 21.7% of the time. Packing the original
   table preserved every prediction and saved **22.9%** of model RAM at a **3.3%**
   throughput cost.

   <details>
   <summary>How can two letters share a weight? (GIF)</summary>

   <img src="assets/findings/weight-sharing.gif" width="540" alt="Adding two inputs before using a shared weight saves a multiplication. Training for reuse and packing tables cut model memory by 37% while changing about one in five top guesses.">

   </details>

5. **[Reuse the opening of related prompts.](reproduce/arm-atlas/AU2.md#consecutive-prompts)**
   For three short questions with the same opening, enabling prefix reuse in
   Qwen3-0.6B cut the whole session from **7.55 to 5.08 seconds** on the Pi 4 and
   **559 to 399 ms** on the M1 Max. Unrelated prompts skipped no work.

   <details>
   <summary>How can the AI read one library story just once? (GIF)</summary>

   <img src="assets/findings/prefix-reuse.gif" width="540" alt="Three prompts about a library start the same way. Using the saved opening avoids processing 40 of 70 input tokens again. The Pi 4 session fell from 7.55 to 5.08 seconds.">

   </details>

## Two ideas in plain words

### The Thales circle

Picture a clock. Draw a line from 9 to 12, then from 12 to 3. The bend at 12
makes a square corner. Move the bend to 1, 2 or any other spot on the rim
between 9 and 3. It’s still a square corner. That’s Thales’ rule.

We use the clock like a dial. A pair of numbers becomes an arrow. A dot
on the rim tells us which way it points. We also remember how long it is.
If three arrows point the same way, the computer can do one sum and
stretch the answer three different amounts. All three must use the same
inputs. If the inputs change, we need a fresh sum.

[Follow a six-word model as it finishes a poem](GUIDE.md#02-finish-the-poem) · [Training poems and code](reproduce/poem/)

<details>
<summary>Watch one shared sum help three words compete (GIF)</summary>

<img src="assets/guide/02-poem.gif" width="540" alt="A tiny model scores sight, night and light from the same first line. The words say good lift night from 20 points to 45.">

</details>

<details>
<summary>See one calculation give three answers</summary>

In the fixed atlas, one byte holds a direction and a length for a pair of
weights. Rounding to the available arrows can change the original weights.
In this example, the shared calculation gives 3. The three lengths turn it
into 39, 15 and 30. The [adaptive atlas](reproduce/#adaptive-atlas) learns
a 1 KiB table per matrix.

![Three arrows share the direction of (12, 5). Multiplying 3 by their lengths of 13, 5 and 10 gives 39, 15 and 30.](thales.svg)

</details>

### Resonance

You know how a swing goes higher when you push at just the right moment?
That’s resonance. We wondered if numbers from a model have a beat we
could follow, too.

Imagine we both know a clapping game. Two claps, four claps, two claps.
We expect four next. If you clap five, just tell me **“one more.”** I can
work out the exact number.

In [our experiment](reproduce/arm-atlas/RESONANCE.md), the sender and receiver
used the same guessing rule. Following the beat won on a matching artificial
tone. On the model’s outputs, copying an earlier number and sending the
correction saved more space.

## More findings

New work starts here. The lists above change only when a new result is more
surprising or more useful than one it would replace.

### Weight transfer and local inference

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
* **Geometry.** At 1,765,753,718 bytes per folder, two spheres beat a
  Cartesian grid on English perplexity, 23.29 versus 25.74. Both trailed
  calibrated Q4. Neither grid had a clear advantage on reading questions.
  Using time order to select channels helped at 1.7B. The effect did not
  repeat at 4B.
* **Execution.** Reading sphere codes directly on Metal saved 20.1% of peak
  MLX allocation on short prompts. Process memory rose and throughput fell.
  A separate lossless archive saved 14.2% of the weighted Q4 folder and
  restored every byte.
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
The student weights remain private.

### Qwen3-0.6B on a small computer

[Download the public Thales Q4 model and CPU runner](https://huggingface.co/Ubiubi18/Qwen3-0.6B-Base-Thales-Q4)

[CPU runner source](reproduce/qwen3-thales/) · [Benchmark](reproduce/qwen3-thales/BENCHMARK.md) · [Try public MLX checkpoints](reproduce/qwen3-thales/DIRECTIONS.md)

We combined rotations, joint rounding and vocabulary sharing. Our modified
Qwen3-0.6B-Base weight file is **12.4% smaller** than our plain four-bit
conversion. It got **521 more next tokens right out of 32,768** on WikiText-2
and 256 more out of 16,384 on a fresh panel. An evenly spaced rotation model
tied the first score. The original higher-precision model still scored higher.

Across four short conversations the M1 Max CPU measured **5.7% higher
throughput** in a 12-pair repeat, after an initial +8.2%. A separate
12-pair run on the downloaded release measured +4.8%. The GPU result was
−3.3%. The faster CPU path uses direct math. Reusing directions explicitly
was slower on both our file and three third-party four-bit checkpoints.

On a [public MLX Base file](reproduce/qwen3-thales/DIRECTIONS.md), the direct
CPU runner produced 15.64 tokens/s versus 4.89 for MLX-LM on the CPU with
FP32 arithmetic. All 96 tokens matched. The GPU was much faster at
390.73 tokens/s. This separate software comparison uses unchanged public
weights.

<details>
<summary>See the Qwen3 result and how direction reuse works (GIF)</summary>

<img src="assets/guide/01-thales-circle.gif" width="540" alt="We cut about 41 MB from Qwen3. The video explains the three changes and shows a separate example of using a shared direction for three scores.">

[Watch the lookup comparison](GUIDE.md#12-qwen3) · [Check the numbers](reproduce/qwen3-thales/)

</details>

### Qwen3-8B page adapters

<details>
<summary>Live adapter switching and the Pi 4 gate benchmark</summary>

[**Live generation patch and benchmark**](reproduce/pte-switch/live/) · On an ARM64 Linux VM, three adapter switches per cycle fell from **99.43 to 0.98 ms** with identical tokens and logits. Full-cycle time including generation was 116.82 s versus 117.28 s.

[**Raspberry Pi 4 gate benchmark**](reproduce/pte-switch/) · Pre-mapped views cut the median
base → SQL → math → base cycle from **2.664 s to 0.860 s (3.10×)** including three
passes through eight gate matrices. All 6,193,152 timed outputs matched the reference
bit for bit. This measures a gate workload with synthetic inputs.

</details>

### ARM inference and projection reuse

<details>
<summary>Thales spheres, Cartesian grids, memory, CPU and GPU results, and FPGA simulations</summary>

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
A small character model recovered 110,203 integer model bytes from a
25,885-byte archive. On the M1 Max, sampled generation was **1.73×**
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
and **1.6% on the Pi 4**. For three short requests sharing a prefix, the opt-in reuse mode
reduced median session time from 7.51 to 5.08 seconds on the Pi and 614 to 399 ms on the Mac.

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

### Qwen3 on Raspberry Pi 4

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

### DeepSeek V4.1 Flash 1214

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

### TinyStories on Apple M1 Max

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

#### Hybrid Q8 and Q4 with a shared vocabulary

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

## License

The [MIT License](LICENSE) covers original contributions by `ubiubi18`,
including any rights held in `weights.npz`. Third-party code, models and
datasets retain their own terms. See the notices in each experiment directory.

The [weight-transfer study](reproduce/weight-transfer/#sources-and-licenses)
provides measurements and attribution. Model weights and evaluation text are excluded.

The modified [Qwen3 checkpoint](https://huggingface.co/Ubiubi18/Qwen3-0.6B-Base-Thales-Q4)
and original tokenizer retain the
[Apache License 2.0](reproduce/qwen3-thales/LICENSE-QWEN). See the
[conversion notice and attribution](reproduce/qwen3-thales/NOTICE).

The classifiers use scikit-learn’s `load_digits` subset of
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49),
by E. Alpaydin and C. Kaynak, UCI (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
