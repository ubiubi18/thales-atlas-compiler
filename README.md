# Thales Atlas Compiler

[![License MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

One byte per weight pair. Outputs sharing a direction reuse one dot product
per input pair. The fixed atlas uses Thales circle radii as directions.
The adaptive atlas learns a 1 KiB table per matrix.

![Three weight pairs share direction (12, 5)/13. Input (2, 3) gives one projection of 3, reused as 39, 15 and 30.](thales.svg)

## Qwen3-8B page adapters

[**Live generation patch and benchmark**](reproduce/pte-switch/live/) · On an ARM64 Linux VM, three adapter switches per cycle fell from **99.43 to 0.98 ms** with identical tokens and logits. Full-cycle time including generation was 116.82 s versus 117.28 s.

[**Raspberry Pi 4 gate benchmark**](reproduce/pte-switch/) · Pre-mapped views cut the median
base → SQL → math → base cycle from **2.664 s to 0.860 s (3.10×)** including three
passes through eight gate matrices. All 6,193,152 timed outputs matched the reference
bit for bit. This measures a gate workload with synthetic inputs.

## ARM inference and projection reuse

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

## Qwen3 on Raspberry Pi 4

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

## DeepSeek V4.1 Flash 1214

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
INT16 VNNI beat the corrected atlas. Engram decoding was slower than raw copies. For DeepSeek, SSD latency, ARM,
full-model speed and perplexity remain untested.

## TinyStories on Apple M1 Max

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
and perplexity. Larger checkpoints were evaluated for vocabulary storage only.
[Third-party terms and attribution](reproduce/hybrid/licenses/NOTICE.md).

## License

The [MIT License](LICENSE) covers original contributions by `ubiubi18`,
including any rights held in `weights.npz`. Third-party code, models and
datasets retain their own terms. See the notices in each experiment directory.

The classifiers use scikit-learn’s `load_digits` subset of
[Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49),
by E. Alpaydin and C. Kaynak, UCI (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
