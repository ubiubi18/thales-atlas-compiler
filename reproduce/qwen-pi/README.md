# Qwen3 inference on Raspberry Pi 4

The adaptive Qwen3-0.6B-Base conversion fits in **378.77 MB**, including vocabulary and metadata. It saves **55.62 MB (12.80%)** against [Arm’s 434.38 MB GGUF](https://huggingface.co/Arm/qwen3-0-6b-base-q4-k-m-llamacpp-raspberrypi5/tree/d4fc9e60f94d73c6442dc8ca705c2965b1ead63e). Arm retains the lowest WikiText-2 perplexity. We found no statistically clear advantage on the MMLU sample.

**Which change helped?** Precision choices reduced file size. The [same-weight CPU comparison](compact/) measured a separate kernel improvement. [Changing to Thales coordinates](#do-thales-coordinates-help) produced the same block swaps as Cartesian distance. Neither the file saving nor the faster kernel depended on those swaps.

[Run the experiments](REPRODUCE.md) · [Methods](METHOD.md) · [Measurements](results/) · [Licenses and attribution](licenses/NOTICE.md)

### Follow-up under 350 MB

The [349.79 MB conversion and IQ4_XS benchmark](compact/) reached 6.78 tokens/s versus 5.94 with stock llama.cpp on identical compact weights. The 14.16% speedup is a separate comparison from the three-checkpoint rotation below. See the [reproduction guide](compact/REPRODUCE.md) for all five conversion candidates and the Pi checks.

## Which model to use

| 0.6B Base checkpoint | GGUF MB | WikiText-2 perplexity ↓ | Five-shot MMLU | Correct |
|---|---:|---:|---:|---:|
| Arm Q4_K_M | 434.38 | **14.2247** | 50.96% | 581/1,140 |
| Adaptive mixed precision | 378.77 | 14.3784 | 51.93% | 592/1,140 |
| Earlier fixed mix | 378.03 | 14.7880 | 51.32% | 585/1,140 |
| Uniform Q4_0 | **341.46** | 16.3815 | 49.12% | 560/1,140 |

Under a 380 MB file limit the adaptive conversion has the best measured text prediction quality. Its perplexity is 2.77% lower than our fixed mix and 1.08% higher than Arm’s. The extra 0.74 MB over the fixed mix buys a smaller gap to Arm. Arm’s file is the choice here if text prediction loss takes priority over size.

The adaptive build gained 63 answers and lost 52 against Arm on identical questions. The difference is +0.96 percentage points (approximate paired 95% interval −0.89 to +2.82, exact McNemar p = 0.351). That result establishes neither superiority nor equivalence. Quality was measured on an Apple M1 Max using 20 questions per subject and 583 complete WikiText-2 test windows. We chose the model on separate validation rows. All quality figures are our own measurements.

[Selection](results/T-selection.csv) · [Quality](results/quality.csv) · [Paired comparisons](results/paired.csv) · [Inputs and earlier builds](results/models.sha256)

## Pi 4 generation

| Identical Q4_K + Q6_K runner | Decode tok/s, median (range) | Including prompt tok/s | First token ms | Peak RSS MiB |
|---|---:|---:|---:|---:|
| Arm | 5.61 (4.95–5.91) | 4.86 | **861** | 499.8 |
| Fixed mix | 6.59 (4.84–7.08) | 5.43 | 913 | **445.9** |
| Adaptive | **6.82** (6.41–6.97) | **5.61** | 893 | 446.6 |

The adaptive file beat Arm in all six rounds. Its median decode rate was **21.5% higher**, and its throughput including prompt processing was **15.6% higher**. Arm delivered the first token 32 ms sooner. The adaptive file beat the fixed mix in only two of six paired rounds despite its higher median. We cannot establish a consistent speed gain over our earlier mix.

All three models used the same two-thread executable on a shared Raspberry Pi 4 with the pinned llama.cpp b13467 ARMv8.0 backend, weight repacking disabled. We rotated the six possible orders. One 13-token story prefix produced 24 greedy tokens per warm run. Decode timing covers the 23 additional evaluations. Peak RSS is the largest process high-water mark. Model loading is excluded. These measurements do not establish Raspberry Pi 5 performance.

[Matched trials](results/F.tsv) · [Matched summary](results/F-speed.csv)

## What the kernels change

The adaptive model assigns Q4_K or Q6_K per matrix using llama.cpp’s estimated error scoring and our activation statistics. The Q4_K and Q6_K kernels target ARMv8.0 NEON on the Cortex-A72. They require no new model format, extra vocabulary table or system library changes. Their speed benefit requires a compatible executable. The GGUF alone carries the precision decisions.

| Adaptive model, same weights | Decode tok/s | Including prompt tok/s | First token ms |
|---|---:|---:|---:|
| Stock llama.cpp | 6.28 | 4.94 | 1,201 |
| Local Q4_K | **6.67** | 5.37 | 1,007 |
| Local Q4_K and Q6_K | 6.60 | **5.46** | **909** |

The Q6_K up projection was 1.15× as fast as stock in isolation. Adding Q6_K to the local Q4_K runner brought the first token forward by 98 ms while median decode throughput fell 1.09%. In this rotation, all three runners reproduced the same 4,861,952 float logits across 32 prompts. The peak process high-water mark was about 447 MiB. File sizes above are decimal MB and exclude runtime memory.

[U trials](results/U.tsv) · [U timings](results/U-speed.csv) · [U kernel comparison](results/U-kernels.csv)

## Does a specialized output projection help?

The specialized path evaluates **all 151,936 outputs**. It passed the full-logit comparison. Its result depends on how speed is measured.

* In the isolated test it took 49.79 ms per pass versus 44.73 ms for local Q4_K, winning 8 of 16 pairs.
* In the three-way generation test it reached 6.88 tok/s versus 6.42 for the two-kernel runner with identical weights. It won five of six rounds.
* We followed up with eight more prompts, each run twice per method with order reversed. The specialized path won seven prompts, and the median per-prompt improvement was **4.41%**. All 32 completions had 24 tokens. Counts and normalized text matched within each prompt.

Use `complete-both` for the common runner. Try `complete-head6` for the adaptive 0.6B file on this processor. The follow-up was exploratory. The isolated regression and variation on a shared machine limit any prediction for other devices or workloads.

[V probe](results/V-kernels.csv) · [V trials](results/V.tsv) · [V summary](results/V-speed.csv) · [Follow-up trials](results/V-paired.tsv) · [Per-prompt comparison](results/V-crossover.csv)

## Do Thales coordinates help?

The geometric experiment used block swaps in feed-forward gates, separately from quantization and kernel development. Direct Cartesian and Thales distances learned identical swaps. With the disk-overlap rule they shared 71 of 72 candidates and learned identical swaps again. The best overlap variant reduced arithmetic loss from 2.220 to 1.947 nats, yet its unrestricted first-token accuracy fell from 12 to 11 out of 32. We saw no independent benefit from the coordinate change. All reported general quality and kernel comparisons leave the adapters off.

The adapter manifest holds 44 bytes. The three-layer configuration also requires 5,308,416 bytes of backing storage at runtime. Our earlier Q4_K-only comparison measured 6.78 tok/s for the fixed mix and 5.86 tok/s for Arm with the same kernel. These separate runs provide historical context. Judge relative speed within a single rotation.

[Swap results](results/swaps.csv) · [Neighborhood overlaps](results/overlap.csv) · [Prior kernel test](results/kernels.csv) · [Prior rotations](results/speed.csv) and [Arm transfer](results/transfer.csv)

## What transfers to larger Qwen3 models?

The local kernels sped up all four tested matrices. **The precision policy helped at 1.7B and lost quality at 4B.** For these two models we used the Qwen team's Q8_0 releases as the starting point. Each Q4_K_M control used the same calibration data as its adaptive counterpart. These are separate conversions from the Arm experiment.

| Model | Q8_0 perplexity | Calibrated Q4_K_M MB | Adaptive MB | Q4_K_M perplexity ↓ | Adaptive perplexity ↓ |
|---|---:|---:|---:|---:|---:|
| 1.7B | 17.1304 | 1,107.41 | **1,081.26** | 17.5050 | **17.3689** |
| 4B | 14.4559 | 2,497.29 | **2,496.70** | **14.7893** | 14.9838 |

At 1.7B the adaptive conversion saved 26.16 MB (2.36%) and lowered perplexity by 0.78% against the matched control. At 4B it saved only 0.59 MB (0.024%) while perplexity increased by 1.32%. Keep the calibrated Q4_K_M control for 4B on this evidence. All four conversions had higher perplexity than their own Q8_0 sources. These exploratory quality tests used the first 64 test windows on the Mac. Compare within each row only.

| Pi 4 matrix | Size, rows × columns | Stock ms | Local ms | Speedup | Wins |
|---|---:|---:|---:|---:|---:|
| 1.7B Q4_K gate | 6,144 × 2,048 | 4.45 | 3.32 | 1.34× | 14/16 |
| 1.7B Q6_K down | 2,048 × 6,144 | 6.43 | 4.82 | 1.33× | 15/16 |
| 4B Q4_K gate | 9,728 × 2,560 | 8.15 | 5.60 | 1.46× | 16/16 |
| 4B Q6_K down | 2,560 × 9,728 | 12.37 | 9.77 | 1.27× | 14/16 |

The Pi replayed complete final-layer matrices with four captured activation vectors per matrix. Every output matched stock bit for bit. These single-thread times exclude activation quantization and transfer. We did not run complete 1.7B or 4B generation on the Pi.

[1.7B quality](results/W-1.7B.csv) · [4B quality](results/W-4B.csv) · [1.7B trials](results/W-1.7B.tsv) · [4B trials](results/W-4B.tsv) · [Transfer protocol](METHOD.md#w-larger-models)
