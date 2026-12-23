# A 349.79 MB Qwen3 model on Raspberry Pi 4

On the **same 349,791,712-byte Qwen3-0.6B-Base GGUF**, our ARM kernels raised median decode throughput from **5.94 to 6.78 tokens/s (+14.16%)** against stock llama.cpp. The optimized runner won five of six rounds. All 4,861,952 logits checked per runner matched stock bit for bit.

**The smaller file missed its quality target.** It used 19.47% fewer bytes than Arm Q4_K_M and reached 14.6267 perplexity against the goal of less than 14.50. Arm reached 14.2247. The speed gain above required a different executable on the same weights. Peak RSS stayed at 419.0 MiB. No geometric lookup was active.

[Reproduce the benchmark](REPRODUCE.md) · [Trial records](results/ag.tsv) · [Conversion candidates](results/aa.csv) · [License notices](../licenses/NOTICE.md#compact-qwen3-06b-base)

## Which change helped?

| Runner | Median decode tok/s (range) | Including prompt tok/s | First token ms | Peak RSS MiB |
|---|---:|---:|---:|---:|
| Stock llama.cpp b13467 | 5.94 (5.52–6.18) | 4.68 | 1,218 | 419.0 |
| Local Q4_K and Q6_K | 6.14 (5.76–6.28) | 4.88 | 1,189 | 419.0 |
| Same plus IQ4_XS | **6.78 (5.63–7.14)** | **5.50** | **977** | 419.0 |

Adding the [IQ4_XS kernel](code/iq.hpp) to the previous two kernels improved median decode throughput by **10.35%**. It won five of six rounds against that runner. The larger 14.16% figure compares all three local kernels with stock. Ratios use the unrounded [measurements](results/ag-speed.csv). All three executables use the pinned ARMv8.0 backend with extra weight repacking disabled. The speed change requires the executable. The GGUF by itself carries only the precision choices.

The shared Raspberry Pi 4 Model B ran two CPU inference threads at nice 10. Each of the six rounds used a different order of the three warm runners, with one active request at a time. A 13-token story prefix produced 24 greedy tokens. Decode counts 23 evaluations after the first token. Inclusive throughput includes the prompt. Timing excludes startup and loading. Results apply to short completions on this machine. We did not measure long-context throughput, energy or Pi 5 performance here.

Before timing, the [driver](../code/rotation.py) compared all 151,936 float outputs on each of 32 generated arithmetic prompts against stock on the same weights. It also checked the normalized completion across all 18 trials. These checks cover the sampled inputs. The quantization itself is lossy relative to BF16. No page swaps or geometric lookup tables were active.

## Why optimize IQ4_XS?

IQ4_XS accounts for **179 of the 197 quantized tensors**. The kernel uses NEON table lookups to decode pairs of four-bit indices and combines two products per signed 16-bit lane before widening. It keeps the original block scales and floating-point reduction order. It runs inside the benchmark process without changing the installed library.

| Layer 24 projection | Stock ms | Local ms | Speedup | Paired wins |
|---|---:|---:|---:|---:|
| Gate, 3,072 × 1,024 | 1.184 | 0.883 | 1.34× | 22/24 |
| Down, 1,024 × 3,072 | 1.194 | 0.973 | 1.23× | 21/24 |

The separate [single-thread probe](code/micro.cpp) captures four real inputs per matrix. It alternates order over six pairs per input, averaging ten matrix passes per timing. Activation quantization is outside the timer. Every timed result must match stock. See [raw times](results/ag-micro.tsv) and [medians](results/ag-kernels.csv).

## Storage and quality

The file cleared the 350,000,000-byte cap by **208,288 bytes**. It was **19.47% smaller** than [Arm’s 434,384,672-byte Q4_K_M release](https://huggingface.co/Arm/qwen3-0-6b-base-q4-k-m-llamacpp-raspberrypi5/tree/d4fc9e60f94d73c6442dc8ca705c2965b1ead63e). The speed comparison above holds the compact weights fixed. It does not measure a speed advantage over Arm’s file.

| Qwen3-0.6B-Base | File MB | WikiText-2 perplexity ↓ | Five-shot MMLU sample |
|---|---:|---:|---:|
| Arm Q4_K_M | 434.38 | **14.2247** | 581/1,140 |
| Previous adaptive | 378.77 | 14.3784 | **592/1,140** |
| Compact | **349.79** | 14.6267 | 581/1,140 |

**The compact model missed the perplexity target of less than 14.50.** Compact and Arm answered the same number correctly but differed on 174 questions, with 87 gains and 87 losses. The scores do not establish equivalent quality. The earlier checkpoints use the [same quality protocol](../METHOD.md#s-general-quality). We reused these test splits across experiments. Treat the results as exploratory.

We converted the pinned BF16 source on an Apple M1 Max. Each build targeted 349,800,000 bytes including the tokenizer and metadata. We used 32 calibration windows from the first 1,500 WikiText-2 validation rows, then skipped 100 rows and selected on 24 separate validation windows. The last two candidates measured the effect of degrading each tensor individually to Q2_K on one calibration window. They also allowed Q2_K in the final allocation, so the scoring change was not isolated. The lowest eligible validation perplexity was 14.1826 for `aaE`. Its tied embedding/output table is Q5_K. The complete tensor counts are 179 IQ4_XS, nine Q4_K, seven Q5_K, one Q2_K, one Q6_K and 113 FP32.

The held-out evaluation covered 583 complete 512-token WikiText-2 test windows and 20 MMLU questions in each of 57 subjects. Quality ran on the Mac separately from the Pi timing. [Test summary](results/aa-test.csv) · [Perplexity log excerpt](results/aaE-ppl.txt) · [Per-question metrics](results/aa-mmlu.csv)

The [project MIT license](../../../LICENSE) covers original code. The download contains code and metrics. Model weights, prompts from evaluation datasets, answer keys, runtime binaries and activations are excluded. [Third-party terms and modification notices](../licenses/NOTICE.md) apply.
