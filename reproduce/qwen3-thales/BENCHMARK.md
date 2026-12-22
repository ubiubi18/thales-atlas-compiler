# Reproduce the Qwen3 comparison

> **Research access**
> The Thales Q4 checkpoint is private on Hugging Face while research continues. Reproducing the model tests requires an existing copy or authorized access.

The CPU and English accuracy tests use the **same tensors and two different
runtimes**. The C++ demo handles short requests. MLX scores full 128-token
output sequences on the GPU. Neither test sends your prompts to a service.

Use the [complete private Hugging Face folder](https://huggingface.co/Ubiubi18/Qwen3-0.6B-Base-Thales-Q4/tree/main)
on a native Apple Silicon Mac with Apple's Command Line Tools. Start inside
`thales-q4`. The study used Python 3.13, MLX 0.33.0 and an M1 Max with 32 GB.
Allow space for the original 1.2 GB model and a separate 335 MB baseline.
Review the source and verify the download before running the examples.

## 1. Verify the model

```sh
shasum -a 256 -c SHA256SUMS
python3 run.py --check
python3 run.py --directions --check
```

Both checks use the 12 prompts in [check.json](check.json). The direct path
must match 96 reference tokens. The second check exercises an experimental
lookup kernel. Different floating-point reductions can change a close choice.
These checks compare one checkpoint with itself. They cannot establish accuracy
or a speedup over another model.

The [release manifest](results/release.json) maps the 293,966,240-byte study
file to the 293,966,496-byte release. We included a 256-byte modification and
attribution notice in the safetensors header, then shifted the CPU index offsets.
We compared the names, types, shapes and bytes of all 1,297 tensors. Both
payloads hash to `2cac7d31b39ea1d3527ad19ea3c747733a31eed883fdff4e1a263d0c3fdc0d7d`.

## 2. Make our exact baseline and time it

Use a fresh benchmark environment in this folder. Download the pinned **original**
[Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd).
Downloaded third-party Q4 files have different layouts and rounding decisions.

```sh
python3.13 -m venv .benchmark
source .benchmark/bin/activate
python -m pip install mlx==0.33.0 mlx-metal==0.33.0
curl -fLSs 'https://huggingface.co/Qwen/Qwen3-0.6B-Base/resolve/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/model.safetensors' -o original.safetensors
python benchmark.py --prepare original.safetensors
python benchmark.py --pairs 12 > my-four-streams.csv
python benchmark.py --streams 1 --pairs 4 > my-serial.csv
```

Preparation verifies the BF16 source, casts to FP16 and packs linear and
embedding matrices with MLX affine four-bit quantization in groups of 64.
The exact plain file SHA-256 is `0199ad440dc8de5ec2cff9aac339f06e16ee2e696521f035144ef2fbfad852a9`.
Skip the preparation step if you have already made this file.

Each model gets the same four synthetic conversations, three turns each, with
24 prompt tokens and eight greedy output tokens per turn. Later turns reuse
a 16-token prefix in each stream, saving 128 input positions. The cache has
32 slots per stream. Tokens per second equal 96 divided by elapsed seconds,
including prompt processing and decoding. We exclude compilation, setup, file
loading and warm-up. Tokens/s is total throughput across requests. It does
not measure the latency of one new chat, long contexts or an interactive app.

Calculate the geometric mean of `plain_ms / thales_ms` for the matched pairs,
subtract one and multiply by 100. The repeat alternates which model goes first.

| Workload | Pairs won | Plain tokens/s | Thales tokens/s | Change |
|---|---:|---:|---:|---:|
| [First CPU run](results/sessions.csv) | 6/6 | 15.08 | 16.32 | +8.2% |
| [Repeat CPU run](results/confirm-cpu.csv) | 9/12 | 15.29 | 16.17 | +5.7% |
| [Downloaded release](results/download-sessions.csv) | 9/12 | 14.53 | 15.23 | +4.8% |
| [Serial CPU requests](results/confirm-solo.csv) | 4/4 | 10.82 | 12.01 | +10.9% |
| [Unrelated CPU prompts](results/confirm-unrelated.csv) | 4/4 | 10.64 | 11.07 | +4.0% |

**Download check on the same Mac.** We downloaded the staged Hub files to a
clean directory and checked the full manifest. The documented conversion
rebuilt the exact plain file. We reran the default and direction replays, the
poem, a third-party prompt and both English panels. All recorded counts
matched. See [the download checks](results/download-check.json).

We kept the first two speed checks on that download and added ten more after
a break, alternating order within each set. The combined result was **+4.8%**
(9/12 wins). The [archived animation](../../CLAIMS.md#the-qwen3-headline) shows the earlier 12-pair repeat.
Treat these as separate observations on the same Mac. No speed is guaranteed.

Median peak process memory in the four-stream repeat fell from **352.45 to
313.41 MiB**, about 11.1%. This includes mapped weights, the touched cache and
process overhead. The two models chose **different tokens at 50 of 96 output
positions**. Once a choice changes, later inputs may differ too. Neither model
is a lossless reconstruction of the original.

In the earlier [MLX GPU study](results/comparison.json), the smaller model won
2 of 12 pairs, with **3.3% lower** throughput. Our tests ran on one Mac with
other activity. [Paired speed summaries](results/paired-speed.csv) include
descriptive resampling ranges from 20,000 draws of adjacent two-pair blocks.
These tiny samples do not predict performance on another machine.

## 3. Check English next-token accuracy

Keep the benchmark environment active. This optional step needs the MLX backend
of [Z Lab's ParoQuant](https://github.com/z-lab/paroquant/tree/9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1).
Review that external dependency before use. The [WikiText-2 raw test file](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)
is fetched separately and checked by hash.

```sh
python -m pip install numpy==2.3.5 pyarrow==26.0.1 mlx-lm==0.32.2 transformers==5.27.1 tokenizers==0.23.3 rich==15.0.0 safetensors==0.8.0 huggingface-hub==2.8.0
ref=9ee635a9c2e7d02c46b1c0ac4071d69afbbfc1f1
curl -fsSL "https://codeload.github.com/z-lab/paroquant/tar.gz/$ref" -o paro.tar.gz
echo '9923bebbb4df3563fc3e18959551fc35b8ed34238bbd5c5e39b9220ca084ac87  paro.tar.gz' | shasum -a 256 -c - && mkdir -p upstream && tar -xzf paro.tar.gz -C upstream --strip-components=1 "paroquant-$ref/paroquant" "paroquant-$ref/pyproject.toml" "paroquant-$ref/LICENSE"
curl -fsSL 'https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet' -o wiki-test.parquet
export PYTHONPATH="$PWD/upstream"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python score.py wiki-test.parquet --panel original
python score.py wiki-test.parquet --panel fresh
```

Join text rows with newlines. Without special tokens this gives 298,939 tokens.
Each 129-token window starts with a fresh context and yields 128 targets. The
original offsets are `256 + 1024i` and `131072 + 384i`. The additional offsets are
`270000 + 220i`. In each series i runs from 0 to 127. We checked that the added
windows occupy different positions from the earlier panels. They still come
from the same source. The model was chosen after exploration of the first panel.

| Model | Correct of 32,768 | Correct of 16,384 | Original perplexity |
|---|---:|---:|---:|
| Plain Q4 | 12,305 | 6,233 | 34.51 |
| Improved rounding on plain Q4 | 12,708 | 6,434 | 30.12 |
| Evenly spaced rotations with improved rounding | 12,826 | 6,513 | 28.96 |
| Channel scaling with improved rounding | 12,850 | 6,507 | 29.03 |
| Guided rotations and rounding before vocabulary sharing | 12,889 | 6,521 | 28.82 |
| **Shared Thales Q4** | **12,826** | **6,489** | **29.38** |
| Original BF16 | 13,248 | 6,711 | 26.76 |

The first and sixth rows are reproducible with the two commands above. Other
rows are recorded research controls, using larger vocabulary tables. The
[rounding study](https://github.com/ubiubi18/thales-atlas-compiler/tree/main/reproduce/ba-bc/bb)
and [rotation study](https://github.com/ubiubi18/thales-atlas-compiler/tree/main/reproduce/av-az/ax)
describe those methods. These controls matter because a tie on top choices
can still hide a difference in the probabilities the model assigns.

[Paired quality counts](results/paired-quality.csv) include wins, losses,
perplexity and descriptive 95% resampling ranges. We resampled groups of four
consecutive windows together 20,000 times. Relative to plain Q4, the change
was +1.59 points on the first panel and +1.56 points on the fresh one.
Compared with improved rounding alone, the fresh difference was +0.34 points
with a range of −0.11 to +0.80. We cannot attribute the gains to the circle alone.

[Additional language checks](results/predictions.csv) use 8,192 targets each
from separate English and German passages. English rose from 36.83% to 38.66%.
German fell from 39.56% to 38.88%. The [checkpoint recheck](results/recheck.json)
covers the original 32,768 targets. Data sources are listed in [NOTICE](NOTICE).

## 4. Separate the runner from the weights

[The lookup and public-model tests](DIRECTIONS.md) compare direct arithmetic,
direction reuse, serial execution and prefix reuse on the **same weights**.
To report your own result, include the model revision, hardware, software
versions, command, all paired timings, number and length of requests, whether
prefixes matched, memory metric and any changed outputs.
