---
license: apache-2.0
base_model: Qwen/Qwen3-0.6B-Base
base_model_relation: quantized
pipeline_tag: text-generation
inference: false
tags:
- qwen3
- quantized
- 4-bit
- apple-silicon
- research
---

# Qwen3-0.6B-Base · Thales Q4

> **Research access**
> The custom weights are separate from this source repository. Reproducing the model tests requires an existing copy or authorized access. The [ordinary MLX comparison](DIRECTIONS.md) uses public checkpoints.

> **AI-assisted research · No guarantees**
>
> We used AI tools to help write code, design experiments and interpret results.
> This experimental model can produce incorrect or misleading text. Quantization
> changes its predictions. We cannot guarantee correctness, performance or
> reproducibility. Review the code and verify the results on your own hardware
> before relying on them.

**The weight file shrank from 335,450,600 to 293,966,496 bytes.** That saves 12.37% against our plain Q4 conversion. We changed rotations, rounding and vocabulary storage together. The conversion is lossy.

On 32,768 English targets we gained 521 correct next tokens over plain Q4. Better rounding alone narrowed that lead to 118. Evenly spaced rotations tied the total and the original BF16 model got 422 more right. On 8,192 German targets we lost 56 against plain Q4.

The downloaded release was 4.8% faster in one four-stream M1 Max CPU
comparison and a separate GPU study measured a 3.3% slowdown. The CPU
comparison used **direct arithmetic**. The two conversions differed at
**50 of 96 generated positions**. Direction lookup made this file
slower. [Measured comparisons](#what-we-measured) · [Controls](BENCHMARK.md)

[Hugging Face checkpoint (access required)](https://huggingface.co/Ubiubi18/Qwen3-0.6B-Base-Thales-Q4/tree/main) ·
[Benchmark instructions](BENCHMARK.md) · [Try three third-party files](DIRECTIONS.md) ·
[Illustrated guide](https://github.com/ubiubi18/thales-atlas-compiler/blob/main/GUIDE.md#01-thales-and-ai)

**This experimental layout needs a compatible runner.** This is a lossy, modified copy of
[Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd).
It uses custom vocabulary sharing and rotation tensors. A standard Qwen3
loader in Transformers, Ollama or llama.cpp cannot interpret this layout
directly. Download the whole folder, including the source and index.
The base model continues text and has no chat instruction tuning.
The supplied CPU demo supports **64 total tokens**, prompt plus completion.

## Run it on an Apple Silicon Mac

The commands below require access to this custom checkpoint. For publicly available weights, use the [ordinary MLX comparison](DIRECTIONS.md).

Use a native arm64 terminal with Apple's Command Line Tools and Python 3.11
or newer. These examples use a fresh directory. Review the Python and C++
source before running it. No model-supplied Python runs at download time.

```sh
python3 -m venv thales-env
source thales-env/bin/activate
python -m pip install huggingface_hub tokenizers
hf download Ubiubi18/Qwen3-0.6B-Base-Thales-Q4 --local-dir ./thales-q4
cd thales-q4
python run.py --check
```

The offline check verifies the file hashes, compiles the CPU runner in a
temporary folder and replays 12 requests. Expect **96 matching output token
IDs and 128 reused input positions**. It compares with this checkpoint's own
reference. A single run cannot show a speedup against a different checkpoint.

Try finishing the poem. The measured continuation was **night**.

```sh
python run.py 'The moon is up, the stars are bright.
I close my eyes and say good' --tokens 1
```

## What the shortcut actually does

If your inputs are 2 and 1, the weights (3, 4) give 2 × 3 + 1 × 4 = 10.
Double the weights to (6, 8) and the score doubles to 20. Both pairs point in
the same direction. For these inputs we can calculate one score and reuse it.

Try that idea on this checkpoint with **the same 12 requests**.

```sh
python run.py --directions --check
```

The optional kernel computes 145 direction scores for each new pair of inputs.
It uses lengths to fill a 256-entry table, then reads it across many output rows
and applies each block's scale and offset. When the input changes, the scores
must be recomputed. The table lookups were **slower** than vector arithmetic.
Our faster benchmark uses direct arithmetic. It shares vocabulary weights,
unpacks weights for several requests at once and reuses matching prompt
prefixes. Downloading a `.safetensors` file alone enables none of these features.

In a separate four-pair check on the downloaded release, the direct kernel
averaged **16.31 tokens/s** and direction lookup **2.32 tokens/s**. We also
found repeated directions in three public MLX Qwen3 checkpoints. Every one
ran faster with direct math.

**A separate software comparison.** On the public MLX Community Base
four-bit file, our direct CPU runner produced **15.64 tokens/s** versus
**4.89** for MLX-LM on the CPU with FP32 arithmetic. That is 3.20× the
throughput on this workload, with all 96 tokens matching. MLX-LM on the
M1 Max GPU reached **390.73 tokens/s**. These measurements use a different
checkpoint from the custom conversion described here. [See the matched comparisons](DIRECTIONS.md).

## What we measured

| Test | Plain Q4 | Thales Q4 | Difference |
|---|---:|---:|---:|
| Weight file, bytes | 335,450,600 | 293,966,496 | 12.37% smaller |
| M1 Max CPU, four streams, first 6 pairs | 15.08 tokens/s | 16.32 tokens/s | +8.2% |
| M1 Max CPU, same task, 12 new pairs | 15.29 tokens/s | 16.17 tokens/s | +5.7% |
| M1 Max CPU, downloaded release, 12 pairs | 14.53 tokens/s | 15.23 tokens/s | +4.8% |
| WikiText-2 next tokens, original 32,768 | 12,305 | 12,826 | +521 |
| WikiText-2 next tokens, fresh 16,384 | 6,233 | 6,489 | +256 |
| German confirmation, 8,192 targets | 3,241 | 3,185 | −56 |

The four-stream comparison includes prompt processing and generation.
Both models use the same batching and prefix cache. The gain varies with
hardware and load. On the M1 Max GPU our model was **3.3% slower**.
The file comparison excludes the 10,424-byte CPU index, tokenizer and code.
The 256-byte release notice leaves every stored tensor unchanged.

**How strong is the accuracy result?** The first English test went from
37.55% to 39.14%. We gained 1,852 correct guesses and lost 1,331. A stronger
plain Q4 conversion with improved rounding narrowed the net gain to 118.
An evenly spaced rotation model tied this one. The original BF16 model
got 422 more right. These checks measure next-token predictions. They do
not establish better answers in general or an advantage unique to Thales'
angles. See [all controls and limitations](BENCHMARK.md).

## How we made it smaller

We rescaled channels, rotated adjacent pairs of weights and chose four-bit
values together so rounding errors could cancel. The 49,152 rows chosen by token frequency and special-token status
keep their own weights. The remaining 102,784 use 256
coefficients each over a shared bank. All 151,936 output scores are available.

The recorded variant is `tied+bik49152r256`, without the experimental oscillator.
We fitted the shared representation on English training states and used English
and German frequency counts to select rows. We chose the bilingual adjustment
after an earlier German result and had already seen the original WikiText panel.
The fresh panel uses different positions in that same corpus. Neither is an
independent multi-domain review. The weight conversion is lossy and cannot
reconstruct the BF16 original.

## Attribution and files

**Modified by ubiubi18. Copyright 2024 Alibaba Cloud.**
The Qwen model and unmodified tokenizer are distributed under the
[Apache License 2.0](LICENSE-QWEN). The independent runner and project code
use the [MIT license](https://github.com/ubiubi18/thales-atlas-compiler/blob/main/LICENSE).
See [NOTICE](NOTICE) for changes, data sources and dependencies.
This is an independent research conversion with no endorsement from the Qwen team.

[File checksums and test inputs](check.json) · [Release and benchmark tensor identity](results/release.json) ·
[Source on GitHub](https://github.com/ubiubi18/thales-atlas-compiler/tree/main/reproduce/qwen3-thales)
