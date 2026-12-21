# Qwen3-0.6B-Base · Thales Q4

**[Download the model and CPU runner](https://github.com/ubiubi18/thales-atlas-compiler/releases/download/qwen3-thales-v1/qwen3-thales-v1.zip)** · [Release and checksums](https://github.com/ubiubi18/thales-atlas-compiler/releases/tag/qwen3-thales-v1) · [Illustrated guide](https://github.com/ubiubi18/thales-atlas-compiler/blob/main/GUIDE.md#12-qwen3)

This is the checkpoint in the opening animation. It continues text. It uses
a custom four-bit layout with a shared vocabulary, so use the bundled runner.
A stock Transformers, llama.cpp or Ollama loader cannot read this layout directly.
The base model has no instruction tuning. The supplied CPU example supports
**64 tokens total**, including both the prompt and the completion.

## Try it on an Apple Silicon Mac

Use a native arm64 terminal with Python 3.10+ and Apple’s Command Line Tools.
Download the release ZIP above and unzip it. From the extracted folder, run

```sh
python3 run.py --check
```

This checks the file hashes, compiles the C++17 runner in a temporary directory
and runs the original four-stream workload offline. Expect 96 matching output
token IDs and 128 reused input positions. The check compares the released
model with its own recorded outputs. It prints a single session rate. A single
rate cannot establish the improvement against the other model.

To complete the poem, install the tokenizer in a virtual environment and run

```sh
python3 -m venv .venv
.venv/bin/python -m pip install tokenizers
.venv/bin/python run.py 'The moon is up, the stars are bright.
I close my eyes and say good' --tokens 1
```

The measured continuation was **night**. This command uses the Qwen3 model.
The six-word teaching model in the guide is a separate example.
The source checkout alone omits the weights, tokenizer and CPU offset index.
The release archive includes all three.

## What improved

My agent and I measured both four-bit models with the same settings. The
baseline is a plain affine Q4 conversion of the same Qwen3-0.6B-Base source.

| Measurement | Plain Q4 | This model | Change |
|---|---:|---:|---:|
| Weight file, bytes | 335,450,600 | 293,966,240 | 12.37% smaller |
| M1 Max CPU, four concurrent chats, output tokens/s | 15.08 | 16.32 | 8.2% higher |
| WikiText-2 correct next tokens | 12,305 | 12,826 | 521 more of 32,768 |
| WikiText-2 top-1 accuracy | 37.55% | 39.14% | +1.59 percentage points |

The unrounded gain of 8.245093% rounds to **8.2%**.
File sizes exclude the 10,424-byte CPU index, tokenizer, source, and documentation.
These weights are lossy. They cannot reconstruct the original BF16 file. The
original scored 13,248 of 32,768 (40.43%), higher than either four-bit model.

**What did and didn’t carry over.** The timings cover four short, related
conversations on one Apple M1 Max. With the same task on the GPU, this model
had 3.3% lower throughput across 12 pairs. On a separate German confirmation
sample it scored 38.88%, down from 39.56%. English next-token accuracy does
not measure factual correctness or overall chat quality.

## Which changes went into the model

My agent and I started with [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd).
The conversion rotates pairs of weights and rescales channels before
four-bit quantization, then rounds groups of weights together. The token table keeps
49,152 individual rows. Each of the remaining 102,784 rows uses 256 four-bit
coefficients over a shared bank. All 151,936 output scores are available.

The selected model in the records is `tied+bik49152r256`. It uses English and
German token counts and no optional oscillator. The vocabulary fit used English
training states. The bilingual adjustment followed an earlier German result,
after the WikiText results were already available. This was an exploratory experiment.

The faster CPU run uses direct arithmetic. A separate direction lookup was slower
on all six tested tables. The combined comparison cannot isolate an advantage
from Thales angles alone. See the [underlying rounding experiment](https://github.com/ubiubi18/thales-atlas-compiler/tree/main/reproduce/ba-bc/bb).

## Check the evidence

- [Paired session times](results/sessions.csv) and [computed ratios](results/comparison.json).
  Both variants processed four conversations of three turns with 24 input
  and eight output tokens per turn. Both reused a 16-token prefix on later
  turns and used a capacity of 32 positions per stream. Divide 96 by each
  session duration in seconds. The geometric mean of the six paired CPU
  ratios was 1.08245093. This model won six of six. Total session time
  includes prompt handling and decoding. It excludes compilation, loading
  and warm-up. Other work was running on the Mac during the CPU measurements.
- [Prediction counts](results/predictions.csv) and [checkpoint recheck](results/recheck.json).
  MLX scored the entire vocabulary. Join the rows of the
  [WikiText-2 raw test split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)
  with newlines and use the original tokenizer with no added special tokens.
  Take 129-token windows at offsets `256 + 1024i` and `131072 + 384i`,
  for i from 0 through 127. Each fresh window yields 128 next-token targets.
  The two panels contain 16,384 targets each. The 64-token CPU example
  replays the timed workload only. MLX scored the longer evaluation windows.
- [Table timings](results/arrow-times.csv) and [summary](results/arrow-summary.csv).
  This separate [six-table test](results/arrow-inputs.csv) used the oscillator
  variant, with 12 inputs per matrix. Compare `one_per_direction` against `neon`.
  These are isolated matrix tests, separate from the four-chat experiment.
- [Replay inputs and file hashes](check.json). The four short stories and
  questions were created for the timing test. They contain no evaluation corpus.

## Files and licensing

The SHA-256 of `cache/qwen3-thales.safetensors` is
`920ab62f9f9f53cfa4b97cd67cdd1a012d0f71d6a4af26b7baab3932db8528cf`.
The original tokenizer is unchanged. Read [NOTICE](NOTICE) and the bundled
[Apache 2.0 license](LICENSE-QWEN) for the model. Project code is MIT licensed.
This is an independent research conversion by ubiubi18.
