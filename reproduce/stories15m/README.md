# Reusing the vocabulary table in stories15M

**Sharing the vocabulary saved 4,881,604 bytes and raised median throughput from 1,193 to 1,346 tokens/s on the M1 Max.** The reference was our row-wise Q8 model. The two versions agreed on all 2,048 top choices. Each differed from FP32 at 15 positions. This is a lossy conversion.

The opportunity came from this checkpoint. Of its 32,000 rows, 16,938 including row zero are within Euclidean distance 0.0001 of row zero. We kept one representative and 15,062 other rows. A 16-bit index preserves all token addresses. The output layer scores each stored row once and gathers the scores for all tokens. The input lookup uses the same table. [Other checkpoints](../hybrid/#d-vocabulary-transfer) need their own row counts.

## Measurements

Apple M1 Max, 32 GiB, Apple clang 17, ARM64 NEON and Accelerate with one
requested thread. Each row gives the median throughput of five timed passes
in shuffled order after an untimed quality pass. Timings cover one token at
a time, including input lookup, all six layers, attention with a KV cache,
full vocabulary scores and argmax. Loading, tokenization, conversion,
probability scoring and text output are outside the timer.

| Method | Table bytes | Model bytes | Tokens/s (min–max) | Correct / 2,048 | Same choice as FP32 | Perplexity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 36,864,000 | 60,816,028 | 707 (698–708) | 1,516 | 2,048 | 3.02657 |
| Q8 | 9,344,000 | 33,296,028 | 1,193 (1,188–1,195) | 1,514 | 2,033 | 3.02948 |
| SharedQ8 | 4,462,396 | 28,414,424 | 1,346 (1,343–1,348) | 1,514 | 2,033 | 3.02948 |
| Reserved12Q8 | 1,260,032 | 25,212,060 | 1,498 (1,493–1,500) | 1,505 | 2,018 | 3.20347 |
| Reserved48Q8 | 1,544,704 | 25,496,732 | 1,400 (1,395–1,401) | 1,506 | 2,019 | 3.17900 |

[Unrounded benchmark results](reserved.csv) · [All 25 timings](story_times.csv)

Model storage includes the 28-byte header, legacy rotary data, unchanged
FP32 body, scales, row maps and codebooks. We use decimal MB. The executable,
tokenizer, cache and scratch buffers are separate. The benchmark keeps all
methods in memory for comparison. These figures describe serialized model
storage. Peak memory was not measured. The three compact variants were also saved and
reloaded locally. Their file sizes and top choices matched the table.

## Controls and interpretation

- **Q8** uses signed 8-bit values and one FP32 scale per 288-dimensional row.
  The output query is quantized once per token. Dot products accumulate in
  32 bits. This is a custom tied-table control. The rest of the model stays
  in FP32 in every run.
- **SharedQ8** adds the row map. Storage is 15,063 × (288 + 4) + 32,000 × 2 bytes.
  The speed ratios in the main README divide median throughputs.
- **Reserved12Q8** keeps row zero and 4,095 priority rows in Q8. Training
  token frequency ranks rows first. Distance from row zero breaks ties and
  fills unused places. Each index occupies 16 bits, with 12 significant bits.
  Other rows use anchor zero.
- **Reserved48Q8** uses the same anchor for both 144-dimensional halves.
  Each half has a 12-bit anchor, an 8-bit residual code and a 4-bit residual
  code. The duplicate anchor counts toward the six-byte address. Both halves
  share FP32 residual books with 256 and 16 entries. Code zero adds nothing.
  The two stages cluster deviations of unprotected rows outside the common
  group. The Thales ordering encodes side and height rank for each field.
  Permuting addresses and weights together preserves the lookup. The extra
  284,672 bytes buy a modest reduction in perplexity over the 12-bit control.
  The two variants chose different tokens at 12 positions for a net gain of
  one correct choice. This comparison isolates the residuals, not an
  independent geometric advantage.

The 90 ASCII-only stories among the first 100 training examples provided
17,831 calibration tokens including start markers and 1,626 unique IDs.
The first 16 validation stories were exploratory. A six-field code without
protected rows got only 11 of 1,024 next tokens right in that screen.
We evaluated the protected variants on validation indices 16–47. Each story
starts with a fresh context. We score its first 64 tokens using the true
previous tokens, starting from the beginning marker. This tests 476 unique
target IDs. Lower perplexity means higher geometric mean probability for the
correct continuation. Results on these short English story prefixes cannot
predict long-context generation, other checkpoints or other backends.

## Reproduce

Use an Apple Silicon Mac with clang++, Accelerate, Python 3 and curl.
Read the [third-party notices](NOTICE.md) before downloading. From the
repository root, these commands use a new temporary directory for the data
and all generated files. The explicit download option retrieves the model,
tokenizer and three dataset samples from their upstream hosts.

```sh
set -eu
src="$PWD/reproduce/stories15m"
run="$(mktemp -d)"
cd "$run"
python3 "$src/prepare.py" --download
clang++ -O3 -std=c++17 -Wall -Wextra "$src/benchmark.cpp" -framework Accelerate -o benchmark
VECLIB_MAXIMUM_THREADS=1 ./benchmark stories15M.bin holdout.txt counts.txt > results.csv
cat results.csv
shasum -a 256 predictions.csv
```

With existing inputs in the working directory, omit `--download`.
[prepare.py](prepare.py) checks SHA-256 for the weights, tokenizer, token
sequences and calibration counts. The pinned checkpoint, tokenizer and
dataset row selections identify the inputs. The dataset endpoint is live.
A hash mismatch stops reproduction. The reference predictions file has
SHA-256 `3e5d40510ce3e310531d0d94ba5ffd14767c0249ef502e3911af80d9e43246ba`.
A fresh build of the published benchmark reproduced that file byte for byte
on the reference Mac. Timing and floating-point results can vary across builds.

## Attribution and licensing

See [third-party notices and data terms](NOTICE.md). This directory contains
benchmark code, aggregate measurements and notices. No weights, tokenizer,
stories, tokenized examples or per-position predictions are included.
