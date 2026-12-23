# Hybrid Q8, hybrid Q4 and a full Thales atlas

**Sharing vocabulary rows saved storage. The Cartesian grid won the geometry test.** On [stories15M](reuse.md#f-fitting-the-circle-to-each-matrix), the grid gave 2.558 perplexity and 3,880 tokens/s, the circle 2.722 and 3,689, and fitted directions 2.719 and 3,602. All three files were about 8.27 MB. Lower perplexity is better.

<a name="recommended-local-models"></a>

## What the smaller files preserve

The separate [vocabulary test](reuse.md) packed A into **9,362,996 bytes** and B into **6,377,012 bytes**. A predicted more of the next tokens correctly. B was smaller and generated faster on the M1 Max. Each matched its own quantized reference on all checked logits. With the same vectorized maximum and full scores, sharing raised throughput by 1.71% for A and 0.78% for B. Changing how the CPU selects the largest score accounted for most of the overall speed gain.

Each TAC file includes the vocabulary, all 42 projections, norms, any direction table, a 64-byte header and the 433,869-byte tokenizer. Decimal MB exclude runtime libraries, application code, scratch space and the KV cache. [Timings](results/live.csv) · [Checks](results/live_check.csv) · [Storage](results/refine.csv)

| Experiment | Question |
| --- | --- |
| [A and B](#a-and-b) | How do Q8 and Q4 transformer blocks perform with a shared vocabulary? |
| [C](#c-geometric-control) | Do circle directions beat Cartesian coordinates? |
| [D](#d-vocabulary-transfer) | Do other checkpoints contain the same repeated rows? |
| [E](reuse.md#e-which-block-widths-pay-for-their-indices) | How much do indices and low bits cost? |
| [F](reuse.md#f-fitting-the-circle-to-each-matrix) | Does fitting centers and directions improve the geometric representation? |
| [G](reuse.md#g-residual-coding-and-the-second-optimization) | How much does a residual code save over zlib? |
| [H](reuse.md#h-reuse-after-quantization) | Can different scales share a dot product exactly? |

## Local build and offline demo

Review the [third-party notices](licenses/NOTICE.md) before downloading.
The repository contains source code and aggregate measurements. The build
downloads the pinned checkpoint, tokenizer and GGUF files from upstream.
Use an Apple Silicon Mac with clang++, Accelerate, zlib, curl and Python
3.11 or later. Run this command from `reproduce/hybrid` to build A and B.

```sh
bash replay.sh --compact
```

Open `Start.command` in the new `replay.*` directory or run either example
from that directory. The demo completes a short English story using greedy
decoding, with a 64-token limit including the prompt. After the build it
works offline. Use only locally built TAC files.

```sh
python3 demo.py --model A "One sunny day"
python3 demo.py --model B "One sunny day"
```

## A and B

The first exact versions reuse a row only if both its 288 signed bytes and
its FP32 scale match exactly. This gives 15,951 unique entries for 32,000 IDs.
The index occupies 64,000 bytes. Both deployed files were reloaded. We
verified all 32,000 reconstructed rows and scales byte for byte against an
unmerged, row-wise Q8 table and compared 32 full vectors of output logits
bitwise. Exact refers to this sharing step. Quantization still changes
the original weights.

| Model | Bytes including tokenizer | Median tokens/s | Correct / 2,048 | Correct / 4,096 | Perplexity on 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GGUF FP32 | 98,357,952 | 649 | 1,516 | 3,189 | 2.43274 |
| GGUF Q8_0 | 26,671,392 | 1,819 | 1,515 | 3,192 | 2.43193 |
| A-Exact | 11,515,817 | 3,740 | 1,509 | 3,196 | 2.43475 |
| GGUF Q4_0 | 19,077,408 | 1,959 | 1,478 | 3,125 | 2.55762 |
| B-Exact | 8,529,833 | 3,826 | 1,479 | 3,126 | 2.54160 |

[Main comparison](results/strict.csv) · [Timing samples](results/strict_timing.csv) · [Additional stories](results/strict_fresh.csv) · [Row checks](results/strict_check.log)

A uses the exact Q8_0 body blocks from the published GGUF conversion. B uses
the corresponding Q4_0 blocks. Both store the body in a 16-output layout
for ARM dot products, with one FP16 scale per 32 weights. Both use a
row-wise Q8 vocabulary table, including B. Stored weights are consumed in
their compact form. Each block of 32 input activations is dynamically
quantized to signed 8-bit values. The GGUF FP32 tensors were checked against
the original legacy checkpoint before conversion.

The custom implementation uses NEON and Accelerate. The comparison uses
llama.cpp b13467, with one CPU thread and no GPU offload. The speed ratios
include implementation differences. The specific Q8_0 GGUF includes two
identical 9,792,000-byte vocabulary tensors. Subtracting one of them
hypothetically leaves 16,879,392 bytes. A is still 31.78% smaller than that
arithmetic reference. No speed measurement is attributed to that hypothetical file.

## Original proximity rule and a stress test

| Model | Bytes | Median tokens/s | Correct / 2,048 | Correct / 4,096 |
| --- | ---: | ---: | ---: | ---: |
| A-Q8 | 11,256,521 | 3,798 | 1,509 | 3,196 |
| B-Q4 | 8,270,537 | 3,954 | 1,479 | 3,126 |
| C-Thales | 8,270,665 | 3,657 | 1,457 | 3,099 |
| C-Uniform | 8,270,665 | 3,696 | 1,459 | 3,106 |
| C-Grid | 8,270,537 | 3,819 | 1,466 | 3,142 |

The initial implementation merges 16,938 rows including row zero at
Euclidean distance below 0.0001 in FP32, before quantization. It keeps
15,063 rows in total. Against the full 32,000-row Q8 vocabulary on the
same custom kernels, this saved 4,881,604 bytes and raised median throughput
39.62% in A and 33.20% in B. All top choices matched for the original
2,048 positions. This control is specific to the proximity variants.

None of the 6,144 regular target positions or start markers used the
16,938 merged IDs. We therefore also evaluated every one of those IDs
after the fixed beginning marker, comparing against full row-wise Q8 in
the same kernels. In A, zero top choices changed, but mean total variation
between next-token distributions was 0.0580. In B, 811 of 16,938 choices
changed and mean total variation was 0.0537. These are synthetic inputs
without a ground truth label. Both exact variants avoid changes due to
row sharing at an additional 259,296 bytes per file.

[Same-kernel controls](results/control_summary.csv) · [Stress test](results/probe.csv) · [Group membership check](results/group_check.json)

## C. Geometric control

Every one of the 42 inner weight matrices uses pairs of adjacent weights.
One byte encodes a direction and a magnitude in 0–15. The first eight
directions are the normalized vectors (1,0), (12,5), (1,1), (5,12), (0,1),
(−5,12), (−1,1), (−12,5), followed by their opposites. They follow the
[repository atlas](https://github.com/ubiubi18/thales-atlas-compiler/blob/86f3dd21d189bde9b06b276ba31d5cbd24cb9f9b/bench.py).
A 128-byte direction table serves all layers. Each input pair is projected
once per direction and reused across rows. The model retains the same
proximity-based vocabulary as A-Q8 and B-Q4.

C-Uniform uses 16 equally spaced angles at the identical byte cost.
C-Grid uses two signed four-bit Cartesian coordinates per pair, with the
same scale search budget and an FP16 scale per 32 weights. It omits the
128-byte angle table. All three choose a scale by minimizing squared weight
error over 21 candidates per block. The ordinary grid was faster and
more accurate on both samples. The angle variants were close to each
other. On the additional 64 stories C-Thales had 6.42% higher perplexity
than C-Grid and 43 fewer hits. A geometric advantage was not demonstrated.

[Initial quality and throughput](results/holdout.csv) · [Fresh quality](results/fresh.csv) · [Paired story-level intervals](results/quality_intervals.csv)

## D. Vocabulary transfer

We inspected only the relevant unquantized embedding tensors of four
larger checkpoints. The absolute L2 threshold is strictly below 0.0001
after conversion to FP32. We count the original group around row zero
and separately check for other near matches. The latter is a greedy
scan in row order. A unit-vector projection indexes possible matches,
then the full distance decides. The procedure does not optimize the
number of clusters. Exact row counts and bitwise Q8 matches are reported
separately. Q8 identity includes the FP32 scale.

| Input vocabulary | Rows | In row-zero group | Redundant rows anywhere | Net table savings |
| --- | ---: | ---: | ---: | ---: |
| stories15M | 32,000 | 16,938 | 16,937 | 52.24% |
| stories110M | 32,000 | 16,938 | 16,937 | 52.67% |
| SmolLM2-135M-Instruct | 49,152 | 1 | 2 | −0.34% |
| Qwen2.5-0.5B-Instruct | 151,936 | 1 | 2,059 | 0.91% |
| TinyLlama-1.1B-Chat-v1.0 | 32,000 | 1 | 109 | 0.24% |

The two TinyStories groups contain the same token IDs, verified with a
second independent distance calculation. The three other input tables
have no neighbor of row zero at this threshold. TinyLlama's separate
output head has 105 redundant rows under the greedy scan, worth 0.23%.
The net numbers price one FP32 scale and one byte per dimension for
each kept row plus two bytes per ID, or four for Qwen. They are projected
table-only savings before any runtime costs. The models differ in width,
training and native precision. No end-to-end accuracy or throughput is
claimed for these larger checkpoints.

[Rows](results/rows.csv) · [Map costs](results/map_cost.csv) · [Weight ranges](results/embeddings.json) · [Pinned model revisions](src/checkpoints.json)

## Protocol and reproduction

On the Apple M1 Max with 32 GiB we used 32 validation stories from
TinyStories, indices 16–47. We kept each initial 64-token prefix,
including the first prediction after the start marker. A second quality
set comprises the next 64 distinct ASCII prefixes with at least 64 tokens
from row 48 onward. [Selection and checksum](results/selection.txt).
None of the 64 prefixes was in the timed sample. Related training text
may have been seen by the original model. Quality is teacher-forced
next-token accuracy and perplexity. Lower perplexity is better. The
95% intervals use 10,000 paired bootstrap resamples of complete stories.
They cover the initial variants, with no multiple-comparison adjustment.

Each timing suite runs an untimed quality pass and five shuffled rounds
of single-token forward passes, resetting context at each story boundary.
The timer covers lookup, transformer layers, vocabulary logits and argmax.
Loading, tokenization and score calculation are excluded. Each timed
top choice is verified against the quality pass. The original, exact and
same-kernel comparisons were independent runs. Use controls from the same
run. The short English samples do not establish equivalence for all inputs.

The optional full replay downloads public inputs and the verified
llama.cpp macOS arm64 release into a fresh subdirectory. It requires Python 3.11+, Apple Silicon,
clang++, Accelerate, curl and about 2 GB of free storage. From this folder,
run the following command.

```sh
bash replay.sh
```

The measured stages ran individually. We syntax-checked the combined
full replay script. The compact build ran end to end using fresh downloads.
Both generated files matched the [published hashes](results/packed.sha256)
on the benchmark machine.
The original A–D runs preceded the aligned transformer implementation.
The packed and fitted comparisons used the updated runner. Exact timings
and last-bit floating-point behavior can vary with platform and compiler.
The Qwen tensor range download timed out once and resumed
with a verified 1 MiB overlap. All tensor range hashes are recorded for
reproduction. No authentication or cloud inference is required.
