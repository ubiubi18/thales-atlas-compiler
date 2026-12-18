# What made the hybrid models smaller and faster?

The packed models preserve the output of the corresponding row-wise Q8
vocabulary and quantized transformer. They save **2,152,821 bytes per file**.
The largest throughput gain comes from how the CPU selects a token.
The circle controls are [reported separately](#f-fitting-the-circle-to-each-matrix).

## Final comparison on stories15M

Each file includes a 64-byte header, the complete vocabulary, all six layers,
normalization weights and the 433,869-byte tokenizer. A uses Q8_0 body blocks
and B uses Q4_0. Both use a tied Q8 vocabulary. All rates below come from
one experiment on a single Apple M1 Max CPU thread.

| Model and output path | File bytes | Median tokens/s | Range across five passes |
| --- | ---: | ---: | ---: |
| A-Exact, standard maximum | 11,515,817 | 3,664 | 3,651–3,671 |
| A-Exact, SIMD maximum | 11,515,817 | 4,165 | 4,146–4,180 |
| A-Packed, SIMD maximum | 9,362,996 | 4,237 | 4,228–4,249 |
| **A-Packed, greedy** | **9,362,996** | **4,536** | **4,494–4,552** |
| B-Exact, standard maximum | 8,529,833 | 3,807 | 3,805–3,812 |
| B-Exact, SIMD maximum | 8,529,833 | 4,347 | 4,064–4,362 |
| B-Packed, SIMD maximum | 6,377,012 | 4,381 | 4,360–4,387 |
| **B-Packed, greedy** | **6,377,012** | **4,681** | **4,667–4,685** |

The file reductions are 18.69% and 25.24%. Relative to the standard maximum,
greedy throughput rose 23.80% and 22.96%. Three changes contribute.

1. The SIMD maximum finds the largest score in parallel. A second scan
   returns its earliest token ID, preserving ties.
2. Sharing integer dot products across different scales raised median
   throughput by **1.71% for A and 0.78% for B** when both implementations
   returned all logits and used the same SIMD maximum. The B ranges overlap.
3. For greedy selection we need only the best scaled row and its first
   token ID. Skipping the full expansion to 32,000 logits added 7.06% and
   6.84% over the packed full-output path. Sampling and perplexity still
   need the full distribution or an equivalent treatment of multiplicities.

The benchmark replays 32 fixed 64-token prefixes one token at a time,
using the preceding reference token. Each path gets a warm-up and five
shuffled rounds. Loading, tokenization and accuracy scoring are excluded.
The demo also skips output work during prompt ingestion. Its interactive
wall time can differ from these rates.

[All rates](results/live.csv) · [Round timings](results/live_timing.csv) · [Benchmark source](src/live.cpp)

## Quality and checks

| Packed model | Correct / 2,048 | Perplexity | Correct / 4,096 | Perplexity |
| --- | ---: | ---: | ---: | ---: |
| A | 1,509 | 3.03388 | 3,196 | 2.43475 |
| B | 1,479 | 3.22249 | 3,126 | 2.54160 |

For each model we compared all 32,000 reconstructed inputs, Q8 codes and
FP32 scales against its exact predecessor. We also compared all 32,000
FP32 logits bitwise at all 6,144 positions. Across both models **393,216,000
logits matched**. Greedy choices matched the ordinary maximum throughout,
including an extra all-tied test. A first build showed small rounding
differences. The final implementation shares one transformer routine and
uses 64-byte aligned rows. These checks apply to the measured build and
inputs. Quantization still changes the original FP32 network.

The [GGUF controls](results/strict.csv) are separate measurements using
llama.cpp. A-Packed is 64.89% smaller than the tested Q8_0 file. B-Packed
is 66.57% smaller than Q4_0. The GGUF conversion stores two vocabulary
tensors, including two identical tensors for Q8_0. Even subtracting one
9,792,000-byte copy from the Q8_0 file gives a hypothetical 16,879,392
bytes. A-Packed is 44.53% smaller than that arithmetic reference.
We did not time such a modified GGUF. The quality comparison on
[64 additional stories](results/strict_fresh.csv) is specific to this
checkpoint and tokenizer.

[Bitwise comparisons](results/live_check.csv) · [Local model hashes](results/packed.sha256)

## H. Reuse after quantization

There are 32,000 token IDs, 15,951 distinct pairs of code and scale, and
15,060 distinct sequences of 288 signed bytes. With an activation scale
`s`, the output code computes each integer dot product once and then
multiplies by `row_scale × s` separately for each scaled row.
The two mappings preserve the distinction between different scales.

| Vocabulary representation | Bytes |
| --- | ---: |
| All Q8 rows with FP32 scales | 9,344,000 |
| One index per token, exact scaled rows | 4,721,692 |
| Separate row and code indices, including a 32-byte header | 4,497,018 |
| First pass with frequent four-weight patterns | 3,817,385 |
| Single byte-frequency table with raw metadata | 3,543,101 |
| zlib level 6 on metadata and code bytes separately | 2,963,332 |
| **Final packed vocabulary** | **2,568,871** |

Decompression happens once on load. The packed file saves 45.59% of
the earlier exact vocabulary bytes on disk. The loaded vocabulary arrays
hold 4,528,888 bytes including the greedy first-ID map. This is a 4.08%
reduction in persistent array payload. It excludes allocator overhead,
temporary decoding buffers, working memory, executable code and the KV cache.
We did not measure peak process memory. The median time for just decoding
the in-memory vocabulary buffer was 29.16 ms over three runs.

[Implementation](src/packed.hpp) · [Dictionary sizes](results/hierarchy.csv) · [First-pass controls](results/codec_stories15M.csv)

## E. Which block widths pay for their indices?

We counted distinct blocks at each coordinate for widths 4, 8, 12, 16 and
32. A block can reuse a dot product only at the same input coordinates.
The cost model charges 24 header bytes, four bytes per position, the
dictionary, fixed-width indices rounded up to whole bits and packed to
bytes at each position, all FP32 scales and any remaining low bits.
These are layout estimates. For a width of 12 the last block may be short.

The best exact layout tested for stories15M used width 32 and cost
4,396,444 bytes. For Qwen, 90.89% of four-weight high-nibble blocks
repeated, yet keeping the other four bits and the indices left just 1.67%
savings. The same layout saved 9.30% on SmolLM2 and **increased** TinyLlama
input storage by 5.75%. Counts alone are a poor guide to file size.

[All 60 layouts](results/blocks.csv) · [Counting rules](src/blocks.cpp)

## G. Residual coding and the second optimization

We started with a dictionary of the 256 most frequent patterns in the high
four bits of four adjacent weights. One flag bit selects an index or a raw
16-bit pattern. Low bits are literal. A byte-level entropy code beat this
layout on all six tables. The next version compresses the maps and scales
with zlib and tests three code streams on the same row layout.

- The control compresses the codes with zlib level 6.
- The amplitude version groups rows by average absolute code magnitude
  into 11 buckets, then encodes each bucket with byte rANS.
- The residual version can also subtract the first code row bytewise
  modulo 256 if that lowers the sum of absolute signed values. Each row
  has one byte for the bucket and the subtraction flag.

The smallest complete stream wins. Costs include headers, flags, frequency
tables, indices and scales. Every candidate was decoded and checked against
all quantized rows and scales. The dense row layout is used if a dictionary
would cost more before entropy coding.

| Q8 table | Dense MB | zlib control MB | Best MB | Saved vs dense | Saved vs zlib | Decode ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| stories15M | 9.34 | 2.96 | 2.57 | 72.51% | 13.31% | 29 |
| stories110M | 24.70 | 6.91 | 5.66 | 77.09% | 18.14% | 76 |
| SmolLM2 135M input | 28.51 | 23.79 | 23.57 | 17.31% | 0.92% | 189 |
| Qwen2.5 0.5B input | 136.74 | 121.17 | 119.80 | 12.39% | 1.13% | 859 |
| TinyLlama 1.1B input | 65.66 | 59.06 | 58.49 | 10.92% | 0.97% | 416 |
| TinyLlama 1.1B output | 65.66 | 56.28 | 54.82 | 16.51% | 2.59% | 425 |

These are vocabulary results only. We ran full model inference only for
stories15M. On Qwen the optional residual improved the amplitude version
by just 123 bytes. On SmolLM2 and TinyLlama input it gained nothing.
The evidence for sharing an anchor is strongest on the two TinyStories
tables. Much of the savings elsewhere comes from ordinary entropy coding.

[Byte counts and timing](results/refine.csv) · [Codec](src/refine.hpp) · [Encoder and verification](src/refine.cpp)

## F. Fitting the circle to each matrix

Each of the 42 matrices gets a center equal to the mean of weight pairs
and 16 unit directions initialized from C-Thales. Six fitting passes
assign each centered pair to a ray and update the directions using
projected lengths. The same 21-candidate scale search as C sets the
radial step for each 32-weight block. The center contributes a shared
offset to every output row. The additional 42 × 136 bytes include both
coordinates of the center and every direction. All four models use the
same original proximity-based vocabulary.

| Body | Total bytes | Tokens/s | Hits / 2,048 | Hits / 4,096 | Perplexity on 4,096 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C-Thales | 8,270,665 | 3,689 | 1,457 | 3,099 | 2.72177 |
| C-Uniform | 8,270,665 | 3,649 | 1,459 | 3,106 | 2.72161 |
| C-Grid | 8,270,537 | 3,880 | 1,466 | 3,142 | 2.55752 |
| F-Learned | 8,276,249 | 3,602 | 1,474 | 3,111 | 2.71887 |

F had the most hits on the short sample. On the additional 64 stories it
gained 12 hits over the fixed directions and trailed the Cartesian grid by
31. The grid was faster and had lower perplexity on both samples. We kept
A and B as the practical variants. These results do not establish an
advantage for Thales geometry.

[Fit code](src/fitted.hpp) · [Timing](results/fit_timing.csv) · [Primary sample](results/fit.csv) · [Additional stories](results/fit_fresh.csv) · [Build checks](results/fit_build.log)
