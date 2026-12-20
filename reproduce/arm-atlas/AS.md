# AS · Learning which projections to share

**Learning helped the fixed Thales model. The same-size three-bit model still predicted better.** The learned variant beat the original Thales frames and the 32-vector dictionary on test bits per byte for every seed. Row-wise Q3 beat the learned variant for every seed too. The new comparison also separates changes in model quality from lossless encoding of existing weights.

[Reproduce](AS-REPRODUCE.md) · [Test scores](results/as-summary.csv) · [Paired differences](results/as-comparisons.csv) · [Native CPU results](results/as-native.csv) · [Qwen3 measurements](#lossless-reuse-on-qwen3) · [Attribution](NOTICE.md)

**Follow-up.** [AS2](AS2.md) keeps both coordinates and reallocates the byte budget. It compares Q3 and Atlas4 with equal file size and equal active parameter storage, including greedy generation and complete test scores on both machines. The results below describe the original AS01 variants.

## Prediction quality on five small language models per method

| Method | File bytes | Test bits/byte ↓ | Correct next byte, % | Agrees with parent, % | KL bits ↓ |
|---|---:|---:|---:|---:|---:|
| Original dense | 345,372 | 2.57197 | 48.53 | 100.00 | 0.0000 |
| Continued dense | 303,772 | 2.52829 | 49.43 | 92.59 | 0.0153 |
| Q4 groups of 16 | 82,588 | 2.55211 | 48.94 | 89.78 | 0.0284 |
| Q3 per row | 67,996 | 2.60746 | 47.69 | 84.36 | 0.0658 |
| 32-vector dictionary | 67,228 | 2.65361 | 46.84 | 81.97 | 0.0993 |
| Fixed evenly spaced | 67,996 | 2.62726 | 47.36 | 83.32 | 0.0850 |
| Fixed Thales | 67,996 | 2.62677 | 47.39 | 83.30 | 0.0850 |
| Calibrated pairs | 67,996 | 2.62203 | 47.47 | 83.83 | 0.0801 |
| Learned axes | 67,996 | 2.62159 | 47.47 | 83.95 | 0.0794 |

Each entry is a mean over five seeds. The parent row gives the dense model before the extra training. The continued dense row is the matched training control. At equal file size, learning lowered the cost by 0.00518 bits/byte against fixed Thales directions. The three-bit model had a further 0.01412 bits/byte advantage. Most of the gain within the Thales family came from selecting the pair with training activations. Learning the angles added only 0.00045 bits/byte on average over calibrated pairs and helped three seeds out of five.

The 82,588-byte Q4 control achieved better test bits per byte and accuracy than the original 345,372-byte parent after additional training. Continued dense training improved both measures further. Only 89.78% of Q4 decisions agreed with the original parent. Comparing mean quality alone would miss this change.

## What the model learns

The starting point is each of the five dense [AN byte transformers](AN.md). Each has two causal blocks, four attention heads, width 64, two feed-forward maps per block and a tied byte vocabulary. AS changes the representation of the eight linear matrices. All trained variants store the same 20,800 embedding, position and normalization values as FP16 on export. Their values are trained separately. The starting parent retains its original FP32 values.

Each input pair feeds a tile of 16 outputs. Two direction IDs are common to that tile. Each output stores a one-bit selector and a four-bit coefficient. In a forward pass we can compute two projections of the same input pair and let 16 output accumulators use them. Three things vary across the experiments.

* **Fixed directions.** `thales` and `even` choose a frame from four orthogonal pairs by retained weight energy. The axes come from the [AN definitions](code/an_model.py). The two axis families are numerically close.
* **Calibrated assignment.** `pairs` uses the eight Thales axes and allows all 28 unordered pairs. For each input pair we estimate the 2 × 2 second moment C from 8,192 training positions. For a weight vector w and a unit axis a the least-squares coefficient is `(wᵀCa)/(aᵀCa)`. For every candidate frame each lane chooses its better axis. The sum of the 16 retained energies selects the shared frame.
* **Learned axes.** `learned` starts with that assignment. Six weighted least-squares updates refine eight axes per matrix and reassign the frames and selectors. Normalizing the axes separates direction and magnitude. Fine-tuning then adjusts the eight angles per matrix, coefficients and scales. The discrete assignments stay fixed during gradient updates. The [usage records](results/as-directions.csv) show that 61.5% of the final tiles used an index pair outside the four original frames. Refitting changed the chosen index for 8.49% of the individual weight pairs.

The scalar controls use three bits with one scale per row or four bits with a scale per 16 weights. Both use uniformly spaced signed odd levels and a straight-through gradient for rounding. The projection coefficients use the same four-bit quantizer with one scale per 16 coefficients along the input dimension. The ordinary vector dictionary uses 32 initially clustered two-coordinate centroids per matrix, five-bit IDs and one scale per 16 pairs. It fits 16 Lloyd iterations and trains the centroids and scales with assignments fixed. These are specific baselines. Other methods may improve on them.

### Equal byte budget

All sizes below include the 28-byte header. The common FP16 fields take 41,600 bytes.

| Linear map storage | Packed parameters | Scales | Additional tables and indices | Complete file |
|---|---:|---:|---:|---:|
| Q3 row | 24,576 | 1,792 | 0 | **67,996** |
| Shared projections | 16,384 | 4,096 | 5,888 | **67,996** |
| 32-vector dictionary | 20,480 | 4,096 | 1,024 | 67,228 |
| Q4 groups of 16 | 32,768 | 8,192 | 0 | 82,588 |

For shared projections the additional bytes are 256 for axis tables, 1,536 for 2,048 six-bit frame IDs and 4,096 for 32,768 one-bit selectors. Using the same layout across all four directional models makes the speed control straightforward. A fixed frame family can be stored more compactly, as shown below.

## Experimental controls

* The Mac used PyTorch on four CPU threads. For each seed all eight methods start from the same dense checkpoint and share the same 1,536 updates of 16 training windows, each with 64 targets. The [order fingerprints](results/m1/as-training.csv) verify the pairing. That adds 1,572,864 training positions per student. The trained dense control gets the same additional steps as the compact variants.
* The loss gives equal weight to next-byte targets and probabilities from the frozen parent. AdamW uses β = (0.9, 0.98), gradient norm clipping at one and a cosine learning rate with a 96-step warm-up. The peak rates are 0.001 for ordinary parameters and 0.004 for angles, scales and centroids. We export and check the initial model and every 512 updates. The final step is fixed in advance.
* The [test run](results/m1/as-test.csv) scores every complete 64-position WikiText-2 test window, or 1,291,968 next-byte targets per model. The same test corpus was used in AN. Five seeds measure variation from model training on one corpus. The [paired differences](results/as-comparisons.csv) are descriptive. No seed is discarded.
* Every export is decoded and every reconstructed matrix is compared with the quantized training representation. Exact export recovery is different from agreement with the original FP32 network. The latter is measured separately using top-1 decisions and mean KL divergence from the parent, in bits.

## Interleaved comparison at 67,996 bytes

The individual-model timings below raised a question about differences in host load. In a follow-up we ran the equal-size Q3 and learned checkpoints in the **same process**, with the same four input windows. Eight trials rotate four implementations through every execution position for each of the five seeds. The [paired results](results/as-match.csv) use 40 within-round time ratios per row.

| Host | Implementation | Median positions/s | Speed vs rearranged Q3 | Wins vs rearranged Q3 |
|---|---|---:|---:|---:|
| Pi 4 | Direct Q3 | 5,622 | 0.567× | 0/40 |
| Pi 4 | Rearranged Q3 | 10,130 | 1.000× | — |
| Pi 4 | Learned, eight projections | 9,811 | 0.959× | 18/40 |
| Pi 4 | Learned, shared scale | 10,696 | 1.037× | 31/40 |
| M1 Max | Direct Q3 | 77,877 | 0.863× | 0/40 |
| M1 Max | Rearranged Q3 | 90,541 | 1.000× | — |
| M1 Max | Learned, eight projections | 84,427 | 0.935× | 1/40 |
| M1 Max | Learned, shared scale | 89,078 | 0.986× | 10/40 |

`planes` reorganizes 64 three-bit codes into 16 bytes of low bits and eight bytes of high bits. It preserves all logits of the direct Q3 path byte for byte. The original Q3 and rearranged Q3 have identical storage costs. The one-time copy and rearrangement cost is recorded separately. `all` computes all eight shared projections for each input pair. `scale` collects 16 products before multiplying by their common scale. This preserves the represented weights and changes floating-point summation order. Every implementation must recover all 65,536 linear weights exactly on basis inputs.

Rearranging Q3 improved its paired speed by 76.3% on the Pi and 15.9% on the Mac at a median setup cost of 0.494 and 0.083 ms respectively. Moving the common scale improved the learned path by 8.1% and 5.5%. Against rearranged Q3, that learned path was **3.7% faster on the Pi and 1.4% slower on the Mac**. All four implementations matched their respective PyTorch top predictions at all 1,280 replay positions per host. The models themselves make different predictions. The shared Pi and repeated input windows limit how far the small timing difference can be generalized.

[Interleaved source](code/as_match.cpp) · [Pi 4 records](results/pi4/as-match.csv) · [M1 Max records](results/m1/as-match.csv)

## Direct CPU replay

| Host | Path | Parameter bytes | Positions/s | Speed vs own FP32 expansion |
|---|---|---:|---:|---:|
| Pi 4 | Q4 | 124,160 | 7,444 | 0.568× |
| Pi 4 | Q3 | 109,568 | 5,692 | 0.418× |
| Pi 4 | 32-vector dictionary | 108,800 | 6,843 | 0.461× |
| Pi 4 | Fixed Thales, eight projections | 109,824 | 9,693 | 0.827× |
| Pi 4 | Learned, select coordinates | 109,824 | 8,805 | 0.724× |
| Pi 4 | Learned, two per tile | 109,824 | 9,702 | 0.814× |
| Pi 4 | Learned, eight per input pair | 109,824 | 9,969 | 0.821× |
| Pi 4 | Learned, expanded FP32 | 345,344 | 12,472 | 1.000× |
| M1 Max | Q4 | 124,160 | 81,205 | 0.708× |
| M1 Max | Q3 | 109,568 | 77,469 | 0.676× |
| M1 Max | 32-vector dictionary | 108,800 | 79,966 | 0.707× |
| M1 Max | Fixed Thales, eight projections | 109,824 | 84,111 | 0.727× |
| M1 Max | Learned, select coordinates | 109,824 | 72,932 | 0.628× |
| M1 Max | Learned, two per tile | 109,824 | 81,708 | 0.706× |
| M1 Max | Learned, eight per input pair | 109,824 | 85,183 | 0.735× |
| M1 Max | Learned, expanded FP32 | 345,344 | 116,157 | 1.000× |

For the learned model, computing eight projections once per input pair improved paired speed over selecting the coordinates first by 13.4% on the Pi and 17.1% on the Mac. Expanding weights to FP32 before inference still ran faster in this comparison. All replay paths agreed with their own PyTorch model's top predictions on both hosts. Maximum absolute logit error was below 0.000075. Comparisons across separate model runs can be affected by changing host load. Use the interleaved results above for the Q3 comparison.

The [native decoder](code/as_eval.cpp) uses the same FP32 attention, embeddings, normalization and final vocabulary projection in every path. It reads the packed linear maps directly, including integer codes and scales. The fixed and learned projection paths expand 128 FP16 coordinates to FP32 once per model. The common FP16 fields are expanded once too. Parameter bytes count the payload needed by one path. They exclude vector capacity, the KV cache, stack space and reference data. Multiple representations coexist during the test.

The [kernels](code/as_kernels.hpp) first evaluate every input basis vector to verify every matrix element exactly. The coordinate control selects an axis before multiplying. The tile path computes two projections for 16 outputs. The eight-projection path shares work across all output tiles at each input pair and reserves up to 2,048 scratch bytes. Different floating-point summation orders can still affect the complete transformer.

The four 64-byte windows use known continuations, a single CPU thread and a rolling KV cache. The test records 256 next-byte distributions for each model and path. It rotates path order across eight warm timed trials per checkpoint after one verification pass. The table shows medians across 40 trials per entry. Ratios are geometric means of matched times relative to the same expanded checkpoint. Different models run separately. Treat positions/s as a replay rate. It does not measure free generation. [Pi 4 trials](results/pi4/as-native.csv) · [M1 Max trials](results/m1/as-native.csv)

## Lossless storage of the trained files

| Method | AS01 | Fixed frames | Learned frame code | zlib 9 | XZ 6 |
|---|---:|---:|---:|---:|---:|
| Q3 per row | 67,996 | 67,996 | 67,996 | 65,055 | 63,493 |
| Fixed Thales | 67,996 | 66,749 | 66,777 | 64,593 | 63,062 |
| Calibrated pairs | 67,996 | 67,517 | 67,298 | 64,753 | 63,044 |
| Learned axes | 67,996 | 67,741 | 67,524 | 64,945 | 63,202 |

These are average bytes per file, rounded to the nearest byte. The [archive experiment](code/as_archive.py) restores all 40 AS01 files byte for byte. It stores a repeated axis table once, then either uses fixed IDs for the four standard or 28 possible pairs, or builds a canonical Huffman code from observed pair counts. The Huffman stream includes all 28 code lengths, its mode and byte padding. The fixed and learned frame columns leave Q3 unchanged. General-purpose compressors act directly on AS01.

The frame code saves only a few hundred bytes on a learned checkpoint. General-purpose compression saves more. All four alternatives restore the inference file first. The smaller archive size has no effect on the predictions or the size of the restored model. [Per-file sizes](results/m1/as-archive.csv)

## Lossless reuse on Qwen3

We separately asked whether a learned codebook could reduce storage for the actual [AU worker](AU.md) without changing its weights. The 151,936 × 1,024 Q5_K vocabulary uses 106,962,944 bytes including the scale and minimum fields. The [codec](code/as_head.hpp) learns a canonical Huffman code from all five-bit values in that matrix or from adjacent pairs within 32-value groups. It retains all 16 metadata bytes per 256 weights. The code-length table, offsets and padding are included.

| Host | Rows per group | Encoding | Head bytes | Decode tokens/s | Total ms | Speed vs direct |
|---|---:|---|---:|---:|---:|---:|
| Pi 4 | 64 | Direct | 106,962,944 | 12.49 | 3537.28 | 1.000× |
| Pi 4 | 64 | Single | 105,222,179 | 2.20 | 15499.07 | 0.174× |
| Pi 4 | 64 | Pair | 104,601,829 | 2.63 | 13169.84 | 0.216× |
| Pi 4 | 16 | Direct | 106,962,944 | 12.79 | 3430.63 | 1.000× |
| Pi 4 | 16 | Single | 105,253,788 | 5.84 | 6448.99 | 0.502× |
| Pi 4 | 16 | Pair | 104,633,418 | 6.31 | 5974.75 | 0.546× |
| M1 Max | 64 | Direct | 106,962,944 | 154.49 | 286.15 | 1.000× |
| M1 Max | 64 | Single | 105,222,179 | 4.65 | 6956.18 | 0.030× |
| M1 Max | 64 | Pair | 104,601,829 | 8.19 | 3984.33 | 0.053× |
| M1 Max | 16 | Direct | 106,962,944 | 150.36 | 291.03 | 1.000× |
| M1 Max | 16 | Single | 105,253,788 | 17.08 | 1953.97 | 0.113× |
| M1 Max | 16 | Pair | 104,633,418 | 28.16 | 1214.55 | 0.187× |

**The 16-row pair code saved 2,329,526 bytes** after all offsets, code lengths and padding. This is 2.18% of the vocabulary or 0.666% of the whole GGUF size if all other bytes were held fixed. The same packed bytes were counted on both hosts. This path lost all six paired decode comparisons to direct reuse on each machine. Use the direct AU kernel for interactive inference.

The [initial 64-row trial](results/as-head64.csv) decoded four times as many rows as the kernel needed. The vocabulary callback consumed 16 rows per call. The [follow-up](results/as-head.csv) aligns groups with that request size and pays for the larger offset table. Each encoded path verifies the restored bytes of the entire matrix before inference. The two-thread benchmark then runs eight short prompts with four greedy tokens each. Every verification pass checks 4,861,952 logits per alternative against direct AU and each timed pass checks every generated ID. All six path orders occur once. Decode throughput excludes the first token of each request. Total milliseconds include prefill.

Sizes count the actual contents of the model-specific arrays. The representation is chosen by the executable. The decoder additionally needs a 512-byte or 32,768-byte lookup table and one scratch group per active callback. The benchmark keeps the original GGUF and both encoded alternatives. It measures the cost of restoring the weight stream inside the complete model. It does not produce a smaller GGUF or demonstrate a reduction in peak process memory. [Pi setup and checks](results/pi4/as-head-setup.csv) · [Mac setup and checks](results/m1/as-head-setup.csv) · [Pi timing](results/pi4/as-head.csv) · [Mac timing](results/m1/as-head.csv)
