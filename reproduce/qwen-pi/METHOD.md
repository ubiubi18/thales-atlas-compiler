# Methods and scope

## O. A mixed model under 380 MB

All three variants use Qwen3-0.6B-Base. Arm supplied the [BF16 reference and its own calibrated Q4_K_M release](https://huggingface.co/Arm/qwen3-0-6b-base-q4-k-m-llamacpp-raspberrypi5/tree/d4fc9e60f94d73c6442dc8ca705c2965b1ead63e). The uniform Q4_0 and mixed conversions were made from the BF16 reference with llama.cpp b13467. We chose the layer policy before evaluating the model. The mixed model uses a common llama.cpp quantization format and an explicit tensor policy. No weights are removed. A generic GGUF file type label can obscure individual tensor choices.

| Tensors | Encoding | Count |
|---|---|---:|
| Attention queries and keys in layers 0, 1, 26, 27 | Q8_0 | 8 |
| Value and feed-forward down projections in all 28 layers | Q6_K | 56 |
| Other quantized weights, including the shared embedding/output table and all gates | Q4_K | 133 |
| Remaining small tensors | FP32 | 113 |

File sizes are decimal MB and include the GGUF metadata and vocabulary. The [build command](code/mix.sh) and [digests](results/models.sha256) identify the model exactly. The mixed checkpoint also received a single-layer trained page adapter at layer 27. That provides the one-swap reference for P. Neither conversion uses an importance matrix. Arm's complete recipe differs in both precision assignment and calibration.

## P. Coordinated swaps

Each gate has 3,072 rows of width 1,024. Q4_K stores 256 weights in 144 bytes with their scales and offsets. Moving 64 whole rows moves nine 4 KiB pages and preserves the quantization metadata. We use 48 blocks per gate. Their starting offsets inside the GGUF are not page-aligned. Each active layer gets a private sealed backing of 1,769,472 bytes shared between four read-only views. The GGUF stays unchanged. All fixed-address operations stay inside benchmark-owned mappings.

Training runs the actual quantized full model on an Apple M1 Max CPU. For each of four arithmetic tasks we use 16 generated training prompts. The objective is average negative log probability of the correct first token over the complete vocabulary. Within a layer, sort blocks by squared weight norm. Form three interleaved groups by rank modulo three. Seeded sampling selects 24 of the 360 possible within-group pairs. We allow no change if every swap makes the objective worse.

We train in the order 27, 26, 24. The winner stays active while training the next layer. This is a greedy coordinated search. It evaluates 288 candidate/task combinations for the three layers plus the unchanged controls and winner checks. The first layer is shared with the one-layer reference. Each adapter bundle stores four tasks in 44 bytes with three gate checksums, four pairs per layer, a format tag and a checksum. The manifests store explicit block indices, so runtime inference needs no norm or neighborhood tables.

The 32 arithmetic tests have one-digit answers. Accuracy counts only the immediate unrestricted next token. A space, a question mark or an explanation is a miss. We also log a restricted digits-only diagnostic. The same small held-out set was used in earlier experiments. It is separate from the training prompts but repeated use makes this an exploratory diagnostic. The Pi uses real Linux mappings. The Mac uses materialized copies. Backend rounding can change near-ties. Within the Pi, four prompts per manifest compare every gate byte and all 151,936 logits to physical copies. Timed peak RSS is taken before allocating those verification buffers. RSS counts shared pages repeatedly.

## S. General quality

All four models, including the adaptive conversion in T, were scored without task swaps on the Mac. The specialized arithmetic adapters have no defined automatic routing rule for unrelated text or MMLU. General scores therefore apply to the base conversions only.

* **MMLU** uses the pinned [cais/mmlu](https://huggingface.co/datasets/cais/mmlu) all configuration. Python seed 19122026 draws 20 questions without replacement from each of 57 test subjects. All five dev demonstrations for that subject precede each question. Subject prefixes are cached, and the previous query is removed before every new item. The most likely of the four single-token answers with a leading space wins. Every model sees the same 1,140 question IDs, option order and token counts. Equal per-subject sampling gives a macro-weighted estimate. This is a sample from the 14,042 available test rows and differs from Arm's published evaluation. The 95% interval uses a normal approximation to the paired mean with within-subject variance and equal subject weights, without a finite population correction. The exact two-sided McNemar p-value uses the discordant questions. No equivalence margin was tested.
* **WikiText-2** uses all 4,358 rows of the [raw test split](https://huggingface.co/datasets/Salesforce/wikitext) joined with newlines. The pinned llama-perplexity executable processed all 583 complete 512-token windows. The first half provides context. It scores 255 targets per full window, 148,665 targets per model, and drops the incomplete tail. Lower perplexity is better. These are comparable within this run. Different text preparation or windows change the absolute value.

## Q. Matching neighborhoods

The same 24-pair budget, three layers, objective and selection procedure are used for each neighborhood. For every block, A and B are the squared weights summed over the first and second halves of its input dimensions. The Cartesian control uses (A,B). The centered Thales coordinates are

```text
x = (A - B) / 2
h = sqrt(A B)
x² + h² = ((A + B) / 2)²
```

These circles share a center and can have different radii. Distance ranking selects the 24 closest pairs among the 1,128 possible pairs. The intersection method instead puts a neighborhood disk around each point, with radius equal to its sixth-nearest distance. Pairs are ranked by intersection area divided by union area. These are intersections of the neighborhood disks. A second fit applies the same disk rule to ordinary Cartesian coordinates. This isolates the coordinate transformation from the choice of neighborhood rule. The pressure to select exactly 24 candidates is identical across Q variants. The no-change option is always retained.

## R. ARM multiplication

The Pi 4's Cortex-A72 supports NEON and lacks the newer integer dot-product extension. The [local kernel](code/neon.hpp) implements Q4_K weights times Q8_K activations without unpacking a whole matrix or adding stored weights. It computes products for 32 values in eight signed 16-bit lanes. Each lane holds four products, bounded in absolute value by 4 × 15 × 128 = 7,680. It accumulates the scaled sums in 32-bit lanes and defers the horizontal reduction. The original FP16 block factors and Q8_K offset correction are retained.

The comparison uses llama.cpp b13467's ARMv8.0 backend with weight repacking disabled. The kernel harness captures real final-layer and vocabulary inputs from four distinct prompts. A matrix pass includes all rows of the gate or vocabulary projection. We compare directly to the CPU backend's own Q4_K vector dot routine, alternating method order. Setup, activation quantization and file loading are excluded from this isolated measure.

The separate full-model driver checks that the new routine is actually called. Only its benchmark executable exports the replacement symbol. Library files, running services and system settings are unchanged. The driver requires bitwise agreement on all 32 full output vectors and checks generated text on every repeated run. Each of three warm configurations is run once in each possible order, one active process at a time. Two CPU threads, priority nice 10, a 13-token story prefix and 24 emitted tokens match the earlier Pi 4 protocol. Decode speed counts the 23 additional evaluations after the first token. Inclusive throughput includes the prompt. Timing excludes model loading and process communication. This is a shared machine. Relative speed and uncertainty are specific to this workload and device.

### Arm transfer control

The first rotation compares stock Arm, stock mixed and optimized mixed. The second keeps the two endpoint configurations and instead measures Arm with the same NEON kernel in the middle slot. This asks whether the optimization also works on Arm's calibrated weights. Changes in system load between rotations make within-rotation differences the relevant comparisons. Each rotation uses all six permutations and verifies stock versus optimized logits for the checkpoint being modified. The source records CPU pressure and available memory after each request. See the [original rotation](results/speed.csv) and [transfer rotation](results/transfer.csv) summaries.

## T. Adaptive model selection

The target is 380,000,000 bytes for a whole GGUF file, including its vocabulary and metadata. Disk size and peak process memory are reported separately. Both calibrated builds use an importance matrix computed by the pinned llama-imatrix on 32 windows of 512 tokens, with 196 recorded matrices. We used the first 1,500 rows of the **validation** split of WikiText-2 for calibration, skipped 100 rows, then evaluated 24 complete 512-token windows from the remaining validation rows for selection. The resulting models use the same BF16 source as O.

The first candidate keeps the fixed per-layer recipe from O. The second uses llama-quantize's estimated error scoring with an internal target of 379,000,000 bytes. It fixes the tied token table to Q4_K. This table had no importance entry. The allocator assigns Q4_K to 128 tensors and Q6_K to 69, leaving 113 small FP32 tensors. The fixed precision baseline and the calibrated versions were eligible under the cap. The Arm checkpoint was scored for context. The lowest eligible validation perplexity selected the adaptive build for testing. [Selection records](results/T-selection.csv) include byte counts and digests.

S and T share exactly the same held-out questions, token counts, test windows and Mac evaluation code. Our earlier experiments had already used the test splits, so repeated project comparisons are exploratory. We use both next-token prediction loss and multiple-choice accuracy because they measure different properties. [Paired question results](results/paired.csv) report uncertainty for accuracy only.

## U. Q6_K multiplication

Each Q6_K block stores 256 weights in 210 bytes. We recover each signed six-bit value from its two packed components and subtract 32 before multiplication. Each narrow lane accumulates two products, bounded by 8,192 in absolute value. We widen the sums, apply the signed scale for each group of 16 and preserve the backend’s floating-point accumulation order. The runtime requires the local functions to have been called. The [isolated probe](code/probe.cpp) uses final feed-forward input vectors and the final normalized hidden state from four prompts.

## V. Output projection

The specialized path applies only inside the mapped 151,936 × 1,024 token table. Each row has four Q4_K blocks. The kernel retains all eight scales in a single 16-bit SIMD register and combines them with narrow partial sums using widening multiply-adds. The narrow sums are bounded by 15,360. There is no shortlist, extra weight table or vocabulary pruning. The isolated control uses the previous local Q4_K implementation. Every row must match before and during the 16 paired measurements.

For the new rotations, each runner writes raw float logits for the 32 arithmetic prompts. The driver requires byte equality to stock for the same file before timing and checks the normalized greedy output across runs. Equality on these inputs does not imply equality between quantizations or guarantee identical outputs for every possible prompt. The Pi trial rows include first-token latency, decode and total milliseconds, decode and inclusive tokens/s, process high-water mark in KiB, completion digest, temperature in millidegrees Celsius and available memory in KiB. The digest covers text after replacing tabs and line breaks with spaces. Hardware and prompt lengths follow R.

The head timings and short generation run disagreed in direction. To check generalization we added an exploratory crossover with eight different raw text prompts. Both executables run twice per prompt in ABBA or BAAB order. Primary statistic for this follow-up is the median across prompts of the ratio of the two per-prompt mean decode rates. We require matching token counts and normalized completion digests. Earlier rotations used the same default story prefix. The follow-up adds the ability to supply a different prompt on stdin.

## W. Larger models

The [pinned 1.7B and 4B inputs](code/transfer.py) are the Qwen team's Q8_0 releases. Both controls and adaptive builds incur another quantization step. They have different training and tokenizer settings from the 0.6B Base experiment. Compare variants within each model only.

For each model, we collect a fresh importance matrix using T’s 32 calibration windows. The calibrated Q4_K_M control sets a size ceiling for the adaptive build. We also cap its target at approximately five bits per weight using the Q8_0 file size and a six-million-byte metadata allowance. The last gate and down projection are fixed to Q4_K and Q6_K to exercise both kernels. We test all three complete models on the Mac with the same first 64 windows of WikiText-2 test (16,320 scored targets). A target is a quantizer input. The CSV records actual file sizes separately.

The Mac captures four final-token activations at the inputs of the last gate and down projections and copies both complete matrices from the locally converted adaptive model. The Pi converts each activation to Q8_K once, runs the stock and local dot products over every row, and checks bitwise identity in each timed pass. Four alternating pairs per input give 16 pairs per matrix on one thread. The measurements exclude loading, copying and activation quantization. They establish matrix-level behavior only. Full-model Pi performance and memory use at these sizes remain unmeasured.

## Final matched comparison

The final rotation uses the same Q4_K and Q6_K implementations for all three 0.6B checkpoints. Arm's token table uses Q8_0, so its vocabulary projection follows the stock path. The earlier mixed model uses Q8_0 in selected attention matrices. The adaptive model covers all quantized matrices with Q4_K or Q6_K. Arm, fixed and adaptive outputs can differ. The exactness checks compare runners on the same weights. The workload is one short greedy completion on a shared Pi 4, with one active request at a time and six measured repetitions per runner. It does not characterize sustained throughput, long contexts, concurrency or Pi 5 performance.
