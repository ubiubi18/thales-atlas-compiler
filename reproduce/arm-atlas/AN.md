# AN · Learning with a restricted set of directions

This experiment asks whether deliberately encouraging reuse during training helps a language model. Quality, the bytes of a serialized model and execution time are separate measurements.

[Held-out results](results/an-summary.csv) · [Paired seed comparisons](results/an-paired.csv) · [Actual direction counts](results/an-usage.csv) · [Runtime](results/an-runtime.csv) · [Training log](results/m1/an-training.csv)

## Controls

We trained 30 two-layer causal transformers from scratch. Each of five fixed seeds produced six models. They predict the next UTF-8 byte in 64-byte windows, with tied token and output embeddings, learned positions, four heads, pre-RMSNorm, ReLU feed-forward blocks, residual connections and causal attention. We leave embeddings, positions and normalization gains in FP32. We vary the eight linear matrices, four per block.

| Model | Width | Feed-forward width | Constraint on a pair of input weights |
|---|---:|---:|---|
| dense | 64 | 128 | Independent FP32 weights |
| small | 48 | 116 | Independent FP32 weights, narrower model close in file size |
| thales8 | 64 | 128 | One of eight fixed Thales axes, learned signed coefficient |
| even8 | 64 | 128 | One of eight evenly spaced axes, learned signed coefficient |
| thales2 | 64 | 128 | Two of the eight Thales axes shared by 16 output rows |
| even2 | 64 | 128 | Two of the eight evenly spaced axes shared by 16 output rows |

The Thales axes are normalized versions of (1,0), (12,5), (1,1), (5,12), (0,1), (−5,12), (−1,1) and (−12,5). The even axes use multiples of π/8. A signed scalar supplies the opposite half of each line. These sets are very close geometrically. At the intermediate directions the absolute rotation is about 0.12 degrees. A difference in the last decimal place of a training run is weak evidence.

The dense and all directional 64-wide models start from the same random matrices for each seed. The unconstrained choice maximizes the absolute projection of each initial weight pair. For the two-choice variants, group 16 output rows at a fixed input pair. Choose the orthogonal frame from four options that maximizes the sum of retained squared projections. Each row then selects the better of its two axes. Rescale each row to its original norm once. Direction IDs stay fixed during all updates. Backpropagation trains the signed coefficients, both embeddings and the normalization terms. This is a hard reuse constraint. Training uses reconstructed matrices and ordinary PyTorch operations.

## Training and evaluation

* Training ran on the M1 Max CPU using four threads, PyTorch 2.8.0 and deterministic algorithms. The Pi runs the native CPU inference check on the resulting models. The same data order is verified by a per-seed hash across all six architectures.
* The corpus is [WikiText-2 raw v1](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1). We joined rows with a single newline and encoded them as UTF-8. Each source Parquet file is hash-checked. The train, validation and test splits contain 10,951,562, 1,148,007 and 1,292,013 bytes after conversion.
* Per model, 4,096 updates of 16 windows × 64 positions give 4,194,304 training observations. Window starts are sampled with replacement on the training split. AdamW uses β=(0.9,0.98), decay 0.01, gradient clipping at norm 1, 128 warm-up steps and a cosine learning-rate schedule with maximum 0.003. Every 512 updates we report bits per byte on a fixed 65,536-target validation segment. The step count is fixed. There is no test-based checkpoint selection.
* The final test uses all 1,291,968 next-byte targets in complete windows. The context resets every 64 positions. Bits per byte is mean negative log probability in base two. Lower is better. Top-1 byte accuracy is the proportion of correct next bytes. We report the mean and sample standard deviation over five seeds. The paired table resamples whole seeds with replacement, enumerating all 5⁵ ordered resamples. Ranges are descriptive. This small, single-corpus study cannot establish transfer to Qwen.
* The five seeds use the same test split, which has also been used in prior unrelated evaluations. Do not treat the five scores as five independent datasets or compare byte metrics directly with Qwen tokenizer perplexity.

## Storage

All sizes include a 28-byte header, token and position embeddings, normalization gains and all linear parameters. Each directional file includes a 64-byte FP32 axis table. The eight-axis file packs three bits per pair, followed by one signed FP32 coefficient per pair. The two-choice format uses one two-bit frame ID and 16 single-bit selections for each group of 16 pairs, followed by the coefficients. The group IDs therefore cost 1.125 bits per pair. Tensor shapes are fixed by the header.

We also evaluate post-training conversions of the dense reference. They store the linear maps in FP16, symmetric row-wise INT8, symmetric row-wise four-bit codes or projected onto the eight axes after training. The row-wise quantizers use FP32 scales and symmetric ranges −127 to 127 and −7 to 7, respectively. A second comparison stores the directional coefficients as signed row-wise INT8 with FP32 scales. Serialization and decoding happen before scoring. The storage figures refer to complete encoded files. Runtime buffers, training state, external software and KV caches are outside them.

The follow-up dense Q4 control uses one FP16 scale per 16 weights. Its 124,188 bytes are 64 bytes below the two-direction Q8 model. We added this comparison after inspecting the row-wise results because per-row scaling used fewer bytes. It is exploratory. All five seeds are included and the original test split is reused.

## Native inference

The same original 30 checkpoints are evaluated by [a small C++ decoder](code/an.hpp) on each host. It runs one CPU thread, four consecutive 64-byte test windows and one token step at a time with a key/value cache. The test compares all 65,536 FP32 output values for each execution path with PyTorch. Absolute errors must stay below 0.001. Top-1 agreement is reported separately. Slight differences in summation can affect close decisions.

A warm-up and six timed passes balance implementation order. Two-choice models have a third path, local_two. It keeps 16 output accumulators in registers and computes just two projections per group and input pair. This can repeat projections across groups. The three paths use all six orders. The packed path reads coefficient, frame and direction bits directly. It computes eight projections per input pair and selects by index or two-way masks. The two-choice format restricts different frames locally, so its global set may exceed two directions. The expanded control unpacks once and uses ordinary dense SIMD dots. Conversion time is excluded and both representations coexist in the test process. Model bytes are therefore distinct from peak process memory. Throughput is evaluated input bytes per second on known continuations, with no text decoding or sampling.
