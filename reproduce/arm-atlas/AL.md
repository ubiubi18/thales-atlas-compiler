# AL · What can be reused across independent inputs?

The test separates a mathematical identity, a matrix benchmark and a complete model measurement. Every batch contains distinct inputs. The input projections for one sequence cannot be silently reused as the values for another sequence.

## The exact directions in IQ4_XS

Each byte contains two indices into a fixed signed codebook. Let the two decoded integers be a and b. For the directional representation, factor out the signed greatest common divisor k so that (a,b) = k(u,v), where u is positive. The point (u²,uv)/(u²+v²) lies on the circle with diameter from (0,0) to (1,0) and has slope v/u. We keep the exact integer direction. The code never evaluates angles during inference.

For the 256 possible bytes this gives **241 directions**. Just the 16 equal-weight pairs reduce to one shared diagonal. For each activation pair (x,y) the value ux+vy can be looked up and scaled by k. A Cartesian control stores all 256 pair values with no direction index or multiplier. The geometric table cuts the number of input-specific entries by 5.86%. It adds 256 one-byte indices and 256 signed 16-bit multipliers in this implementation. The original weights stay packed. This changes temporary work, without reducing the GGUF.

[Actual checkpoint counts](results/m1/al-occupancy.csv) cover 179 IQ4_XS matrices on the Mac. For every matrix and fixed pair of activation positions, we count how many byte values and how many reduced directions occur across the output rows. In 203,948,032 weight pairs we observed 31,355,443 distinct byte uses across those positions and 29,593,122 distinct direction uses. An ideal table that skipped every unused entry would therefore cut its own projection count by 5.62% over an equally sparse Cartesian table. The timing experiment below uses full tables so it does not charge either method for building sparse indices. The ideal reduction concerns table construction only.

## Matrix replay

[Raw Pi results](results/pi4/al.csv) · [Raw Mac results](results/m1/al.csv) · [Medians](results/al-matrices.csv)

We captured one gate input and one down input at layer 24 for each of 32 different Qwen3 prompts. The timed region starts with the Q8_K activations available. It includes all activation-specific table builds, scaling and accumulation. Each result must agree byte for byte with the native serial backend. One worker, six rounds, shuffled order followed by reverse order. A measurement is the mean over three passes for batches 1 and 2, otherwise one full pass. The median is taken over six measurements.

| Path | Work |
|---|---|
| stock | Native serial IQ4_XS row dot products |
| direct | Prior AG on the Pi and the selected SDOT kernel on the Mac |
| solo | One sequence at a time using the same loop structure as the shared routine |
| shared_decode | Unpack one 32-weight group into registers and reuse it across up to four input vectors |
| cartesian | Build 16 × 256 values for each group per input, then look up each packed byte |
| thales | Build 16 × 241 values for each group per input, select directions and multiply by the signed scale |

Table scratch is provisioned for the larger 256-entry case so the two tables share the same allocation. Both are rebuilt for each activation group. All accumulation before floating-point scaling is exact within the signed integer bounds of this codebook.

## Full Qwen3 graph

[Results](results/al-summary.csv) · [Pi trials](results/pi4/al-batch.csv) · [Mac matched CPU trials](results/m1/al-batch.csv) · [Mac batch-32 default dispatch](results/m1/al-default32.csv)

An isolated ggml CPU build accepts a callback for compatible two-dimensional IQ4_XS by Q8_K operations only. The original implementation remains the fallback. The benchmark changes the callback between synchronous runs with one owner. It must never be changed during another inference. The selected kernel only processes the row and column range assigned by ggml. The rest of the model runs normally. Both raw lookup tables stay in the matrix experiment because of their high cost.

The four full-graph paths are the stock CPU implementation, the direct row kernel, the one-input control and shared two- or four-input tiles. The last two use the same arithmetic and structure. Comparing shared to solo best isolates the effect of sharing. The earlier Pi Q4_K and Q6_K replacements are disabled here to keep the graph comparison specific to IQ4_XS.

Two worker threads, one model, 32 independent sequence IDs and a unified KV cache. All sequences start with a short, equal-length numbered prefix. We reset only the suffix, append the same three known tokens per sequence and read each top prediction. This is teacher-forced decode with real attention and all layers active. A higher aggregate tokens/s can include a longer step per user. It does not measure free-running completion quality or an end-user service's request latency.

Each batch size gets an untimed verification pass for all four paths. All three full logit arrays must be identical to stock for the corresponding batch. Each of four measured rounds checks the top IDs. Timers include the forward calls and greedy maximum, excluding prefix evaluation, context reset, verification and batch construction. The four modes rotate through all four timing positions. Hook counters in the CSV come from the verification pass. They are repeated on timing rows for reference.

On macOS the pinned CPU runtime normally routes eligible 32-column multiplications through BLAS. At batch 32 the custom hook was unused under normal dispatch. We measured this separately, then used ggml's public unregister function before model initialization in the private CPU comparison. This change only lasts for that process. Numerical equality is checked within each configuration, with no assertion of equality between BLAS and quantized CPU execution.

## Four autonomous completions

[Paired comparisons](results/al-greedy.csv) · [Pi trials](results/pi4/al-greedy.csv) · [Mac trials](results/m1/al-greedy.csv)

The follow-up uses four different natural-language prompts. Each sequence picks its own greedy next token for 16 positions, with no supplied suffix. Each run uses the normal prompt path, followed by either stock, solo or shared CPU decode. The timing for all 60 subsequent IDs is aggregated across the four requests. The whole timer includes the 42-token prefill, initial predictions and decoding. We exclude prompt tokenization and text rendering. GPU layers remain disabled. The Mac uses normal backend dispatch here, including BLAS where eligible.

One correctness pass per path compares all 64 × 151,936 logits to stock. The timed rounds use all six permutations of the three implementations, check all 64 predicted IDs and reject early stop tokens. We report the median aggregate token rate and geometric mean of paired time ratios. The solo-to-shared contrast isolates the benefit of reusing the unpacked groups across inputs. The stock-to-shared contrast also includes changes in the CPU kernel and chunk traversal. The distinction matters when attributing gains.

The [optional demo](code/four.cpp) reuses the same private CPU backend with four user-supplied prefixes and up to 32 new tokens per prefix. The stock path handles a single remaining sequence. This is a fixed-model research program with one inference owner and no service or network interface.

The [paired intervals](results/al-greedy-paired.csv) use all 6⁶ ordered resamples of the complete timing rounds. Each resample retains the paired implementations. They describe the sensitivity to these six rounds. They cannot capture all variation across workloads or machine load.
