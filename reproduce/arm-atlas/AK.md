# AK · Selecting a kernel with measured feedback

[Candidate definitions](code/candidates.hpp) · [Search results](results/ak-kernels.csv) · [Full-model measurements](results/ak-summary.csv) · [Matched comparisons](results/ak-paired.csv)

## Candidates

We reused the signed IQ4_XS codebook, integer scales and Q8_K activations from the [previous experiment](../qwen-pi/compact/README.md). Each candidate emits one FP32 output for one row, preserving the original order of block contributions. Four input bytes map to one partial SDOT lane on the Mac. The Pi combines two products per signed lane before widening. Each product sum has magnitude at most 32,512, even for an input of −128.

We compared native CPU dots, the prior AG routine, alternate widening, two or four partial accumulators and prefetches one or two blocks ahead. The Mac also tested four SDOT variants. The CPU executes the new function directly inside the matrix multiplication. No change to the GGUF, vocabulary or adapter state is involved.

## Screening and confirmation

Each candidate passed 1,024 one-block vectors against an independent integer unpacker, including extreme scales, codes and activation bytes. Screening used the gate and down matrices from layer 24, four recorded Qwen3 inputs per matrix and four rounds, with the method order shuffled and then reversed. Four passes contribute to each measurement. Each final matrix result must be byte-identical to the backend's output.

Selection ranks the new alternatives by the geometric mean of the two shape-specific median paired speed ratios over AG. The highest-ranked **new** candidate goes to confirmation even if a control wins. Neither stock nor AG is removed from confirmation. The new input prompts were held out of screening. Confirmation uses ten rounds and eight passes per timing, four new prompts and the same two matrices. It checks which tuning choices transfer to fresh activations on those shapes. Candidate selection and confirmation use a single CPU thread.

## Full generation

Two CPU threads, no GPU, one active sequence. We checked 32 fresh arithmetic prompts against the stock reference for each machine, comparing 151,936 FP32 logits per prompt byte for byte. Timings use two other prompts, a full warm-up, six measured rounds and all six runner orders per prompt. For stable work we evaluate 24 greedy IDs including the first prediction, ignoring stop markers. We hash the entire sequence and check every run. Results exclude tokenization, loading, first-use setup and conversion to text. The 23 forward steps after the first token determine decode throughput.

On Linux the stock executable uses unmodified b13467. Both alternatives retain the earlier Q4_K and Q6_K routines, isolating the new IQ4_XS change in the comparison with **previous**. The OS uses normal symbol resolution within these executables only. On macOS we compiled a private CPU backend at the same pinned revision. All three runners use the same backend with a startup hook that selects the IQ4_XS implementation before loading the model. The stock path retains the original function, and both alternatives leave Q4_K and Q6_K unchanged. Dispatch checks fail if the new path never ran.

Reported rates are medians. For a paired effect, divide baseline time by candidate time within a round and prompt, then take the geometric mean across pairs. The descriptive 95% resampling range reuses entire rounds, retaining the two prompt results together. It enumerates all 6⁶ ordered resamples with replacement. Six rounds on shared machines cannot characterize all sources of variability. An interval crossing 1 is inconclusive.

A separate Mac control uses a longer prompt, 96 greedy IDs and the original release, matched CPU build and selected runner. One untimed run hashes all 14,585,856 logits from the 96 steps per runner. All six runner orders then check token ID digests. This separates the change in CPU build from the change in the dot product. The controlled time spans are separate from AJ.
