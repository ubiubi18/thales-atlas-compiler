# AJ · How much work fits into a second?

Both hosts use the same compact Qwen3-0.6B-Base GGUF and the b13467 CPU backend. The two-thread end-to-end control runs a warmed context on two different prompts in six rounds. It processes each prompt and then runs 23 more forward evaluations to produce exactly 24 greedy IDs. The decode timer excludes the first ID. It includes the greedy maximum over the vocabulary. Startup, logit verification and model loading stay outside the timer.

[Rates and limits](results/aj-summary.csv) · [Scaling and working sets](results/aj-sweep.csv) · [Unpacking cost](results/aj-lookup.csv)

## How to read the estimate

1. Walk the runtime tensor map. Count each distinct two-dimensional weight matrix once, including the tied table used as the output projection. Count its actual storage including quantization metadata. This is a one-pass weight-traffic model for a single new token. It omits vectors, KV reads and writes, activations, scale computation, attention over the cache, runtime overhead, extra loads and cache hits.
2. Use the median read rate of a 192 MiB XOR reduction across disjoint chunks. Use eight independent register accumulators to measure FP32 FMA and an integer primitive (SDOT on the Mac and widening SMLAL on the Pi). Multiply-add counts as two operations. The integer probe measures issue rate, with modular accumulation. These are separate microbenchmarks. They do not execute the full mixed-precision kernel.
3. Divide read bytes/s by matrix bytes and integer ops/s by twice the matrix parameter count. Take the smaller as an optimistic single-stream reference in tokens/s. The reported percentage divides measured stock decode by this reference. It is an empirical proxy sensitive to core assignment, system load and stream design. It does not establish a hardware peak, bottleneck attribution or the percentage of performance still available.
4. For fixed layer-24 inputs compare the native and previously published IQ4_XS kernels. Verify each FP32 output byte. The matrices are hot and the timed inner loop excludes Q8 conversion. Those results cannot be interpreted as streaming the whole model. Worker creation is excluded from all synthetic rates. Scheduling and release overhead remain included.

## Memory and lookups

A one-thread sweep compares 16 KiB, 256 KiB, 2 MiB, 16 MiB and 192 MiB. The Pi rejected unprivileged cache-event access and the Mac did not expose counters in this setup. We left permissions unchanged. These rates are a working-set proxy only.

The lookup test uses actual IQ4_XS codes and a Q8 activation from layer 24. It compares a packed table lookup plus signed dot with the same signed arithmetic using pre-expanded codes, on 256 and 98,304 groups of 32 products. The expanded code array is twice as large. Scale handling and one-time expansion are excluded. Both paths must agree exactly on the integer checksum. The timing difference combines memory traffic and unpacking cost.


## Sensitivity to context length

The [cache audit](code/kv.cpp) reads the key and value matrix dimensions for every layer and checks the backend defaults. Both hosts use 28 layers, eight key/value heads of width 128, and FP16 for both caches. Each retained token adds 114,688 bytes (112 KiB). We obtained these dimensions from the same model in a separate read-only check after the timing runs.

In the 23 measured decode steps, the two 12- and 13-token prompts give an average of 24.5 visible positions. One full read of those positions plus one write adds 2,924,544 logical bytes per step, 0.85% of the weight count. Including this term lowers the read-rate estimate to 8.56 tokens/s on the Pi and 189.75 on the Mac. At 4,096 visible positions this term alone would be about 470 MB. The long-context entry is a sensitivity calculation. The AJ runner has a 256-position context and the AL runner shares 4,096 positions among sequences. Backend padding, head reuse and cache hits can change physical traffic substantially.

[Recorded Pi configuration](results/pi4/aj-kv.csv) · [Recorded Mac configuration](results/m1/aj-kv.csv) · [Logical cache traffic](results/aj-cache.csv)
