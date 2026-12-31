# Bit-exact KV prefix sharing

If 16 prompts start with the same passage, the reader can process that passage
once. It stores one copy of the keys and values (KV) for the shared tokens.
Each stream gets its own continuation. All checked logits and token IDs matched
the integer baseline.

On an **Apple M1 Max with 32 GiB**, 16 identical 512-token prompts saved
**2,160 MiB of KV memory**. The time saved depended on how much text matched.

| Common tokens out of 512 | Separate caches | Shared prefix | Paired speed ratio | KV saved |
|---:|---:|---:|---:|---:|
| 512 | 47.061 s | 3.352 s | 14.041× | 2,160 MiB |
| 256 | 47.049 s | 26.428 s | 1.780× | 1,080 MiB |
| 0 | 47.065 s | 47.063 s | 1.000× | 0 MiB |

These are warm, full-reader medians through **four returned IDs per stream**
on synthetic prompts, using the same fitted Qwen3-4B-Base integer reader.
With identical prompts, the reader processed 512 input positions instead of
8,192. The three subsequent decode steps took 424 ms and 418 ms respectively.
Most of the gain came from processing the prompt, so long answers will see
a different ratio.

[Per-request counters](results/requests.csv) · [All 40 comparisons and intervals](results/summary.csv) · [Metal kernels](kv.metal) · [Scheduler](kv.hpp)

[CUDA implementation and two-GPU verification](../cuda-kv/) use separate synthetic inputs. NVIDIA hardware results are pending.

## Run it

With Python 3.10+ and a C++17 compiler, run these commands from the repository
root. They verify the recorded statistics and check 400 schedules. For
statistics alone use `python3 -B replay.py` from this directory.

```sh
cd reproduce/shared-kv
python3 -B run.py
```

On Apple Silicon with Xcode and Metal, compare the kernels to a signed 128-bit
reference, then benchmark one attention layer. The arguments are stream count
(2–16), input length (1–768) and shared length (0 to the input length).

```sh
python3 -B run.py --metal
python3 -B run.py --bench 16 512 256
```

The kernels, standalone scheduler and benchmark run without weights.
[Replay](replay.py) rebuilds the statistics from counters. Repeating the
full-reader timings or generating the original predictions would require
the separate reader and fitted checkpoint.

## How sharing stays exact

1. Start a fresh batch with the same immutable reader, adapter state,
   generation and position zero. Stop at the first differing token ID.
   Later matches never extend the prefix. There is no cross-model reuse,
   session persistence or SSD traffic for the KV cache.
2. With `B` streams, `N` inputs, `K` outputs and prefix length `P`, capacity
   per stream is `C = N + K − 1`. The last ID is returned without feeding it
   back. Allocate `P + B × (C − P)` slots. Position `i` of stream `j` uses
   slot `i` before the cut and `i + j × (C − P)` afterwards.
3. Prefill the shared part once. If it covers the whole prompt, copy the first
   logit row and selected ID to the other streams. Keep every generated slot
   private, even if the generated IDs agree.
4. For each query, find **one maximum across the entire causal context**.
   Use the same Q20 mass table on both sides, accumulate a common denominator
   and signed 64-bit weighted sums, then divide once per channel. Halfway
   cases round away from zero. Independently rounding two means can change
   a prediction.

<details>
<summary>Integer bounds and rounding</summary>

Scores use the original integer reductions. For a score gap `g`, the mass
index is `min(18432, (g + 2) >> 2)`. The table starts at 1,048,576. The
maximum score guarantees a positive denominator. At 1,152 positions the
denominator is at most 1,207,959,552. With symmetric signed 32-bit values,
the absolute numerator stays below 2⁶². The [test harness](metal.mm)
rebuilds the table by integer recurrence and checks overflow flags.

</details>

## Standalone attention benchmark

[Five paired rounds per example](results/prefill.csv) after one warm-up pair.
The harness supplies synthetic projected queries, keys and values and
synchronizes after each dispatch. It times score computation and attention
during prefill. Allocation, input generation and comparison of every output
are outside the timer. The benchmark omits the other network layers and
token generation. Each row below is a separate example on the same Mac.

| Streams × tokens | Shared tokens | Separate median (µs) | Shared median (µs) |
|---|---:|---:|---:|
| 4 × 12 | 6 | 768 | 1,164 |
| 16 × 512 | 512 | 235,474 | 14,834 |
| 16 × 512 | 256 | 203,776 | 159,166 |
| 16 × 512 | 0 | 203,729 | 203,286 |

The tiny case used 30 slots instead of 48 but required two dispatch
pairs instead of one. Sharing was slower in all five rounds.

## Evidence and limits

**Correctness.** The two KV paths contributed 640 warm requests, 10 cold
requests and 86 paired diagnostic traces, including six boundary cases.
The traces compared **428,459,520 integer logits** byte for byte across
generation steps. The unchanged standalone reader supplied the expected
IDs and final logit digest. All **27,944 checked IDs** matched. There were
zero reported saturations. These tests establish numerical agreement on
the checked inputs. They do not measure language quality.

<details>
<summary>Pairing, memory counters and compiled-code checks</summary>

**Full reader.** The grid covered 1, 4, 8 and 16 streams at 12, 128, 512
and 768 inputs. Each case used two fresh processes with different synthetic
inputs. After a correctness pass, each process ran five randomized pairs
at the two shorter lengths and three at the longer lengths. All 192 pairs
with a shared prefix favored sharing. Unrelated requests were essentially
unchanged at 16 × 512. The 95% interval there was 0.999805–1.000391×.

The timer starts at request submission and ends after the client parses
all IDs. The internal first-token timer includes allocation and prefill.
The whole batch returns together. Ratios are medians of paired
separate/shared times, in parts per million. Intervals use 5,000 resamples
of launches, then paired rounds within each sampled launch. Two launches
limit generalization. Rates are thousandths of a token per second and count
logical tokens, including reused input.

In the request CSV, `b,n,p,k` mean streams, inputs, common length and
outputs. `cut` is the actual shared length. `order` gives the relative order
within the pair. `trace` rows are untimed for the comparison. `elapsed_ns`
records startup through parsed IDs for cold runs only. Times use nanoseconds.
Memory counters use bytes.

**Memory.** Each slot holds 36 layers × 2 tensors × 1,024 coordinates × 4
bytes. For 16 identical 512-token prompts and **one output** per stream,
allocated KV fell from 2,304 to 144 MiB (93.75%). Metal buffer lengths,
allocated backing and the device allocation change agreed. With four
outputs, three additional private positions per stream leave the absolute
saving unchanged. These are KV savings only. The weights stay the same.
Fresh-process rows include startup without flushing the OS file cache.
Process memory counters overlap and warm peaks include earlier allocations.

[Original oracle counts](results/oracle.json) include 896,768 scores,
1,507,328 attention outputs and 16,384 signed ties. The standalone check
repeats these attention cases at 23 lengths with four and eight SIMD groups.
It also checks causal masking and the first-ID copy. The original argmax
test used the full reader.

**Compiled code.** On macOS 27.2.1 with Xcode 27.2, the four [G13S kernel
text hashes](results/kernels.csv) matched the corresponding kernels in the
measured archive. The optimized and linked Metal IR checks and the inspection
of 1,341 archived instructions found no floating-point arithmetic. This is
build-specific evidence. We did not record a hardware execution trace.

</details>

The earlier [CPU prefix test](../arm-atlas/LOCAL.md#does-sharing-the-prompt-help)
changed some predictions. Its results remain separate. The
[llama.blood kernels](https://github.com/Heman10x-NGU/llama.blood/tree/e1f0a9469ee5d26ac872cab94aac4081ac6d004b/src/kernels)
informed the scheduling design only. All attention arithmetic here is integer.
