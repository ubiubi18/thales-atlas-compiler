# AU · Reuse the Qwen3 vocabulary and size the context to the requests

**The earlier shared CPU path gained another 23.5% in paired decode throughput on the Pi 4 at four requests and 23.9% on the M1 Max at eight.** The same configurations improved by 16.5% and 19.1% respectively when prefill was included. Every checked output matched stock on the same host. On a separate short group, reserving fewer positions reduced peak worker RSS by 49.6% on the Pi and 44.0% on the Mac.

[Build the cache worker](#build-and-run-locally) · [Local interface](LOCAL.md) · [Host configuration](REPRODUCE.md#recorded-hosts) · [Attribution](NOTICE.md)

**Follow-up.** [AU2](AU2.md) compares the original adaptive cache worker below with CPU-specific kernels, a second thread budget and optional prefix retention across consecutive requests.

## Full model with a fixed 4,096-position context

| Host | Requests | Stock | Prior shared | One row at a time | Selected | Decode vs prior | Wins | Total vs prior |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pi 4 | 1 | 5.66 | 6.57 | 6.95 | 6.95 | 1.079× | 8/8 | 1.069× |
| Pi 4 | 4 | 7.04 | 9.47 | 10.67 | 11.85 | 1.235× | 8/8 | 1.165× |
| Pi 4 | 8 | 7.41 | 10.16 | 11.31 | 11.91 | 1.166× | 8/8 | 1.113× |
| M1 Max | 1 | 76.76 | 81.56 | 82.91 | 82.91 | 1.019× | 8/8 | 1.018× |
| M1 Max | 4 | 83.96 | 106.77 | 108.20 | 126.16 | 1.181× | 8/8 | 1.129× |
| M1 Max | 8 | 87.50 | 117.34 | 119.40 | 145.22 | 1.239× | 8/8 | 1.191× |

Rates are **median aggregate decode tokens/s**, excluding the first token of each request. Total ratios include prefill. The one-row control uses the new kernel for one input at a time. At one request this is also the selected path. [All timings](results/au-summary.csv) include first-token and total latency. [Paired results](results/au-paired.csv) separate the effects of updating the row kernel and sharing it between requests.

With four and eight requests, the new implementation beat stock by **1.688× and 1.604×** on the Pi and **1.504× and 1.676×** on the Mac. Those ratios also include the earlier IQ4_XS optimization. Against the new single-row control, using several inputs together yielded **1.123× and 1.051×** on the Pi and **1.184× and 1.216×** on the Mac. The four-input comparison includes the cost and benefit of rearranging the activations. None of the single-request gain comes from sharing weights across requests.

On the Pi, four and eight prompts delivered nearly the same aggregate throughput. Use four for a shorter wait per group when there is a queue. On the Mac, eight made better use of the CPU. These observations cover the tested short prompts and equal output limits.

## Short requests and memory

The opt-in `cache` worker starts with 256 positions. It validates the whole group, sums prompt tokens and adds each output limit minus one. The final prediction never feeds back into the model. When that upper bound exceeds the current capacity, the worker frees the empty context and builds a new one rounded up to a multiple of 256 before prefill. It keeps the largest allocation reached until exit. A long request can therefore reduce later savings.

| Host | Prior shared, MiB | New kernel, fixed, MiB | New kernel, adaptive, MiB | Reduction vs fixed new kernel |
|---|---:|---:|---:|---:|
| Pi 4 | 848.1 | 848.0 | 427.2 | 49.6% |
| M1 Max | 955.4 | 956.7 | 535.6 | 44.0% |

The checkpoint specifies 28 layers, eight key/value heads and 128 elements per key and value. With the [pinned runtime’s FP16 defaults](https://github.com/ggml-org/llama.cpp/blob/ef5421c58de4dc8a16d43b920701f5e83589621c/src/llama-context.cpp#L4844-L4845), one position takes `28 × 8 × (128 + 128) × 2 = 114,688` bytes of KV payload. Reserving 3,840 fewer positions accounts for **420 MiB** of the observed difference. The vocabulary optimization affects compute time. The smaller context accounts for almost all the memory reduction.

These are [median peak resident sizes](results/au-memory.csv) for fresh C++ workers. The [memory probe](code/au_memory.py) runs each mode twice in mirrored order. Each process handles one warm-up followed by the same eight prompts, 44 input tokens and 104 generated tokens with limits from 20 down to 6. Every returned result matched. The operating system reports peak RSS via `getrusage` for the worker alone, including model pages, context and runtime allocations. These are short-group observations. They exclude the Python client and do not estimate the cost of a long session.

[Boundary checks](code/au_capacity.cpp) use 10, 256, 257 and 13 requested slots, verifying growth from 256 to 512 and retention at 512. The adaptive worker matched 6,989,056 logits and every output ID from fixed stock per machine. [CLI checks](code/au_worker_test.py) cover output limits that shrink an active batch, UTF-8, recovery after malformed JSON and a rejected 257-token prompt, and a valid 257-token group requiring two prefill calls.

### Matched 256-position confirmation

| Host | Requests | Prior shared | Selected | Decode vs prior | Wins | Total vs prior |
|---|---:|---:|---:|---:|---:|---:|
| Pi 4 | 1 | 6.57 | 6.70 | 0.993× | 3/4 | 0.997× |
| Pi 4 | 4 | 9.71 | 11.58 | 1.197× | 4/4 | 1.137× |
| Pi 4 | 8 | 10.07 | 12.24 | 1.203× | 4/4 | 1.141× |
| M1 Max | 1 | 80.37 | 81.05 | 1.009× | 3/4 | 1.008× |
| M1 Max | 4 | 105.75 | 125.72 | 1.191× | 4/4 | 1.133× |
| M1 Max | 8 | 117.34 | 146.10 | 1.245× | 4/4 | 1.190× |

This [separate comparison](results/au-resident.csv) uses the smaller context on both sides. All groups here fit at startup. The four matched trials per size measure a warm worker and exclude the one-time cost of growing it. With four and eight requests all matched trials favored the new path. Single-request results were close to parity, including a slight slowdown on the Pi. There is no consistent single-request speed advantage across the two context settings.

## How reuse works

The tied vocabulary is one of 197 quantized matrices in the [same Qwen3-0.6B-Base checkpoint](../qwen-pi/compact/README.md). Its 151,936 rows have 1,024 weights and take 704 bytes each, including scales. This is **106,962,944 bytes**, or 31.13% of all quantized matrix bytes. The earlier [AL path](AL.md) accelerated the IQ4_XS body. Each output row still needed a Q5_K dot product for every active input.

The [NEON kernel](code/au_head.hpp) unpacks 32 weights at a time and uses them across active inputs while they are in registers. Every input keeps its own accumulator, scale and correction. The four-input panel also places each group of 32 activation bytes beside the corresponding group from the other requests. No second copy of the vocabulary is stored. The eight-input path skips this interleaving.

For eight equally long requests the measured hook coverage corresponds to **one** row traversal per step instead of eight in the one-at-a-time control. That changes the logical weight volume for one step from 855,703,552 to 106,962,944 bytes. Adjacent reads may already hit cache. The counters record algorithmic row visits during verification. We have no hardware measurement of DRAM traffic or power savings. The 349,791,712-byte GGUF and its quantization stay unchanged.

## Controls and verification

1. **Isolate the head.** [Replay](code/au_screen.cpp) uses genuine Q8_K activations from eight prompts and every vocabulary row. Each single-thread alternative has one warm-up and six timed trials per eligible group size. The native reference calls the pinned ggml vector dot product. The screen also checks extreme synthetic data, nonzero offsets and incomplete groups. Every output is compared byte for byte. The scratch field reports the input structure size per chunk, exclusive of stack frames and spills.
2. **Choose layouts.** [Selection](code/au_choose.py) uses median replay time among candidate kernels. Native stays an external control. Both machines chose `row`, `panel4` and `joint8` for one, four and eight requests. This screen uses different prompts from the [full-model tests](code/au_live.cpp).
3. **Time full generation.** The same private b13467 CPU build runs stock with both callbacks off, the prior shared IQ4_XS path, that path plus the Q5_K single-row control, and that path plus the other selected layout. At one request both new controls are single-input paths. Two prompt sets use four balanced orders each, giving eight matched trials per comparison. The first run of each method and set is a verification pass outside the timing sample. The 256-position confirmation uses the same inputs and two alternating orders per set for the prior and selected paths.
4. **Check outputs.** Each capacity series compares **51,050,496 FP32 logits per alternative per host** with same-host stock across 336 greedy decisions. Every timed repetition checks token IDs and stop flags. All comparisons must pass before a run completes. The traces and per-row counters are collected only in verification. Timed rows repeat the coverage counts for their matching method and input. Agreement applies to this quantized checkpoint and the measured workloads.
5. **Account for time.** One request generates 24 tokens. Four and eight generate 12 each. Decode tokens/s excludes the first decision of each request. Total time includes logical cache reset, prefill, first decisions and subsequent decoding through the last active request. The model timer excludes startup, tokenization, detokenization, pipe traffic and reference checks. Each ratio is the geometric mean of within-round baseline time divided by candidate time. Trials reuse prompts. Host scheduling, the shared Pi and the small samples limit generalization.

## Single-thread vocabulary replay

| Host | Inputs | Native ms | One-row ms | Selected | Selected ms | Input scratch bytes |
|---|---:|---:|---:|---|---:|---:|
| Pi 4 | 1 | 72.10 | 48.41 | row | 48.41 | 112 |
| Pi 4 | 4 | 283.55 | 200.38 | panel4 | 143.11 | 4432 |
| Pi 4 | 8 | 551.26 | 388.11 | joint8 | 269.92 | 672 |
| M1 Max | 1 | 6.05 | 5.69 | row | 5.69 | 112 |
| M1 Max | 4 | 23.58 | 22.75 | panel4 | 11.30 | 4432 |
| M1 Max | 8 | 47.23 | 45.30 | joint8 | 19.21 | 672 |

[All candidate layouts](results/au-screen.csv) · [Pi 4 fixed trials](results/pi4/au-live.csv) · [M1 Max fixed trials](results/m1/au-live.csv) · [Pi 4 adaptive trials](results/pi4/au-resident.csv) · [M1 Max adaptive trials](results/m1/au-resident.csv)

## Build and run locally

Use a fresh scratch directory per host. Follow [Qwen3 inputs](REPRODUCE.md#qwen3-inputs) and keep that shell open. The pinned Qwen3 base model, headers and runtime must already be in place. The build modifies a scratch copy of ggml only. The optional callbacks have one owner per process and change between completed decodes.

```bash
set -euo pipefail
pin=ef5421c58de4dc8a16d43b920701f5e83589621c
mkdir -p al-src raw
git init -q local-src
git -C local-src fetch -q --depth 1 https://github.com/ggml-org/llama.cpp.git "$pin"
git -C local-src archive "$pin" ggml | tar xf - -C al-src
python3 -B kit/code/au_backend.py
bash kit/code/batch_backend.sh
bash kit/code/batch.sh --local
bash kit/code/au.sh worker
python3 -B kit/code/local.py --mode cache --max-tokens 12 'The old lighthouse' 'Behind the door'
```

For repeated groups use `--interactive` or `--jsonl` as in [the local runner](LOCAL.md). The default worker still uses the earlier shared implementation. The AU worker selects the single-row kernel at one request, a four-input panel for two to seven, and the eight-input kernel at eight. Each call handles tails of four, two and one as requests finish. The workers use the same token limits and two CPU threads. Cache mode leaves common-prefix sharing disabled.

## Repeat the measurements

On the Pi, run the following in a shell started at nice level 10. Run only one benchmark at a time. The screen selects layouts before generation. The archived results use the same choices on both hosts. The worker's compiled choices stay fixed even if the screen on another machine produces a different ranking.

```bash
bash kit/code/au.sh screen >raw/au-screen.csv
read -r one four eight <<<"$(python3 -B kit/code/au_choose.py)"
bash kit/code/au.sh live "$one" "$four" "$eight" >raw/au-live.csv
python3 -B kit/code/au_worker_test.py >raw/au-worker.info
bash kit/code/au.sh capacity >raw/au-capacity.csv
python3 -B kit/code/au_memory.py >raw/au-memory.csv
bash kit/code/au.sh live "$one" "$four" "$eight" --resident >raw/au-resident.csv
```

Each host writes six files. [Archived data checks](REPRODUCE.md#audit-the-archived-data-without-downloading-a-model) regenerate the summaries from the [Pi 4](results/pi4/) and [Mac](results/m1/) records with [au_summary.py](code/au_summary.py). The recorded layout choices are part of the audit. Model files, prompt-derived activation buffers and logits stay local.
