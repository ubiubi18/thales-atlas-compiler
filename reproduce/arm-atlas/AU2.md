# AU2 · Faster Qwen3 batches and optional prompt reuse

For the optional Raspberry Pi 4 build and its separate three-way comparison, see [Cortex-A72 tuning](AU2-A72.md).

**Reusing a prompt helped when the questions shared a passage.** With the same AU2 worker, retaining 40 of 70 input positions cut a three-question session from 7.55 to 5.08 seconds on the Pi 4 and from 559 to 399 ms on the Mac. Unrelated requests skipped zero positions. Separately, eight independent requests decoded 19.7% faster on the M1 Max and 1.6% faster on the Pi 4 in the two-thread comparison with [AU](AU.md).

[Run locally](#build-and-run) · [AU baseline](AU.md) · [Hardware](REPRODUCE.md#recorded-hosts) · [Measurements](results/au2-live.csv) · [Notices](NOTICE.md)

## Independent prompts

Both workers loaded the same **349,791,712-byte Qwen3-0.6B-Base** GGUF. Each comparison kept the thread budget, CPU backend, prompt IDs, output limits, greedy selection and 256-position context fixed. No prefix was reused here. The old `cache` worker is AU. The new `cache2` worker is AU2.

| Host | Requests | AU tok/s | AU2 tok/s | AU ms | AU2 ms | Decode | Total | Total wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pi 4 | 1 | 6.93 | 6.98 | 3,339.4 | 3,267.6 | 0.994× | 0.992× | 3/8 |
| Pi 4 | 4 | 11.74 | 11.84 | 4,952.0 | 4,935.8 | 0.995× | 0.994× | 5/8 |
| Pi 4 | 8 | 12.34 | 12.50 | 9,591.3 | 9,402.8 | 1.016× | 1.012× | 7/8 |
| Pi 4 | 8 mixed | 11.15 | 11.73 | 7,677.7 | 7,516.4 | 1.039× | 1.025× | 5/8 |
| M1 Max | 1 | 81.37 | 82.25 | 280.6 | 273.6 | 0.989× | 1.012× | 7/8 |
| M1 Max | 4 | 126.51 | 151.16 | 456.2 | 393.5 | 1.196× | 1.140× | 8/8 |
| M1 Max | 8 | 146.87 | 175.85 | 695.0 | 613.0 | 1.197× | 1.139× | 8/8 |
| M1 Max | 8 mixed | 125.90 | 147.19 | 558.5 | 504.9 | 1.180× | 1.115× | 8/8 |

Rates are median aggregate decode tokens/s across active sequences. Group time is median model time in milliseconds, including reset, prompt evaluation and the first token of each request. It excludes process startup, model loading, hashing, tokenization, detokenization and pipe traffic. The paired columns use the geometric mean of eight within-trial time ratios. Total wins count shorter whole groups. Ratios above 1 favor AU2. A ratio of medians can differ from a paired ratio.

One prompt generates 20 IDs. Uniform groups of four or eight generate ten each. Mixed groups start with eight requests whose limits range from three to ten, for 52 IDs in total. Completed requests leave the batch. We used two prompt sets and four balanced orders per set, after the reference checks. Timed runs compared generated IDs and stopping decisions.

On the Mac, four prompts gained 19.6% in paired decode throughput. With eight, the 19.7% decode gain became 13.9% in throughput including prompt processing. On the Pi, eight equal-length requests improved by 1.2% including prompt processing, down from 7.1% in the pilot. Seven of the eight paired timings favored AU2. With mixed output lengths, five of eight did. The small Pi effect should be treated cautiously. For one or four prompts on the Pi both modes use the same kernels, so the timing differences there are a measure of variation.

## More threads

| Host | Threads | Requests | AU tok/s | AU2 tok/s | Decode | Total | Total wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pi 4 | 3 | 1 | 6.01 | 6.01 | 1.054× | 1.048× | 4/8 |
| Pi 4 | 3 | 4 | 13.28 | 12.57 | 0.941× | 0.943× | 3/8 |
| Pi 4 | 3 | 8 | 14.62 | 14.57 | 1.020× | 1.025× | 6/8 |
| Pi 4 | 3 | 8 mixed | 12.86 | 13.46 | 1.005× | 1.019× | 6/8 |
| M1 Max | 4 | 1 | 132.74 | 137.04 | 1.026× | 1.040× | 7/8 |
| M1 Max | 4 | 4 | 220.88 | 257.12 | 1.167× | 1.121× | 8/8 |
| M1 Max | 4 | 8 | 267.20 | 314.84 | 1.183× | 1.092× | 7/8 |
| M1 Max | 4 | 8 mixed | 225.85 | 260.97 | 1.158× | 1.090× | 8/8 |

The two columns for each comparison use the same number of threads. The [full table](results/au2-live.csv) also gives AU at two threads versus AU2 at the larger budget. That comparison includes the additional CPU resources. The Pi was shared and the benchmark ran at nice level 10. CPU frequency and other workloads can affect short timings. No power measurement was made.

## Peak memory

| Host | AU median MiB | Range | AU2 median MiB | Range |
|---|---:|---:|---:|---:|
| Pi 4 | 426.68 | 426.40–426.73 | 426.63 | 426.60–426.68 |
| M1 Max | 535.29 | 533.84–536.17 | 536.20 | 535.34–537.23 |

Each measurement starts a fresh two-thread worker, runs a one-token warm-up and processes the same uneven group of eight prompts with 44 input and 104 generated IDs. The harness compares all results before publishing counts. The numbers are peak worker RSS, including the model and runtime, measured by the parent process. Each mode has four observations in balanced order. This short group fits the initial 256 positions. Longer prompts can grow the context. [Peak RSS summary](results/au2-memory.csv) · [Pi runs](results/pi4/au2-memory.csv) · [Mac runs](results/m1/au2-memory.csv)

## What changed in the worker

The [kernel screen](results/au2-screen.csv) used real activations for the layer 24 gate and down projections and the tied vocabulary. It checked the output of each layout against the pinned CPU implementation. A separate [pilot](results/au2-pilot.csv) forced the new path for every group size. The tables above come from a fresh run of the selected policy.

* **M1 Max.** Four input requests occupy four lanes of one NEON dot-product accumulator. Two such sets process eight requests. Transposition costs time and temporary storage. The weights and scaling order stay unchanged.
* **Raspberry Pi 4.** The Cortex-A72 streams four activation columns and keeps a separate accumulator per request. In the two-thread pilot the new path took longer for one and four requests. The worker keeps AU for groups of up to four and switches to the streaming path for five through eight. The crossover for five through seven is an interpolation. Timed groups started at one, four or eight.
* **Shrinking groups.** Three remaining requests can share one pass. Two and one use smaller kernels. The new path reduces vocabulary maxima in parallel, then finds the first matching index so ties keep the earlier token.

[CPU selection](code/au2_runtime.hpp) · [Weight reuse](code/au2_quant.hpp) · [Whole-model benchmark](code/au2_live.cpp)

For each host and thread budget, both optimized methods were checked against stock in the same private CPU build. Each method matched **384 decisions and 58,343,424 FP32 logits** byte for byte per budget. The full logit checks ran separately from timing. These checks cover the sampled inputs on the same quantized model. They do not compare against the original BF16 model.

## Consecutive prompts

`--reuse-prefix` is opt-in. It keeps token IDs and key/value state for the previous single prompt within the same process. It compares token IDs, drops the old suffix including generated tokens and resumes at the first new position. No previous answer is returned from a cache. A group with multiple prompts or a context reallocation clears eligibility. The worker falls back to a full prefill when the retained range cannot be verified.

Each two-thread session starts with an empty prefix and includes three sequential requests with eight generated tokens each. The model stays loaded. We tested all six execution orders of AU, AU2 without retention and AU2 with retention. Times below are medians for the **whole session**, including its first prompt. The last two columns separate the total gain from the effect of retaining the prefix alone.

| Host | Prompts | Skipped / input IDs | AU ms | AU2 ms | AU2 reuse ms | Reuse vs AU | Reuse vs AU2 |
|---|---|---:|---:|---:|---:|---:|---:|
| Pi 4 | Short | 40 / 70 | 7,513.4 | 7,547.0 | 5,076.3 | 1.471× | 1.450× |
| Pi 4 | Passage | 128 / 381 | 26,074.7 | 26,256.3 | 19,056.9 | 1.382× | 1.392× |
| Pi 4 | Unrelated | 0 / 21 | 4,354.6 | 4,586.2 | 4,448.2 | 0.973× | 1.023× |
| M1 Max | Short | 40 / 70 | 613.9 | 558.9 | 399.2 | 1.530× | 1.397× |
| M1 Max | Passage | 128 / 381 | 1,097.7 | 1,089.2 | 982.6 | 1.120× | 1.108× |
| M1 Max | Unrelated | 0 / 21 | 376.2 | 359.0 | 359.4 | 1.052× | 1.039× |

Both related scenarios were faster with retention in all six paired rounds on each machine. Unrelated requests skipped zero tokens. Their variation gives a useful check on timing noise. In the separate reference runs each method matched all 72 stock decisions and 10,939,392 logits per host. [Session measurements](results/au2-session.csv) · [Inputs and method order](code/au2_session.cpp)

### Why recompute part of a shared prefix?

A shorter prefill can switch the numerical path in the pinned llama.cpp build. On a 77-token stock probe, keeping 13 tokens and evaluating 64 matched full prefill exactly. Keeping 14 and evaluating 63 changed **all 151,936 logits** on each CPU. Maximum absolute differences were 0.683 on the Pi and 0.175 on the Mac. The top choice happened to stay the same. A 45-token probe at 32 versus 31 evaluated tokens also changed all logits on the Mac.

The guard uses the [64-query attention tile](https://github.com/ggml-org/llama.cpp/blob/ef5421c58de4dc8a16d43b920701f5e83589621c/ggml/src/ggml-cpu/common.h#L9) and the [32-input BLAS threshold](https://github.com/ggml-org/llama.cpp/blob/ef5421c58de4dc8a16d43b920701f5e83589621c/ggml/src/ggml-blas/ggml-blas.cpp#L425-L440). Both prompt lengths must fall in the same range. The worker recomputes at least 64 tokens for lengths of 64 or more. On the Mac it also recomputes at least 32 tokens for lengths 32–63. Otherwise it recomputes at least the last token. This explains why the longer passage skipped only 128 of 381 prompt tokens.

The guarded worker matched all 4,861,952 logits per CPU across 16 length changes from 2 to 249 tokens. These samples do not guarantee equality for every prompt, thread budget, runtime revision or backend. The earlier [within-group prefix experiment](LOCAL.md#does-sharing-the-prompt-help) remains separate and can change predictions. [Pi probes](results/pi4/au2-boundary.csv) · [Mac probes](results/m1/au2-boundary.csv) · [Guard](code/local.hpp)

## Build and run

Follow [AU setup](AU.md#build-and-run-locally) through the worker build on each host. Keep that scratch directory, with `kit` pointing to this version. Use the same private library for both workers. The original CLI default stays `shared`.

```bash
set -euo pipefail
bash kit/code/au2.sh worker
python3 -B kit/code/local.py --mode cache2 --threads 2 --interactive --max-tokens 12
```

For related requests from **one trusted session** only, opt into retention. Send one prompt per group in the same process. Inspect `prefix_tokens` and `evaluated_tokens` in each response.

```bash
python3 -B kit/code/local.py --mode cache2 --reuse-prefix --jsonl <<'JSON'
{"prompts":["A small cottage near the forest has a garden"],"max_tokens":3}
{"prompts":["A small cottage near the forest has a roof"],"max_tokens":2}
JSON
```

The offline worker has one owner. Exit between users. Logical cache clearing does not securely erase memory. See [the local interface](LOCAL.md) for limits and error handling. The adaptive context allocation follows [AU](AU.md#short-requests-and-memory).

## Repeat the measurements

On the shared Pi, use a shell started with `nice -n 10 bash`. Run one benchmark at a time from the AU scratch directory. The worker test needs the stock local worker from the AU setup. Each script rebuilds its target before execution.

```bash
set -euo pipefail
mkdir -p raw
bash kit/code/au2.sh screen >raw/au2-screen.csv
bash kit/code/au2.sh live --pilot >raw/au2-pilot.csv
bash kit/code/au2.sh live >raw/au2-live.csv
bash kit/code/au2.sh boundary >raw/au2-boundary.csv
bash kit/code/au2.sh session >raw/au2-session.csv
bash kit/code/au2.sh worker
extra=3
if [[ $(uname) == Darwin ]]; then extra=4; fi
python3 -B kit/code/au_worker_test.py --mode cache2 --threads 2 >raw/au2-worker.info
python3 -B kit/code/au_worker_test.py --mode cache2 --threads "$extra" >>raw/au2-worker.info
python3 -B kit/code/au_memory.py --cache2 >raw/au2-memory.csv
```

Place the seven records per host into `results/pi4` and `results/m1` in a disposable copy. Run `python3 -B reproduce/arm-atlas/code/au2_summary.py` from its repository root. The [model-free audit](REPRODUCE.md#audit-the-archived-data-without-downloading-a-model) checks the published files without overwriting the originals. The repository excludes model weights, captured activations, logits, generated text and binaries.
