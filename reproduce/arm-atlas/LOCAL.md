# Offline Qwen3 completion on the Pi 4 and M1 Max

The worker loads [compact Qwen3-0.6B-Base](../qwen-pi/compact/README.md) once, then handles groups of one to eight prompts. **Use the default `shared` mode for the stock output checks.** It reuses the work of unpacking an IQ4_XS weight block across active inputs. Each request retains its own sequence and output limit. For a smaller initial context and vocabulary reuse, choose [AU cache mode](AU.md#build-and-run-locally). [AU2](AU2.md#build-and-run) adds a CPU-specific option for larger groups and an explicit switch for consecutive requests sharing a prefix. The earlier within-group prefix experiment changes some predictions.

## Run locally

Prepare the scratch workspace, matching headers, runtime and 349,791,712-byte model using [Qwen3 inputs](REPRODUCE.md#qwen3-inputs). Keep the same shell and working directory. Skip the first command if [AL](REPRODUCE.md#al) already built the private backend there. A fresh setup needs the external inputs and build tools. Once built, inference works offline.

```bash
bash kit/code/batch_backend.sh
bash kit/code/batch.sh --local
python3 -B kit/code/local.py --interactive --max-tokens 24
```

Enter one prompt per line. A blank line submits the group. Eight lines submit automatically. Another blank line at the start exits. This base model continues text. It has no chat template or conversation history.

For a single group, pass prompts directly. For many groups, send one JSON object per line. The worker emits one JSON result per group, preserving input order and reporting prefill and total model time in milliseconds. Use standard input for text that should stay out of shell arguments and command history.

```bash
python3 -B kit/code/local.py --max-tokens 12 'The old lighthouse' 'Behind the door'
python3 -B kit/code/local.py --jsonl <<'JSON'
{"prompts":["A storm at sea","In the garden"],"max_tokens":[4,8]}
{"prompts":["Once upon a time"],"max_tokens":12}
JSON
```

* Python 3.11+ verifies the model digest once per process. The C++ worker defaults to two CPU threads, no GPU layers, a unified KV cache and prefill batches of up to 256 tokens. The default worker reserves 4,096 positions. The optional cache worker starts at 256 and grows between groups as needed. Valid prompts have 1–256 tokens and at most 16,384 UTF-8 bytes. The per-request generation limit is 1–128 tokens, default 32. Finished sequences leave the batch.
* The worker uses local pipes, processes one group at a time and clears the logical sequence state between groups unless you opt into consecutive prefix reuse. The CPU callback is process-wide. Use one owner. The program opens no listening socket and writes no prompt or response files. Logical reset does not securely erase memory.
* A JSON response contains `results` with `text`, `tokens` and `finish` per prompt. End markers are excluded from the text and token count. Incomplete UTF-8 sequences are replaced on display. Invalid groups return an error and the next line can still run. The interactive display replaces terminal control characters with spaces.
* `--mode stock` disables the callback in the same private CPU build. `--mode shared` applies the [AL kernels](AL.md) to eligible prefill and decode work, including a one-input path. `--mode cache` adds Q5_K vocabulary reuse to the shared path. It requires the separate [AU build](AU.md#build-and-run-locally). The earlier AL timing study kept the prefill common. Each comparison here uses the same model, thread count, request order and output limits.
* `--mode cache2` requires `bash kit/code/au2.sh worker` in the [AU scratch build](AU.md#build-and-run-locally). It accepts `--threads 2`, `3` or `4`. Its optional `--reuse-prefix` keeps token IDs and KV state for the previous single prompt in the same process. Use it for one trusted session. Exit between users. See [the reuse limits and measurements](AU2.md#consecutive-prompts).
* On Raspberry Pi 4, [the optional Cortex-A72 build](AU2-A72.md#build-and-run) uses the same `--mode cache2` interface and specializes the large-group kernels. Use `bash kit/code/au2.sh a72-worker` in the AU scratch directory to select it.

## Warm completion measurements

| Host | Group | Stock | Shared | Paired speedup | Faster rounds |
|---|---|---:|---:|---:|---:|
| Pi 4 | Five independent prompts | 9.788 s | 6.979 s | 1.405× | 6/6 |
| Pi 4 | Four on one passage | 20.353 s | 13.843 s | 1.486× | 6/6 |
| M1 Max | Five independent prompts | 613 ms | 527 ms | 1.164× | 6/6 |
| M1 Max | Four on one passage | 697 ms | 608 ms | 1.150× | 6/6 |

For the five verification cases on each host, the default path matched all 92 stock decisions and all **13,978,112 FP32 logit values** byte for byte. This compares the same batch layout on each machine. These results describe the complete optimized path, including the single-input kernel and its dispatch. They do not measure the contribution of weight sharing alone. [AL](AL.md) has a separate one-input control.

Both timed cases use greedy generation. Five independent prompts total 46 input tokens and have limits of 12, 6, 4, 9 and 8. Four questions about the same passage total 153 input tokens and have limits of 12, 8, 6 and 10. The passage prompts are evaluated independently in both columns above. The times include cache reset, prefill, first decisions and subsequent decoding through the last active request. They exclude loading, model hashing, tokenization, detokenization, pipe traffic and reference checks.

The table reports median group times and the geometric mean of six within-round stock/shared time ratios. All six execution orders of stock, shared and prefix appear once. The [summary](results/local-summary.csv) also gives wins, separate prefill and decode medians, and descriptive 2.5% and 97.5% bounds from all 46,656 ordered resamples of the six rounds. Small samples and background load on a shared Pi limit generalization. The process peak includes reference logits held by the test harness.

## Does sharing the prompt help?

In `--mode prefix`, the worker finds a common sequence of token IDs and leaves at least the last token of every prompt independent. It associates each shared token with all affected sequences in the same prefill. The Mac limits sharing when it could cross the 32-input BLAS threshold. The four passage prompts share 33 tokens. Computing those once cuts their evaluated input count from 153 to 54.

| Host | Stock | Split pilot | Fused prefix | Fused decisions matching stock |
|---|---:|---:|---:|---:|
| Pi 4 | 20.353 s | 7.499 s | 7.295 s | 30/36 |
| M1 Max | 697 ms | 631 ms | 520 ms | 26/36 |

The stock column comes from the fused series. The pilot ran separately. The fused prefix reached 2.781× on the Pi and 1.347× on the Mac in paired comparisons with stock. **Those two ratios include changed predictions.** Prefix reuse is opt-in. The measurements do not show whether the different continuations are better or worse.

The `split` pilot first evaluated the prefix separately and copied its sequence membership before the suffixes. The current `fused` implementation combines the prefix and suffixes in one prefill when they fit. The harness retains `--split` as a control. The pilot allocated one sequence ID per batch token. The current harness reserves eight slots to support both layouts.

We check the kernel and the schedule separately. For each layout, the same-layout stock reference and the optimized computation must match byte for byte. To compare the layouts, we count matching decisions by sequence and position, including any later matches after a divergence. The logit comparison stops after the first differing decision in each sequence. This avoids comparing logits conditioned on different generated histories. Changed batch shapes and KV positions can alter floating-point execution. We did not isolate a single cause.

## Verify and reproduce

```bash
mkdir -p raw
python3 -B kit/code/local_test.py
bash kit/code/batch.sh --local-bench --split >raw/local-split.csv
bash kit/code/batch.sh --local-bench >raw/local-fused.csv
```

On the shared Pi, prefix these commands with `nice -n 10`. The [test](code/local_test.py) covers UTF-8, mixed limits, rejected batches, recovery and repeat requests. The [benchmark](code/local_bench.cpp) adds a single request, duplicates and an eight-request 288-token prefill that spans batch calls. Round −1 verifies all logits. Timed runs check the complete generated token sequences against that mode's verification run. Each comparison uses the [same quantized checkpoint](NOTICE.md) on the same host.

The [Pi](results/pi4/local-fused.csv) and [Mac](results/m1/local-fused.csv) measurements include the control rows. To audit the archived split and fused CSVs without model files, run the following from the repository root. To analyze a repeat experiment, use a separate copy of the results tree and replace the two raw files per host there.

```bash
python3 -B reproduce/arm-atlas/code/local_summary.py
```

[Verification counts](results/local-checks.csv) · [Code](code/local.hpp) · [Host configuration](REPRODUCE.md#recorded-hosts) · [Licenses](NOTICE.md)
