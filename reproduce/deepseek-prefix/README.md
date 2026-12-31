# Prefix retention for FP4 DeepSeek on two RTX 5090s

**Hardware results pending.** This chapter compares two eviction policies in
[vLLM 0.36.0](https://github.com/vllm-project/vllm/tree/770a0d5eab903ce8c34f7fd24334cb190dabae94).
Both enable native automatic prefix caching (APC).

Use this when several workers return to the same document after unrelated
requests have filled the KV cache. Native APC already shares matching blocks.
The [extension](thales_prefix/policy.py) gives a reused full block one extra
chance to survive eviction. It can displace a different useful block. A
workload without eviction measures the bookkeeping cost.

### Install and verify

Use a dedicated Linux host, two desktop RTX 5090s, a compatible NVIDIA driver
and Python 3.12. Run from the repository root. The [pinned DeepSeek-V2-Lite
NVFP4 checkpoint](https://huggingface.co/carlyou/DeepSeek-V2-Lite-NVFP4/tree/d7849a602b3019513b7adac6b54904da86733e6e)
uses DeepSeek attention and routed experts. The two weight files total
9,445,524,624 bytes. Skip the download if this snapshot is already available.

```sh
cd reproduce/deepseek-prefix
python3.12 -m venv "$HOME/.venvs/thales-vllm"
. "$HOME/.venvs/thales-vllm/bin/activate"
python -m pip install 'vllm==0.36.0'
python -B test_benchmark.py
python -B test_engine.py
MODEL="$HOME/models/deepseek-v2-lite-nvfp4"
hf download carlyou/DeepSeek-V2-Lite-NVFP4 \
  --revision d7849a602b3019513b7adac6b54904da86733e6e \
  --exclude '*.py' --local-dir "$MODEL"
```

### Compare with native APC

Run when both GPUs are idle. Each arm starts a fresh engine,
uses both GPUs with tensor parallelism and exits before the next arm starts.
Choose a new results directory. A single pair is a smoke test.

```sh
OUT="$HOME/thales-kv-results/v2lite"
python -B benchmark.py plan --pairs 8
python -B benchmark.py run --model "$MODEL" --devices 0 1 --pairs 8 --out "$OUT"
python -B benchmark.py report "$OUT"
```

[The controller](benchmark.py) checks both GPUs, [engine sources](thales_prefix/engine.json)
and [checkpoint hashes](models.json) before loading. It fixes KV capacity
at 1,024 MiB per GPU by default. [Both arms](measure.py) use synchronous
scheduling, SHA-256 APC, the native model backend and greedy generation.
Only the retained arm selects the custom scheduler.

- Four simultaneous requests use 1,024 input IDs and generate 32 IDs each.
  Cold means a verified empty APC in a warmed engine. Warm runs prime the
  cache. Identical, 515-token overlap, unrelated and 993-token fan-out
  workloads run in both states.
- Additional traces change the cache salt, shift the input, append nine
  private tokens to each branch's actual generated history, and insert a
  pool's worth of unrelated prompts after reusing a document.
- An untimed live block-table check requires shared prefix blocks, private
  tails and isolation across salts and positions. The harness bounds hits
  by exact token overlap and compares every output ID with an isolated cold
  request. A mismatch suppresses the paired performance comparison.

### Read the evidence

Each arm writes raw JSON. `requests.csv` lists individual streams.
[The report](report.py) pairs whole runs in randomized, balanced order.
It reports retained minus native. Negative latency and positive throughput
deltas favor retention. Check `observed_rotations` before attributing an
effect to eviction.

Request time runs from submission to returned IDs. First-token time stops at
the first ID. Aggregate decode excludes each first token and spans earliest
first ID to last completion. Units are nanoseconds, bytes and thousandths
of a token per second. Per-request comparisons use the median of four streams
within each arm. `report.json` includes the median paired difference, a
distribution-free 95% median interval when available and a two-sided sign
test. Intervals are per metric. Setup and startup are separate.

Rank snapshots count unique KV tensor storage, planned bytes, device-wide
VRAM in use and PyTorch allocator peaks. Active block occupancy is sampled
after engine steps. More hits can reduce repeated prefill while the reserved
KV allocation stays fixed.

### Use the scheduler in an existing service

```sh
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH="$PWD" vllm serve "$MODEL" \
  --host 127.0.0.1 --tensor-parallel-size 2 --max-model-len 2048 \
  --enable-prefix-caching --prefix-caching-hash-algo sha256 \
  --no-async-scheduling --scheduler-cls thales_prefix.scheduler.SharedPrefixScheduler
```

Omit `--scheduler-cls` and its value to restore native eviction. Keep each
pool bound to immutable weights, adapter versions and model state. Use
a distinct trusted `cache_salt` for each isolation domain. Reset the pool
before changing weights or adapters. External KV connectors and host KV
pools are outside this configuration.

The [scheduler](thales_prefix/scheduler.py) uses integer block IDs, byte keys
and counters. Only idle, materialized full blocks can move. The native
[block pool](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm/v1/core/block_pool.py)
and group managers handle matching, allocation, ownership, copy-on-write,
eviction and extra model state. Model weights, scales, KV format and attention
math stay native. The [integer CUDA attention experiment](../cuda-kv/) is separate.

### Other checkpoints

`--profile nvfp4` selects the pinned
[R1-Distill-Qwen-32B NVFP4](https://huggingface.co/nm-testing/DeepSeek-R1-Distill-Qwen-32B-NVFP4/tree/df352b5db7612ac35b6e6a0c4ceafff5608befd6)
control with Qwen attention. Pass its local snapshot with `--model`.

`--profile flash1214` targets [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522).
Its 48 shards total 510,296,712,944 bytes. The [vLLM recipe](https://github.com/vllm-project/vllm/blob/770a0d5eab903ce8c34f7fd24334cb190dabae94/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml#L192-L207)
lists 614 GB of VRAM. Two 5090s require a separately verified native
placement. Supply it with `--offload FILE.json` using `offload_backend` set
to `uva`, integer `cpu_offload_gb`, optional `cpu_offload_params` and optional
Engram CPU offload. This path remains unverified. Results from smaller
checkpoints cannot establish V4.1 performance.

### CPU verification without GPUs or weights

```sh
python3 -B test_benchmark.py
SRC=$(mktemp -d)
REV=770a0d5eab903ce8c34f7fd24334cb190dabae94
for P in utils/hashing.py v1/core/kv_cache_utils.py v1/core/block_pool.py v1/core/single_type_kv_cache_manager.py
do
  mkdir -p "$SRC/vllm/$(dirname "$P")"
  curl -fsSL "https://raw.githubusercontent.com/vllm-project/vllm/$REV/vllm/$P" -o "$SRC/vllm/$P"
done
python3 -B test_engine.py --source "$SRC"
```

The [source probe](source_probe.py) verifies the four hashes and loads selected
allocator and hash definitions with standard-library substitutes for logging,
GC tracking and imports. In the [eight-slot test](test_engine.py), after
three new allocations native eviction kept zero of three reused pages.
Retention kept three, then released them under further pressure. This tests
metadata behavior only. GPU execution, latency, VRAM and generated IDs
remain unmeasured.
