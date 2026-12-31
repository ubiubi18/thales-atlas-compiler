"""One isolated TP=2 vLLM process. Imported by the controller and GPU workers."""
from hashlib import sha256
from itertools import count
from time import perf_counter_ns

from workload import (LENGTH, OUTPUT, WIDTH, ROOT, Prompt, batch, digest,
                      exact_limit, stream, validate_hits)


def require_5090(props):
    if (not props.name.endswith("RTX 5090") or props.total_memory < 30 * 2**30
            or (props.major, props.minor) != (12, 0)):
        raise RuntimeError("expected a desktop RTX 5090 with compute capability 12.0")


def preflight():
    """Run in a separate process so this probe leaves no controller CUDA context."""
    import torch

    if torch.cuda.device_count() != 2:
        raise RuntimeError("two visible devices required")
    gpus = [torch.cuda.get_device_properties(i) for i in range(2)]
    for props in gpus:
        require_5090(props)
    if str(gpus[0].uuid) == str(gpus[1].uuid):
        raise RuntimeError("expected different physical devices")
    from thales_prefix.pins import verify_engine
    verify_engine()


def worker_memory(worker, reset):
    """Runs on each rank between trials. Never reads or converts a KV value."""
    import torch

    device, runner = worker.device, worker.model_runner
    torch.cuda.synchronize(device)
    props = torch.cuda.get_device_properties(device)
    require_5090(props)
    if reset:
        torch.cuda.reset_peak_memory_stats(device)
    free, total = torch.cuda.mem_get_info(device)
    storages = {}
    layout = []
    for view in runner.kv_caches:
        if view.device != device:
            raise RuntimeError("unexpected KV location")
        storage = view.untyped_storage()
        storages[storage.data_ptr()] = storage.nbytes()
        layout.append((str(view.dtype), tuple(view.shape), tuple(view.stride()),
                       view.storage_offset()))
    if not storages or not sum(storages.values()):
        raise RuntimeError("no physical KV storage")
    config = runner.kv_cache_config
    methods = sorted({type(m.quant_method).__name__ for m in runner.get_model().modules()
                      if getattr(m, "quant_method", None) is not None})
    return {
        "identity": str(props.uuid), "rank": worker.rank, "device": props.name,
        "backend": sorted({a.backend.__name__ for g in runner.attn_groups for a in g}),
        "quantization": str(runner.model_config.quantization),
        "architecture": list(runner.model_config.hf_config.architectures),
        "linear_methods": methods,
        "kv_layout_sha256": sha256(repr(sorted(layout)).encode()).hexdigest(),
        "kv_dtypes": sorted({row[0] for row in layout}),
        "kv_blocks": config.num_blocks, "kv_storage_bytes": sum(storages.values()),
        "kv_storage_count": len(storages),
        "kv_planned_bytes": sum(t.size for t in config.kv_cache_tensors if not t.host_resident),
        "device_total_bytes": total, "device_used_bytes": total - free,
        "torch_allocated_bytes": torch.cuda.memory_allocated(device),
        "torch_reserved_bytes": torch.cuda.memory_reserved(device),
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def memory(engine, reset):
    rows = sorted(engine.collective_rpc(worker_memory, args=(reset,)), key=lambda r: r["rank"])
    if [r["rank"] for r in rows] != [0, 1] or len({r.pop("identity") for r in rows}) != 2:
        raise RuntimeError("two distinct physical devices required")
    if any(not r["backend"] or r["quantization"] in ("None", "") for r in rows):
        raise RuntimeError("missing active attention or quantization metadata")
    return rows


def timed_batch(engine, pool, requests, inputs, params):
    """Clock from submission through cumulative token IDs returned to Python."""
    first, finished, start, outputs = {}, {}, {}, {}
    peak_active = 0
    group_start = perf_counter_ns()
    for rid, prompt in zip(requests, inputs, strict=True):
        start[rid] = perf_counter_ns()
        engine.add_request(rid, prompt, params)
    while engine.has_unfinished_requests():
        out = engine.step()
        now = perf_counter_ns()
        peak_active = max(peak_active, pool.num_gpu_blocks - 1 - pool.get_num_free_blocks())
        for result in out:
            rid = result.request_id
            if rid not in start or rid in finished or len(result.outputs) != 1:
                raise RuntimeError("unexpected response stream")
            ids = result.outputs[0].token_ids
            if ids and rid not in first:
                if len(ids) != 1:
                    raise RuntimeError("first output was bundled, cannot measure TTFT")
                first[rid] = now
            if result.finished:
                if len(ids) != params.max_tokens or rid not in first:
                    raise RuntimeError("incomplete or truncated continuation")
                finished[rid] = now
                outputs[rid] = (list(ids), result.num_cached_tokens)
    if set(finished) != set(requests):
        raise RuntimeError("lost streams")
    rows = []
    for rid in requests:
        ids, cached = outputs[rid]
        decode = finished[rid] - first[rid]
        if len(ids) > 1 and decode <= 0:
            raise RuntimeError("missing decode interval")
        rows.append({"ids": ids, "cached": cached, "ttft_ns": first[rid] - start[rid],
                     "request_ns": finished[rid] - start[rid], "decode_ns": decode,
                     "decode_mtok_s": (len(ids) - 1) * 10**12 // decode if decode else 0})
    end = max(finished.values())
    elapsed = end - group_start
    span = end - min(first.values())
    return {"streams": rows, "batch_ns": elapsed, "active_blocks_sampled_peak": peak_active,
            "batch_first_ns": min(first.values()) - group_start,
            "decode_mtok_s": len(rows) * (params.max_tokens - 1) * 10**12 // span if span else 0,
            "end_to_end_mtok_s": len(rows) * params.max_tokens * 10**12 // elapsed}


def check_ownership(prompts, tables):
    """Observe four live tables. Only the first two may share a prefix."""
    owners = {}
    for stream_id, groups in enumerate(tables):
        for group, blocks in enumerate(groups):
            for position, block in enumerate(blocks):
                if block.is_null:
                    continue
                owners.setdefault(block.block_id, []).append((stream_id, group, position, block))
    private = [0] * len(prompts)
    shared = 0
    limit = exact_limit(prompts[0], prompts[1:2])
    for records in owners.values():
        idx, group, pos, block = records[0]
        if block.ref_cnt < len(records):
            raise ValueError("unowned active block")
        if len(records) == 1:
            private[idx] += 1
            continue
        if ([r[0] for r in records] != [0, 1]
                or records[1][1:3] != (group, pos) or records[1][3] is not block
                or block.block_hash is None or block.block_hash_num_tokens is None
                or not 0 < block.block_hash_num_tokens <= limit):
            raise ValueError("unexpected alias across positions, groups, salts or tails")
        shared += 1
    if not shared or not all(private):
        raise ValueError("could not observe both live prefix sharing and private tails")
    return {"shared_blocks": shared, "private_blocks": private,
            "unique_live_blocks": len(owners), "exact_common_tokens": limit}


class Trial:
    def __init__(self, engine, arm):
        from vllm.inputs import tokens_input
        from vllm.sampling_params import RequestOutputKind, SamplingParams

        self.engine = engine
        self.serial = count()
        self.tokens = tokens_input
        self.params = {n: SamplingParams(
            temperature=0, ignore_eos=True, max_tokens=n, detokenize=False,
            output_kind=RequestOutputKind.CUMULATIVE) for n in (1, OUTPUT)}
        scheduler = engine.engine_core.engine_core.scheduler
        self.manager = scheduler.kv_cache_manager
        self.pool = self.manager.block_pool
        self.policy = getattr(self.pool, "_thales_retention", None)
        if not self.pool.enable_caching or (self.policy is not None) != (arm == "retained"):
            raise RuntimeError("wrong prefix caching treatment")
        if (scheduler.cache_aware_window or self.manager.watermark_blocks
                or scheduler.cache_config.prefix_caching_hash_algo != "sha256"):
            raise RuntimeError("unexpected APC admission or lookup settings")
        if scheduler.scheduler_config.async_scheduling:
            raise RuntimeError("both arms must use the synchronous scheduler")
        self.scheduler = type(scheduler).__module__ + "." + type(scheduler).__name__

    def run(self, prompts, output=OUTPUT):
        inputs = [self.tokens(list(p.ids), cache_salt=p.salt) for p in prompts]
        requests = [str(next(self.serial)) for _ in prompts]
        return timed_batch(self.engine, self.pool, requests, inputs, self.params[output])

    def cached(self):
        return sum(b.block_hash is not None for b in self.pool.blocks)

    def counters(self):
        names = ("touches", "concurrent", "rotations")
        return {key: getattr(self.policy, key, 0) for key in names}

    def clear(self):
        if self.engine.has_unfinished_requests() or not self.engine.reset_prefix_cache():
            raise RuntimeError("APC reset failed")
        if self.cached() or self.pool.get_num_free_blocks() != self.pool.num_gpu_blocks - 1:
            raise RuntimeError("dirty cache after reset")

    def audit_live_tables(self):
        self.clear()
        self.run([ROOT], 1)
        a, b = batch("cold-fanout")[:2]
        prompts = [a, b, Prompt(a.ids, "isolated"), batch("warm-shift")[0]]
        ids = {}
        for req in prompts:
            name = str(next(self.serial))
            ids[name] = self.engine.add_request(
                name, self.tokens(list(req.ids), cache_salt=req.salt), self.params[OUTPUT])
        seen = set()
        audit = None
        while self.engine.has_unfinished_requests():
            out = self.engine.step()
            seen.update(r.request_id for r in out if r.outputs[0].token_ids)
            if not audit and seen == set(ids):
                tables = [self.manager.get_blocks(rid).blocks for rid in ids.values()]
                audit = check_ownership(prompts, tables)
        if not audit:
            raise RuntimeError("no concurrent block-table sample")
        return audit

    def prepare(self, name):
        self.clear()
        history, past = [], None
        if name == "warm-continuation":
            branches = batch("cold-fanout")
            result = self.run(branches)
            validate_hits("cold-fanout", branches, [], result["streams"])
            past = [row["ids"] for row in result["streams"]]
            history = [Prompt(p.ids + tuple(ids)) for p, ids in zip(branches, past)]
        elif name.startswith("warm-"):
            self.run([ROOT], 1)
            history.append(ROOT)
            if name == "warm-pressure":
                # Repeat a hot document, then insert one pool of unique prompts.
                pages = self.cached()
                capacity = self.pool.num_gpu_blocks - 1
                if not 0 < pages < capacity:
                    raise RuntimeError("seed must cache a proper subset of the pool")
                fills = (capacity + pages - 1) // pages
                if fills > 64:
                    raise RuntimeError("pressure trace exceeds 64 prompts, reduce --kv-mib")
                if not self.run([ROOT], 1)["streams"][0]["cached"]:
                    raise RuntimeError("no baseline reuse before pressure")
                history.append(ROOT)
                for j in range(fills):
                    filler = Prompt(stream(100 + j))
                    self.run([filler], 1)
                    history.append(filler)
        return batch(name, past), history

    def case(self, name):
        start = perf_counter_ns()
        original = self.counters()
        prompts, history = self.prepare(name)
        setup = perf_counter_ns() - start
        before = self.cached()
        pre = memory(self.engine, True)
        result = self.run(prompts)
        post = memory(self.engine, False)
        validate_hits(name, prompts, history, result["streams"])
        for prompt, row in zip(prompts, result["streams"]):
            row["prompt_digest"] = digest([prompt.salt, prompt.ids])
        result.update({
            "distinct_continuations": len({tuple(r["ids"]) for r in result["streams"]}),
            "case": name, "setup_ns": setup, "seed_count": len(history),
            "history_digest": digest([(p.salt, p.ids) for p in history]),
            "gpu_before": pre, "gpu_after": post,
            "cached_blocks_before": before, "cached_blocks_after": self.cached(),
            "policy": {k: v - original[k] for k, v in self.counters().items()},
        })
        return result, prompts


def measure(job, model, offload, kv_mib, profile):
    from thales_prefix.pins import verify_engine
    verify_engine()
    from vllm.engine.arg_utils import EngineArgs
    from vllm.v1.engine.llm_engine import LLMEngine

    opts = dict(model=str(model), model_impl="vllm", load_format="safetensors",
                trust_remote_code=False, skip_tokenizer_init=True, generation_config="vllm",
                seed=31, max_model_len=2048, max_num_seqs=WIDTH,
                max_num_batched_tokens=4 * LENGTH, tensor_parallel_size=2,
                distributed_executor_backend="mp", async_scheduling=False,
                enable_prefix_caching=True, prefix_caching_hash_algo="sha256",
                kv_cache_memory_bytes=kv_mib * 2**20, disable_log_stats=True)
    if profile == "flash1214":
        opts.update(tokenizer_mode="deepseek_v41", **offload)
    if job["arm"] == "retained":
        opts["scheduler_cls"] = "thales_prefix.scheduler.SharedPrefixScheduler"
    begin = perf_counter_ns()
    engine = LLMEngine.from_engine_args(EngineArgs(**opts))
    startup = perf_counter_ns() - begin
    try:
        trial = Trial(engine, job["arm"])
        devices = memory(engine, False)
        expected = {"v2lite": "DeepseekV2ForCausalLM", "nvfp4": "Qwen2ForCausalLM",
                    "flash1214": "DeepseekV41ForCausalLM"}[profile]
        if any(expected not in d["architecture"] for d in devices):
            raise RuntimeError("loaded architecture disagrees with profile")
        if any(d["kv_blocks"] != trial.pool.num_gpu_blocks for d in devices):
            raise RuntimeError("worker/scheduler block counts disagree")
        warm = perf_counter_ns()
        trial.clear()
        trial.run(batch("cold-unrelated"))
        trial.clear()
        trial.run(batch("cold-fanout"))
        warm_ns = perf_counter_ns() - warm
        ownership = trial.audit_live_tables()
        records, unique = [], {}
        for case in job["cases"]:
            item, prompts = trial.case(case)
            records.append(item)
            for prompt, row in zip(prompts, item["streams"]):
                unique[row["prompt_digest"]] = prompt
        # Same untimed, isolated empty-cache checks in both arms.
        isolated = {}
        for key, req in unique.items():
            trial.clear()
            row = trial.run([req])["streams"][0]
            if row["cached"] != 0:
                raise RuntimeError("isolated baseline reused KV")
            isolated[key] = row["ids"]
        trial.clear()
        return dict(job, startup_ns=startup, warmup_ns=warm_ns, devices=devices,
                    scheduler=trial.scheduler, ownership=ownership, pool_blocks=trial.pool.num_gpu_blocks,
                    records=records, isolated=isolated)
    finally:
        engine.engine_core.shutdown()
