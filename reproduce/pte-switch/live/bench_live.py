"""Matched end-to-end runs of the patched upstream Qwen3-8B CPU demo."""
import argparse
import gc
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer
from live_mmu_generate import GateViews, LAYERS, file_sha256, read_smaps_summary

# Two prompts from upstream live_mmu_generate.py, MIT, copyright 2026 alesha-pro.
SQL = "Task: Find average total_due grouped by plan in invoices, returning the top 15.\nResponse:\n"
MATH = "Task: Calculate the total cost of 7 licenses at $120 each plus 10% tax.\nResponse:\n"
STATES = ("sql", "math", "base")
BACKING = "b39561f7971b83172d4a57bb404b26f3c2bbba55da6c87ab069fac847fb6816e"
ADAPTERS = {
    "adapter_sql_json.pte":"779c2139d6c2c10f3e240ba9c8c4ccb21448e62a50f60cb62cd0436e8aa76741",
    "adapter_style_math.pte":"0a234f675ff69eeb90d9221824c4f630e03d83d48c566165485362b8c5a4f79f",
}
clock = time.perf_counter_ns


def memory():
    values = read_smaps_summary()
    for line in Path("/proc/self/status").read_text().splitlines():
        k = line.split(":")[0]
        if k in ("VmSize", "VmHWM"):
            values[k] = int(line.split()[1])
    values["vmas"] = len(Path("/proc/self/maps").read_text().splitlines())
    return values


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("backing", type=Path)
    ap.add_argument("adapters", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--tokens", type=int, default=2)
    ap.add_argument("--cycles", type=int, default=2)
    args = ap.parse_args()
    if args.tokens < 2 or args.cycles < 2 or args.threads < 1:
        ap.error("require two or more generated tokens and cycles, and at least one thread")
    if os.sysconf("SC_PAGE_SIZE") != 4096:
        raise RuntimeError("expected 4 KiB pages")
    paths = [args.adapters/name for name in ADAPTERS]
    assert [file_sha256(p) for p in paths] == list(ADAPTERS.values())
    assert file_sha256(args.backing) == BACKING
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    stream = args.output.open("x", encoding="utf-8")

    def record(event, **fields):
        line = json.dumps(dict(event=event, **fields), separators=(",", ":"), allow_nan=False)
        print(line, file=stream, flush=True)
        print(event, fields.get("group", ""), fields.get("cycle", ""), fields.get("state", ""),
              fields.get("elapsed_ms", ""), flush=True)

    record("host", machine=platform.machine(), kernel=platform.release(), page=os.sysconf("SC_PAGE_SIZE"),
           cpus=os.cpu_count(), threads=torch.get_num_threads(), python=platform.python_version(),
           torch=str(torch.__version__), transformers=transformers.__version__, tokens=args.tokens,
           cycles=args.cycles, memory_kib=int(Path("/proc/meminfo").read_text().split()[1]),
           backing_sha256=BACKING, adapter_sha256=ADAPTERS)
    start = clock()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cpu",
                                                local_files_only=True).eval()
    assert len(model.model.layers) == 36 and model.config.hidden_size == 4096
    assert all(p.dtype == torch.bfloat16 and p.device.type == "cpu" for p in model.parameters())
    count = sum(p.numel() for p in model.parameters())
    assert count > 8_000_000_000
    orig = tuple(model.model.layers[i].mlp.gate_proj.weight for i in LAYERS)
    record("load", parameters=count, elapsed_ms=(clock()-start)/1e6, memory=memory())
    inputs = {k: torch.tensor([tokenizer.encode(s, add_special_tokens=False)], dtype=torch.long)
              for k,s in (("sql", SQL), ("math", MATH), ("base", SQL), ("base_math", MATH))}
    record("inputs", ids={k:v[0].tolist() for k,v in inputs.items()})
    references = {}

    @torch.no_grad()
    def request(state, view=None, group=-1, cycle=-1):
        ids = inputs[state]
        t0 = clock()
        remaps = view.switch(state) if view is not None else 0
        t1 = clock()
        out = model.generate(ids, max_new_tokens=args.tokens, do_sample=False, use_cache=True,
                             pad_token_id=tokenizer.eos_token_id, eos_token_id=tokenizer.eos_token_id,
                             return_dict_in_generate=True, output_logits=True)
        t2 = clock()
        tokens = out.sequences[0,ids.shape[1]:].tolist()
        assert len(tokens) == len(out.logits) == args.tokens
        logits = torch.stack(out.logits).contiguous()
        assert logits.shape == (args.tokens, 1, model.config.vocab_size) and torch.isfinite(logits).all()
        raw = logits.view(torch.uint8).numpy().tobytes()
        expected = references.setdefault(state, (tokens, raw))
        if tokens != expected[0] or raw != expected[1]:
            raise RuntimeError(f"token or logit mismatch, {state}, group {group}, cycle {cycle}")
        record("request" if view is not None else "reference", group=group, cycle=cycle,
               state=state, remaps=remaps, switch_ms=(t1-t0)/1e6, generate_ms=(t2-t1)/1e6,
               elapsed_ms=(t2-t0)/1e6, tokens=tokens, logits=logits.numel(), dtype=str(logits.dtype),
               logits_sha256=hashlib.sha256(raw).hexdigest())

    # Baseline on the original, unbound model. Same SQL input as every base restore.
    request("base")
    request("base_math")
    for group, cached in enumerate((False, True, True, False)):
        gc.collect()
        before = memory()
        t0 = clock()
        with GateViews(model, args.backing, *paths, cached=cached) as views:
            dt = (clock()-t0)/1e6
            record("setup", group=group, cached=cached, prepared=views.prepared, elapsed_ms=dt,
                   before=before, after=memory())
            for cycle in range(args.cycles):
                for state in STATES:
                    request(state, views, group, cycle)
                record("resident", group=group, cycle=cycle, memory=memory())
            # Independent switch-only trials exclude inference and page touch.
            for cycle in range(10):
                ms = []
                for key in STATES:
                    t0 = clock()
                    views.switch(key)
                    ms.append((clock()-t0)/1e6)
                record("switch", group=group, cycle=cycle, ms=ms)
            t0 = clock()
        dt = (clock()-t0)/1e6
        assert all(w is model.model.layers[i].mlp.gate_proj.weight for w,i in zip(orig, LAYERS))
        record("teardown", group=group, elapsed_ms=dt, memory=memory())
    assert references["sql"][1] != references["base"][1]
    assert references["math"][1] != references["base_math"][1]
    assert file_sha256(args.backing) == BACKING
    record("done", unchanged=True, identical=True)
    stream.close()


if __name__ == "__main__":
    run()
