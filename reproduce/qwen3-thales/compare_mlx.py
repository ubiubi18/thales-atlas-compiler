# SPDX-License-Identifier: MIT
"""Same public MLX Q4 file and 12 requests, with MLX-LM and the direct C++ runner."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import time

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.models.qwen3 import Model, ModelArgs

from benchmark import session
from compare_directions import prepare_external
from run import ROOT, build


def model_from_file(path, float32):
    config = json.loads((ROOT / "base-config.json").read_text())
    model = Model(ModelArgs.from_dict(config))
    nn.quantize(model, bits=4, group_size=64)
    weights = mx.load(str(path))
    if float32:
        # Keep packed codes. This control uses the same FP32 activation type as the C++ runner.
        weights = {k: v.astype(mx.float32) if v.dtype == mx.bfloat16 else v for k, v in weights.items()}
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model


def mlx_session(model, prompts):
    start = time.perf_counter_ns()
    cache = make_prompt_cache(model)
    for layer in cache:
        layer.step = 32
    results = []
    skipped = 0
    for i in range(0, 12, 4):
        rows = prompts[i:i+4]
        prefix = 0
        if i:
            while prefix < 23 and all(r[prefix] == p[prefix] for r, p in zip(rows, prompts[i-4:i])):
                prefix += 1
        skipped += 4 * prefix
        for layer in cache:
            layer.trim(layer.offset - prefix)
            if layer.offset != prefix:
                raise RuntimeError("Unexpected MLX cache state.")
        ids = mx.array([r[prefix:] for r in rows], dtype=mx.uint32)
        generated = []
        for _ in range(8):
            last = model.model(ids, cache=cache)[:, -1:, :]
            logits = model.model.embed_tokens.as_linear(last)
            ids = mx.argmax(logits, axis=-1)
            mx.eval(ids)
            generated.append(ids)
        results.append(generated)
    elapsed = (time.perf_counter_ns() - start) / 1e6
    if skipped != 128:
        raise RuntimeError("Expected 128 reused input positions.")
    tokens = [int(x[stream, 0].item()) for turn in results for stream in range(4) for x in turn]
    return {"total_ms": elapsed, "ids": tokens}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external", type=Path, help="pinned MLX Q4 model.safetensors")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="gpu")
    parser.add_argument("--float32", action="store_true", help="use FP32 for non-packed MLX tensors")
    parser.add_argument("--pairs", type=int, default=4)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("Choose at least one pair.")
    prompts = json.loads((ROOT / "check.json").read_text())["prompt_tokens"]
    mx.set_default_device(mx.cpu if args.device == "cpu" else mx.gpu)
    with tempfile.TemporaryDirectory() as short:
        work = Path(short)
        label = prepare_external(args.external, work / "cache")
        (work / "local").mkdir()
        (work / "local/follow.u32").write_bytes(b"".join(struct.pack("<24I", *r) for r in prompts))
        binary = build(work, "sessions.cpp", bf16=True)
        model = model_from_file(args.external, args.float32)
        mlx_session(model, prompts)  # Exclude first call and graph setup.
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["checkpoint", "mlx_device", "mlx_type", "pair", "first", "cpp_ms", "mlx_ms",
                         "equal_first_guesses_of_12", "equal_token_positions_of_96", "cpp_token_sha256",
                         "mlx_token_sha256"])
        for i in range(args.pairs):
            order = ("cpp", "mlx") if i % 2 == 0 else ("mlx", "cpp")
            rows = {}
            for key in order:
                rows[key] = (session(binary, work, "plain", 4, "follow") if key == "cpp"
                             else mlx_session(model, prompts))
            cpp, mlx = rows["cpp"], rows["mlx"]
            matches = [a == b for a, b in zip(cpp["ids"], mlx["ids"], strict=True)]
            hashes = [hashlib.sha256(struct.pack("<96I", *r["ids"])).hexdigest() for r in (cpp, mlx)]
            writer.writerow([label, args.device, "fp32" if args.float32 else "bf16", i + 1,
                             order[0], cpp["total_ms"], mlx["total_ms"], sum(matches[::8]),
                             sum(matches), *hashes])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
