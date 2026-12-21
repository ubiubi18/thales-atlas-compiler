# SPDX-License-Identifier: MIT
"""Matched CPU comparison of the released weights and a verified affine Q4 baseline."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import tempfile

from run import ROOT, build, verify_files

BASE_SHA = "0199ad440dc8de5ec2cff9aac339f06e16ee2e696521f035144ef2fbfad852a9"
SOURCE_SHA = "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"
SOURCE_REV = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
CANDIDATE = "qwen3-thales"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build_baseline(source, dest):
    """The AX plain conversion, omitting unused alternatives and calibration."""
    import mlx.core as mx

    if digest(source) != SOURCE_SHA:
        raise ValueError("The original BF16 file must match the pinned Qwen revision.")
    inputs = mx.load(str(source))
    plain = {}
    for key, tensor in inputs.items():
        w = tensor.astype(mx.float16)
        if w.ndim == 1:
            plain[key] = w
        else:
            packed = mx.quantize(w, group_size=64, bits=4)
            for part, value in zip(("weight", "scales", "biases"), packed, strict=True):
                plain[key.removesuffix("weight") + part] = value
    mx.save_safetensors(str(dest), plain, metadata={"format": "mlx"})
    if digest(dest) != BASE_SHA:
        raise ValueError("Q4 bytes differ from the benchmark. Check the MLX version.")


def plain_index(weights, output, expected=BASE_SHA):
    # For this exact file only. Verify its digest before reading any offsets.
    if digest(weights) != expected:
        raise ValueError("The reference weights differ from the measured Q4 conversion.")
    with weights.open("rb") as stream:
        size, = struct.unpack("<Q", stream.read(8))
        entries = json.loads(stream.read(size))
    names = []

    def matrix(prefix):
        names.extend(prefix + "." + suffix for suffix in ("weight", "scales", "biases"))

    matrix("model.embed_tokens")
    for i in range(28):
        prefix = f"model.layers.{i}."
        for norm in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
            names.append(prefix + norm + ".weight")
        for group, projections in [("self_attn", "q k v o"), ("mlp", "gate up down")]:
            for proj in projections.split():
                matrix(f"{prefix}{group}.{proj}_proj")
    names.append("model.norm.weight")
    offsets = [entries[name]["data_offsets"][0] + size + 8 for name in names]
    output.write_bytes(struct.pack("<8sQQQ704Q", b"AXINDEX1", weights.stat().st_size, 0, len(offsets), *offsets))


def session(binary, work, model, streams, task, reuse=True):
    result = json.loads(subprocess.check_output(
        [binary, "run", model, task, str(streams), "32", "1", str(int(reuse))], cwd=work, text=True,
    ))
    if len(result["ids"]) != 96 or result["skipped"] != (128 if reuse and task == "follow" else 0):
        raise ValueError("Unexpected session token counts.")
    return result


def compare(work, baseline, reference, pairs, streams, alternate):
    cache = work / "cache"
    cache.mkdir()
    (work / "local").mkdir()
    for ext in (".safetensors", ".idx"):
        path = ROOT / "cache" / (CANDIDATE + ext)
        (cache / path.name).symlink_to(path)
    (cache / "plain.safetensors").symlink_to(baseline.resolve())
    plain_index(baseline, cache / "plain.idx")
    inputs = b"".join(struct.pack("<24I", *row) for row in reference["prompt_tokens"])
    task = "follow"
    if alternate:
        inputs = alternate.read_bytes()
        if len(inputs) != 12 * 24 * 4 or max(struct.unpack("<288I", inputs)) >= 151936:
            raise ValueError("Expected 12 prompts of 24 valid consecutive little-endian uint32 IDs.")
        task = "unrelated"
    (work / "local" / f"{task}.u32").write_bytes(inputs)
    binary = build(work, "sessions.cpp")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["pair", "first", "plain_ms", "thales_ms", "plain_decode_ms", "thales_decode_ms",
                     "plain_peak_bytes", "thales_peak_bytes", "different_tokens"])
    seen = {} if alternate else {CANDIDATE: reference["expected_tokens"]}
    ratios = []
    for i in range(pairs):
        order = ["plain", CANDIDATE] if i % 2 == 0 else [CANDIDATE, "plain"]
        values = {}
        for name in order:
            row = session(binary, work, name, streams, task)
            if seen.setdefault(name, row["ids"]) != row["ids"]:
                raise RuntimeError(f"Unexpected token change for {name}.")
            values[name] = row
        a, b = values["plain"], values[CANDIDATE]
        ratios.append(a["total_ms"] / b["total_ms"])
        writer.writerow([i + 1, order[0], a["total_ms"], b["total_ms"], a["decode_ms"], b["decode_ms"],
                         a["rss"], b["rss"], sum(x != y for x, y in zip(a["ids"], b["ids"]))])
        sys.stdout.flush()
    print(f"{streams} stream(s), {task}, {pairs} pairs, throughput change "
          f"{100 * (statistics.geometric_mean(ratios) - 1):+.2f}%, "
          f"wins {sum(x > 1 for x in ratios)}/{pairs}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path, help="convert a pinned local Qwen BF16 .safetensors file")
    parser.add_argument("--baseline", type=Path, default=ROOT / "cache/plain.safetensors")
    parser.add_argument("--pairs", type=int, default=12)
    parser.add_argument("--streams", type=int, choices=[1, 4], default=4)
    parser.add_argument("--unrelated", type=Path, help="12 × 24 IDs with distinct first tokens per stream across turns")
    args = parser.parse_args()
    if args.prepare:
        if args.baseline.exists():
            parser.error("The baseline already exists. Choose a new --baseline path.")
        build_baseline(args.prepare, args.baseline)
        print(f"Verified the exact plain Q4 baseline at {args.baseline}")
        return
    if not args.baseline.is_file() or args.pairs < 1:
        parser.error("Prepare the baseline first and request at least one pair.")
    reference = json.loads((ROOT / "check.json").read_text())
    verify_files(reference)
    with tempfile.TemporaryDirectory() as work:
        compare(Path(work), args.baseline, reference, args.pairs, args.streams, args.unrelated)


if __name__ == "__main__":
    main()
