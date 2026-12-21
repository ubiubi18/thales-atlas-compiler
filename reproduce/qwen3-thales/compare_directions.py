# SPDX-License-Identifier: MIT
"""Compare kernels on identical weights. Only the release and three pinned MLX Q4 files are supported."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import struct
import sys
import tempfile

from benchmark import CANDIDATE, digest, plain_index, session
from run import ROOT, build, complete, verify_files

# MLX 4-bit affine Qwen3, group size 64. No downloaded model code is executed.
EXTERNAL = {
    "df1aeafa086693e0db298ae84a3dac272c021f82d2a446772e0d8e05b00bcaae": "Qwen3-0.6B-Base-4bit",
    "392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2": "Qwen3-0.6B-4bit",
    "5d746a24ee11b9f652e78cc80d00f1aacfc2102d7ed52b9a6e42e84ea73689df": "Qwen3-0.6B-4bit-DWQ",
}


TOKENIZER_SHA = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"


def prepare_external(external, cache):
    sha = digest(external)
    if sha not in EXTERNAL:
        raise SystemExit("Unsupported checkpoint. See the three pinned MLX files in the guide.")
    cache.mkdir()
    (cache / "plain.safetensors").symlink_to(external.resolve())
    plain_index(external, cache / "plain.idx", sha)
    return EXTERNAL[sha]


def run(work, external, pairs):
    reference = json.loads((ROOT / "check.json").read_text())
    cache = work / "cache"
    if external:
        label, name = prepare_external(external, cache), "plain"
    else:
        verify_files(reference)
        label = name = CANDIDATE
        cache.symlink_to(ROOT / "cache", target_is_directory=True)
    (work / "local").mkdir()
    (work / "local/follow.u32").write_bytes(
        b"".join(struct.pack("<24I", *ids) for ids in reference["prompt_tokens"])
    )
    binaries = {}
    for key in ("direct", "directions"):
        folder = work / key
        folder.mkdir()
        binaries[key] = build(folder, "sessions.cpp", directions=key == "directions", bf16=bool(external))
    settings = {
        "direct": ("direct", 4, True),
        "directions": ("directions", 4, True),
        "serial": ("direct", 1, True),
        "no_prefix": ("direct", 4, False),
    }
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["checkpoint", "pair", "order", "path", "total_ms", "decode_ms", "peak_bytes",
                     "skipped", "tokens_different_from_direct", "token_sha256"])
    reference_ids = None if external else reference["expected_tokens"]
    times = {key: [] for key in settings}
    for i in range(pairs):
        order = list(settings)
        if i % 2:
            order.reverse()
        for j, path in enumerate(order):
            kernel, streams, reuse = settings[path]
            row = session(binaries[kernel], work, name, streams, "follow", reuse)
            if reference_ids is None:
                reference_ids = row["ids"]
            diff = sum(a != b for a, b in zip(row["ids"], reference_ids, strict=True))
            if diff and kernel == "direct":
                raise ValueError(f"{path} changed {diff} direct outputs.")
            token_sha = hashlib.sha256(struct.pack("<96I", *row["ids"])).hexdigest()
            times[path].append(row["total_ms"])
            writer.writerow([label, i + 1, j + 1, path, row["total_ms"], row["decode_ms"], row["rss"],
                             row["skipped"], diff, token_sha])
            sys.stdout.flush()
    for path, ms in times.items():
        print(f"{label} {path}: {96000 / statistics.geometric_mean(ms):.3f} tokens/s", file=sys.stderr)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--external", type=Path, help="one of the three pinned MLX model.safetensors files")
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--prompt", help="complete raw text with the external model instead of timing it")
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--directions", action="store_true", help="use direction lookup for --prompt")
    args = parser.parse_args()
    if args.directions and args.prompt is None:
        parser.error("Use --directions with --prompt. Timing mode compares both kernels automatically.")
    if args.pairs < 1:
        parser.error("Choose at least one pair.")
    with tempfile.TemporaryDirectory() as work:
        if args.prompt is None:
            run(Path(work), args.external, args.pairs)
        else:
            if not args.external:
                parser.error("Use --external for third-party prompts. Use run.py for the release.")
            tokenizer = args.external.with_name("tokenizer.json")
            if not tokenizer.is_file() or digest(tokenizer) != TOKENIZER_SHA:
                parser.error("Place the matching MLX tokenizer.json next to the external weights.")
            label = prepare_external(args.external, Path(work) / "cache")
            eos = 151643 if label == "Qwen3-0.6B-Base-4bit" else 151645
            complete(Path(work), args.prompt, args.tokens, args.directions,
                     external_tokenizer=tokenizer, eos=eos)
