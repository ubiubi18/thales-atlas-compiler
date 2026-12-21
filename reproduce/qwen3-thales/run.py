# SPDX-License-Identifier: MIT
"""Replay the released four-stream workload or complete a short text on Apple Silicon."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


def verify_files(reference):
    for name, expected in reference["sha256"].items():
        path = ROOT / name
        if not path.is_file():
            raise SystemExit(f"Missing {name}. Run this inside the extracted model release.")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise SystemExit(f"File does not match the release: {name}")


def build(directory, source):
    binary = directory / "qwen3"
    subprocess.run(
        ["clang++", "-std=c++17", "-O3", "-mcpu=apple-m1", "-ffp-contract=off",
         "-Wall", "-Wextra", "-Werror", "-I", str(ROOT), "-I", str(ROOT.parent),
         str(ROOT / source), "-o", str(binary)], check=True,
    )
    return str(binary)


def check(directory, reference):
    (directory / "local").mkdir()
    (directory / "cache").symlink_to(ROOT / "cache", target_is_directory=True)
    inputs = b"".join(struct.pack("<24I", *ids) for ids in reference["prompt_tokens"])
    (directory / "local/follow.u32").write_bytes(inputs)
    binary = build(directory, "sessions.cpp")
    raw = subprocess.check_output(
        [binary, "run", "qwen3-thales", "follow", "4", "32", "1", "1"],
        cwd=directory, text=True,
    )
    report = json.loads(raw)
    if report["ids"] != reference["expected_tokens"] or report["skipped"] != 128:
        raise SystemExit("The run differed from the recorded four-stream session.")
    print("All 96 generated token IDs matched. Reused 128 input positions.")
    print(f"This session produced {96000 / report['total_ms']:.2f} tokens/s across four streams.")


def complete(directory, prompt, steps):
    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise SystemExit("For text prompts, install tokenizers with python3 -m pip install tokenizers")
    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not ids or steps < 1 or len(ids) + steps > 64:
        raise SystemExit(f"Use a nonempty prompt and 1 or more new tokens, 64 total. Input length: {len(ids)}.")
    binary = build(directory, "complete.cpp")
    data = subprocess.check_output(
        [binary, str(steps), *map(str, ids)], cwd=ROOT, text=True,
    )
    print(prompt + tokenizer.decode([int(token) for token in data.split()]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="replay the recorded 12 requests")
    parser.add_argument("prompt", nargs="?", help="plain text to continue")
    parser.add_argument("--tokens", type=int, default=8, help="maximum number of new tokens")
    args = parser.parse_args()
    if args.check == (args.prompt is not None):
        parser.error("Choose --check or provide a prompt.")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("This runner needs a native Apple Silicon macOS environment.")
    reference = json.loads((ROOT / "check.json").read_text())
    verify_files(reference)
    with tempfile.TemporaryDirectory() as work:
        if args.check:
            check(Path(work), reference)
        else:
            complete(Path(work), args.prompt, args.tokens)


if __name__ == "__main__":
    main()
