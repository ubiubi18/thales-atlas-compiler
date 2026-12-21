# SPDX-License-Identifier: MIT
"""Exact direction counts in matching Qwen3 key columns, before and after the affine correction."""

import argparse
import csv
import json
import math
import mmap
from pathlib import Path
import random
import struct
import sys

from benchmark import SOURCE_SHA, digest
from compare_directions import EXTERNAL

# For each key projection, sample the first adjacent pair in each group of 64.
# A score can only be reused across rows in the same layer and column pair.
ROWS = 1024
GROUPS = 16


def bf16(bits):
    """Exact signed integer in units of the smallest BF16 subnormal."""
    exponent = (bits >> 7) & 255
    if exponent == 255:
        raise ValueError("Nonfinite BF16 value")
    magnitude = bits & 127
    if exponent:
        magnitude = (magnitude + 128) << (exponent - 1)
    return -magnitude if bits >> 15 else magnitude


def tally(pairs):
    values = set()
    directions = set()
    zeros = 0
    for a, b in pairs:
        g = math.gcd(a, b)
        if g == 0:
            zeros += 1
        else:
            values.add((a, b))
            directions.add((a // g, b // g))
    return zeros, len(values), len(directions)


def sample(buf, full):
    n, = struct.unpack_from("<Q", buf)
    header = json.loads(buf[8:8+n])

    def offset(name, dtype, width):
        item = header[name]
        if item["shape"] != [ROWS, width] or item["dtype"] != dtype:
            raise ValueError(f"Unexpected layout in {name}")
        return 8 + n + item["data_offsets"][0]

    for layer in range(28):
        stem = f"model.layers.{layer}.self_attn.k_proj."
        weights = offset(stem + "weight", "BF16" if full else "U32", 1024 if full else 128)
        if not full:
            scales = offset(stem + "scales", "BF16", GROUPS)
            biases = offset(stem + "biases", "BF16", GROUPS)
        for group in range(GROUPS):
            if full:
                yield "bf16", tally(
                    tuple(map(bf16, struct.unpack_from("<HH", buf, weights + i * 128)))
                    for i in range(group, ROWS * GROUPS, GROUPS)
                )
            else:
                codes, actual = [], []
                for i in range(group, ROWS * GROUPS, GROUPS):
                    byte = buf[weights + i * 32]
                    a, b = byte & 15, byte >> 4
                    scale = bf16(struct.unpack_from("<H", buf, scales + 2*i)[0])
                    bias = bf16(struct.unpack_from("<H", buf, biases + 2*i)[0])
                    codes.append((a, b))
                    actual.append((scale*a + bias, scale*b + bias))
                yield "codes", tally(codes)
                yield "with_scale_and_bias", tally(actual)


def summary(writer, label, rows):
    counts = {}
    for kind, values in rows:
        counts.setdefault(kind, []).append(values)
    for kind, runs in counts.items():
        zeros, distinct, directions = map(sum, zip(*runs))
        active = len(runs)*ROWS - zeros
        writer.writerow([label, kind, len(runs), active, zeros, distinct, directions,
                         round(directions / len(runs), 3), round(active / directions, 3)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["checkpoint", "representation", "positions", "nonzero_pairs", "zeros",
                     "distinct_nonzero_pairs", "directions", "mean_directions", "pairs_per_direction"])
    for path in args.files:
        sha = digest(path)
        if sha not in EXTERNAL and sha != SOURCE_SHA:
            parser.error("Use a pinned MLX file or the original Qwen3-0.6B-Base BF16 file.")
        with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
            summary(writer, EXTERNAL.get(sha, "Qwen3-0.6B-Base"), sample(data, sha == SOURCE_SHA))
    rng = random.Random(41829)
    summary(writer, "uniform_random_4bit", (
        ("codes", tally((rng.randrange(16), rng.randrange(16)) for i in range(ROWS)))
        for pos in range(28 * GROUPS)
    ))
