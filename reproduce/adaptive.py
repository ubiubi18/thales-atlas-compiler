"""Measure symmetric pair quantization, a lossless escape stream, and CPU projections."""

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("repo", type=Path)
parser.add_argument("sample", type=Path)
parser.add_argument("--time", action="store_true", help="Benchmark on AVX-512 BW/VBMI")
opts = parser.parse_args()
if not __debug__:
    parser.error("Enable assertions")
sys.path.insert(0, str(opts.repo.resolve()))
sys.dont_write_bytecode = True
import bench
import fp4


def unpack(ids):
    levels = np.stack([fp4.E2M1[ids & 15], fp4.E2M1[(ids >> 4) & 15]], axis=-1)
    return np.ldexp(levels, (ids.astype("i4")[..., None] >> 8) - 127)


def load(filename="source.json"):
    manifest = json.loads((opts.repo / "reproduce" / filename).read_text())
    hashes = {k: v for shard in manifest for k, v in shard["sha256"].items()}
    assert len(hashes) == 18
    cases = {}
    for key in sorted(k for k in hashes if k.endswith(".weight")):
        _, w, s = fp4.read_expert(opts.sample, key)
        assert hashlib.sha256(w).hexdigest() == hashes[key]
        assert hashlib.sha256(s).hexdigest() == hashes[key[:-6] + "scale"]
        ids = ((s.astype("u2")[:, :, None] << 8) | w.reshape(*s.shape, 16)).reshape(w.shape)
        hist = np.bincount(ids.ravel())
        keys = np.flatnonzero(hist)
        h = hist[keys]
        x = unpack(keys)
        energy = h @ np.square(x.astype("f8")).sum(axis=1)
        rms = np.sqrt(energy / (2 * h.sum()))
        unit = np.float32(2.0 ** np.floor(np.log2(rms)))
        cases[key] = dict(
            layer=int(key.split(".")[1]),
            x=x,
            counts=h,
            unit=unit,
            ids=ids,
            keys=keys,
            energy=float(energy),
            w=w,
            s=s,
        )
    return cases


def representatives(x, h, count):
    """Choose actual pairs by squared error. Improve each choice by one-center swaps."""
    dist = np.square(x[:, None] - x[None, :]).sum(axis=2)
    chosen = []
    cost = np.full(len(h), np.inf)
    for _ in range(count):
        j = np.argmin(h @ np.minimum(cost[:, None], dist))
        chosen.append(j)
        cost = np.minimum(cost, dist[:, j])
    for _ in range(12):
        changed = False
        for i in range(count):
            rest = chosen[:i] + chosen[i + 1 :]
            cost = dist[:, rest].min(axis=1)
            scores = h @ np.minimum(cost[:, None], dist)
            j = scores.argmin()
            if scores[j] < scores[chosen[i]]:
                chosen[i] = j
                changed = True
        if not changed:
            break
    assert len(set(chosen)) == count
    return x[chosen]


def train(cases):
    # Fit on unordered absolute pairs. Angles and lengths both vary with the class.
    x = np.concatenate([np.sort(abs(c["x"] / c["unit"]), axis=1) for c in cases])
    x, inverse = np.unique(x.astype("f8"), axis=0, return_inverse=True)
    h = np.bincount(inverse, weights=np.concatenate([c["counts"] for c in cases]))
    a, b = x.T
    groups = [((a == 0) & (b > 0), 8), ((a == b) & (a > 0), 7), ((a > 0) & (a < b), 24)]
    # Rotate and reflect each choice. Bit 7 negates the entire pair.
    half = [(0.0, 0.0)]
    for mask, n in groups:
        for u, v in representatives(x[mask], h[mask], n):
            if u == 0:
                half.extend([(v, 0), (0, v)])
            elif u == v:
                half.extend([(u, v), (u, -v)])
            else:
                half.extend([(u, v), (u, -v), (v, u), (v, -u)])
    assert len(half) == 127
    pos = np.array(half + [(0.0, 0.0)], "f4")
    table = np.concatenate([pos, -pos])
    assert len(np.unique(table, axis=0)) == 253
    return table


def train_scalar(cases):
    """Fit 16 scalar levels by optimal 1D squared-error clustering on the training fold."""
    values, weights = [], []
    for c in cases:
        rms = np.sqrt(c["energy"] / (2 * c["counts"].sum()))
        values.append(c["x"].ravel() / (2.0 ** np.rint(np.log2(rms))))
        weights.append(np.repeat(c["counts"], 2))
    x, inverse = np.unique(np.concatenate(values).astype("f8"), return_inverse=True)
    h = np.bincount(inverse, weights=np.concatenate(weights))
    # Interval costs follow from prefix sums of frequencies, x and x squared.
    w, wx, wx2 = [np.r_[0, np.cumsum(a)] for a in (h, h * x, h * x * x)]
    n, sx, sx2 = [a[None, :] - a[:, None] for a in (w, wx, wx2)]
    costs = np.where(n > 0, sx2 - sx**2 / np.maximum(n, 1), np.inf)
    best = np.full(len(x) + 1, np.inf)
    best[0] = 0
    trace = []
    for _ in range(16):
        scores = best[:, None] + costs
        trace.append(scores.argmin(axis=0))
        best = scores.min(axis=0)
    end, levels = len(x), []
    for step in reversed(trace):
        start = step[end]
        levels.append((wx[end] - wx[start]) / (w[end] - w[start]))
        end = start
    assert end == 0
    return np.array(levels[::-1], "f4")


def assign_scalar(c, table):
    x = c["x"].astype("f8")
    grid = abs(x).max() / abs(table).max() * np.arange(1, 101) / 100
    scales = np.r_[grid, np.ldexp(c["unit"], np.arange(-2, 3))].astype("f4")
    best = np.inf
    for scale in scales:
        levels = scale * table
        idx = abs(x[:, :, None] - levels).argmin(axis=2).astype("u1")
        decoded = levels[idx]
        cost = c["counts"] @ ((x - decoded) ** 2).sum(axis=1)
        if cost < best:
            best, result = cost, (scale, idx[:, 0] | (idx[:, 1] << 4), decoded)
    return result


def assign(c, table):
    # Determine one power-of-two scale per matrix without changing the table.
    x = c["x"].astype("f8")
    best = np.inf
    for shift in range(-2, 3):
        scale = np.ldexp(c["unit"], shift)
        values = scale * table
        dist = ((x[:, None, :] - values[None, :, :]) ** 2).sum(axis=2)
        ix = dist.argmin(axis=1).astype("u1")
        sse = c["counts"] @ dist[np.arange(len(ix)), ix]
        if sse < best:
            best, result = sse, (scale, ix, values[ix])
    return result


def code_plane(c, ix):
    by_key = np.zeros(65536, dtype="u1")
    by_key[c["keys"]] = ix
    return np.ascontiguousarray(by_key[c["ids"]].T)


def exact_stream(c, table, codes, scale, decoded):
    # Of 256 labels, 253 are distinct. Use the other three to flag corrections.
    # A short literal indexes one of 512 frequent (packed nibble pair, exponent) keys.
    # A long literal carries the full 16-bit key. Dimensions are supplied externally.
    mismatch = np.any(c["x"] != decoded, axis=1)
    rare = c["keys"][mismatch]
    order = np.argsort(-c["counts"][mismatch], kind="stable")
    dictionary = rare[order[:512]].astype("<u2")
    rank = np.full(65536, 65535, dtype="u2")
    rank[rare] = 512
    rank[dictionary] = np.arange(len(dictionary))
    ids = c["ids"]
    stream = codes.T.copy()
    assert not np.isin(stream, [127, 128, 255]).any()
    fixed = rank[ids]
    short = fixed < 512
    long = fixed == 512
    stream[short] = 127 + (fixed[short] >> 8)
    stream[long] = 255
    packet = b"".join(
        [
            np.array(scale, "<f4").tobytes(),
            len(dictionary).to_bytes(2, "little"),
            dictionary.tobytes(),
            stream.tobytes(),
            fixed[short].astype("u1").tobytes(),
            ids[long].astype("<u2").tobytes(),
        ]
    )
    # Verify a complete decode using only the table, dimensions and stored bytes.
    restored = decode(packet, table, ids.shape)
    for i in range(0, len(ids), 128):
        np.testing.assert_array_equal(
            unpack(ids[i : i + 128]).view("u4"), restored[i : i + 128].view("u4")
        )
    return len(packet), int(short.sum() + long.sum())


def decode(packet, table, shape):
    scale = np.frombuffer(packet, "<f4", 1)[0]
    n = int.from_bytes(packet[4:6], "little")
    literals = np.frombuffer(packet, "<u2", n, 6)
    offset = 6 + 2 * n
    indices = np.frombuffer(packet, "u1", int(np.prod(shape)), offset).reshape(shape)
    offset += indices.size
    short = (indices == 127) | (indices == 128)
    long = indices == 255
    low = np.frombuffer(packet, "u1", int(short.sum()), offset)
    high = (indices[short].astype("u2") - 127) << 8
    raw = np.frombuffer(packet, "<u2", offset=offset + low.size)
    assert raw.size == long.sum()
    restored = table[indices] * scale
    restored[short] = unpack(literals[high | low])
    restored[long] = unpack(raw)
    # Match the reference E2M1 table, which decodes both zero codes as positive zero.
    restored[restored == 0] = 0.0
    return restored


def totals(rows, tables=1):
    energy = sum(r["energy"] for r in rows)
    n = sum(r["pairs"] for r in rows)
    return dict(
        pairs=n,
        exact_weights_checked=2 * n,
        residual_zero_percent=100 * (1 - sum(r["misses"] for r in rows) / n),
        relative_l2_percent={
            key: 100 * np.sqrt(sum(r["sse"][key] for r in rows) / energy) for key in rows[0]["sse"]
        },
        atlas_exact_bytes=sum(r["escape_bytes"] for r in rows) + 1024 * tables,
        raw_bytes=sum(r["raw_bytes"] for r in rows),
        lossy_bytes=n + 4 * len(rows) + 1024 * tables,
        raw_codes_zlib_scales=sum(r["raw_codes_zlib_scales"] for r in rows),
        zlib_both=sum(r["zlib_both"] for r in rows),
    )


def evaluate(c, table, levels):
    x, h = c["x"], c["counts"]
    scale, ix, decoded = assign(c, table)
    codes = code_plane(c, ix)
    payload, misses = exact_stream(c, table, codes, scale, decoded)
    jobs = {"adaptive": (codes, table, scale)}
    refs = {"adaptive": decoded}
    for key in ("int4", "polar"):
        s, idx, y = bench.fit_pairs(x, key == "polar", range(1, 101), h)
        jobs[key] = (code_plane(c, idx), bench.DIRS, s)
        refs[key] = y
    s, idx, y = assign_scalar(c, levels)
    refs["scalar"] = y
    jobs["scalar"] = (code_plane(c, idx), levels, s)
    sse = {k: float(h @ np.square(y.astype("f8") - x).sum(axis=1)) for k, y in refs.items()}
    w, s = c["w"].tobytes(), c["s"].tobytes()
    zw, zs = zlib.compress(w, 6), zlib.compress(s, 6)
    assert zlib.decompress(zw) == w and zlib.decompress(zs) == s
    row = dict(
        pairs=len(w),
        energy=c["energy"],
        sse=sse,
        misses=misses,
        scale=float(scale),
        raw_bytes=len(w) + len(s),
        escape_bytes=payload,
        raw_codes_zlib_scales=len(w) + len(zs) + 8,
        zlib_both=len(zw) + len(zs) + 8,
    )
    return row, jobs


def reference(key, codes, table, scale, x):
    # Explicit FP32 operations in input-pair order. No SIMD shuffles.
    out = np.zeros(codes.shape[1], "f4")
    for i, index in enumerate(codes):
        a, b = scale * x[2 * i : 2 * i + 2]
        lo, hi = index & 15, index >> 4
        if key == "adaptive":
            dots = a * table[:, 0] + b * table[:, 1]
            out += dots[index]
        elif key == "polar":
            out += (a * table[0] + b * table[1])[lo] * hi
        elif key == "int4":
            out += a * (lo.astype("f4") - 7) + b * (hi.astype("f4") - 7)
        else:
            out += a * table[lo] + b * table[hi]
    return out


def timing(matrices, tmp):
    flags = [
        "-O3",
        "-std=c++17",
        "-march=native",
        "-ffp-contract=off",
        "-fno-fast-math",
        "-shared",
        "-fPIC",
    ]
    cxx = os.environ.get("CXX", "c++")
    lib = tmp / "test.so"
    subprocess.run([cxx, *flags, HERE / "adaptive.cpp", "-o", lib], check=True)
    fn = ct.CDLL(str(lib)).project_adaptive
    fn.argtypes = [ct.c_int] + [ct.c_void_p] * 4 + [ct.c_int]
    fn.restype = None
    rng = np.random.default_rng(20261217)
    batch = {key: [] for key in ("adaptive", "int4", "polar", "scalar")}
    inputs, buffers = [], []
    for jobs in matrices:
        pairs, rows = jobs["adaptive"][0].shape
        assert (pairs * 2, rows) in [(5120, 2304), (2304, 5120)]
        x = rng.standard_normal(2 * pairs, dtype="f4")
        inputs.append(x)
        for mode, key in enumerate(batch):
            codes, table, scale = jobs[key]
            assert codes.shape == (pairs, rows) and codes.dtype == np.uint8
            assert table.flags.c_contiguous and table.dtype == np.float32
            packet = np.float32(scale).tobytes() + codes.tobytes()
            data = np.frombuffer(packet, "u1")
            y = np.full(rows, np.nan, "f4")
            buffers.append((data, table, y))
            args = (mode, data.ctypes.data, table.ctypes.data, x.ctypes.data, y.ctypes.data, rows)
            fn(*args)
            expected = reference(key, codes, table, scale, x)
            np.testing.assert_array_equal(y.view("u4"), expected.view("u4"))
            batch[key].append(args)
    times = {key: [] for key in batch}
    order = list(batch)
    for i in range(-4, 180):
        for x in inputs:
            rng.standard_normal(out=x, dtype="f4")
        if i % 2 == 0:
            rng.shuffle(order)
        for key in order if i % 2 == 0 else reversed(order):
            jobs = batch[key]
            start = time.thread_time_ns()
            for args in jobs:
                fn(*args)
            elapsed = time.thread_time_ns() - start
            if i >= 0:
                times[key].append(elapsed / 1e6)
    rates = {k: float(np.median(np.asarray(v) / times["adaptive"])) for k, v in times.items()}
    wins = {
        key: int((np.asarray(v) > times["adaptive"]).sum())
        for key, v in times.items()
        if key != "adaptive"
    }
    return dict(
        adaptive_wins=wins,
        compiler=subprocess.check_output([cxx, "--version"], text=True).splitlines()[0],
        flags=flags,
        bit_exact_checks=len(matrices) * len(batch),
        median_paired_speedup=rates,
        sweeps_ms=times,
    )


def main():
    cases = load()
    rows, matrices, reports = {}, [], {}
    for layer in (39, 19, 0):
        training = [c for c in cases.values() if c["layer"] != layer]
        assert len(training) == 6
        table = train(training)
        # Store only one side of each antipodal pair and verify the full reconstruction.
        half = np.frombuffer(table[:128].astype("<f4").tobytes(), "<f4").reshape(128, 2)
        assert np.array_equal(table, np.concatenate([half, -half]))
        table = np.concatenate([half, -half])
        levels = train_scalar(training)
        held_out = []
        for name, c in cases.items():
            if c["layer"] == layer:
                row, jobs = evaluate(c, table, levels)
                rows[name] = row
                held_out.append(row)
                matrices.append(jobs)
        assert len(held_out) == 3
        reports[layer] = totals(held_out)
    report = dict(pooled=totals(list(rows.values()), 3), held_out=reports, matrices=rows)
    if opts.time:
        with tempfile.TemporaryDirectory() as td:
            report["timing"] = timing(matrices, Path(td))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
