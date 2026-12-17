"""Optional second lookup for the nine adaptive atlas projections. Pass REPO SAMPLE [--time]."""

from collections import Counter
import ctypes as ct
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time
import zlib

import numpy as np

import adaptive as ad  # Shared command-line arguments, sample hashes, folds and code layout.


def archive(base, second, ids, marker=127):
    # Stable grouping clusters repeated corrections. Base codes determine the inverse.
    order = np.argsort(base.ravel(), kind="stable")
    compressed = zlib.compress(second.ravel()[order], 6)
    return (
        struct.pack("<I", len(compressed)) + compressed + ids[second == marker].astype("<u2").tobytes()
    )


def expand(base, packet, table, scale, marker=127):
    size = struct.unpack_from("<I", packet)[0]
    grouped = np.frombuffer(zlib.decompress(packet[4 : 4 + size]), "u1")
    second = np.empty_like(base)
    second.ravel()[np.argsort(base.ravel(), kind="stable")] = grouped
    # Read only occupied pairs in wire order, including literals.
    pair, row = np.nonzero(second)
    code = second[pair, row]
    delta = table[code] * (scale * 0.5)
    escape = code == marker
    raw = np.frombuffer(packet, "<u2", offset=4 + size)
    assert len(raw) == int(escape.sum())
    # A literal replaces the pair. Subtract the contribution already in the base.
    delta[escape] = ad.unpack(raw) - table[base[pair[escape], row[escape]]] * scale
    # Group individual corrections by output, preserving column order.
    item, side = np.nonzero(delta)
    order = np.argsort(row[item], kind="stable")
    r = row[item][order]
    col = (2 * pair[item] + side)[order]
    weights = delta[item, side][order]
    pairs, rows = base.shape
    assert 2 * pairs <= 8192 and rows <= 65536
    values, inverse, counts = np.unique(weights, return_inverse=True, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    rank = np.argsort(order)[inverse]
    common = rank < 8
    levels = np.zeros(16, "f4")  # One AVX-512 register.
    levels[: min(8, len(order))] = values[order[:8]]
    codes = ((rank[common] << 13) | col[common]).astype("u2")
    offsets = np.r_[0, np.bincount(r[common], minlength=rows)].cumsum().astype("u4")
    position = np.column_stack((r[~common], col[~common])).astype("u2")
    return offsets, codes, levels, position, weights[~common]


def unpack_sparse(data, shape):
    offset, codes, levels, position, rare = data
    rows = np.repeat(np.arange(shape[0]), np.diff(offset).astype("i8"))
    result = np.zeros(shape, "f4")
    result[rows, codes & 8191] = levels[codes >> 13]
    result[position[:, 0], position[:, 1]] = rare
    return result


def pack(c, table, stats, marker=127):
    scale, first, old = ad.assign(c, table)
    x, h = c["x"], c["counts"]
    target = 2 * (x - old) / scale
    second = ((target[:, None] - table) ** 2).sum(2).argmin(1).astype("u1")
    assert not (second == marker).any()
    refined = old + (0.5 * scale) * table[second]
    misses = (refined != x).any(1)
    stats["pairs"] += int(h.sum())
    stats["axis_only_pairs"] += int(h[((x != old).sum(1) == 1)].sum())
    stats["base_misses"] += int(h[(x != old).any(1)].sum())
    stats["literals"] += int(h[misses].sum())
    stats["energy"] += c["energy"]
    stats["half_sse"] += float(h @ ((refined.astype("f8") - x) ** 2).sum(1))
    base = ad.code_plane(c, first)
    rows, groups = c["s"].shape
    assert (rows, groups * 32) in [(2304, 5120), (5120, 2304)]
    stats["base_bytes"] += base.nbytes + 4
    stats["mxfp4_bytes"] += c["w"].nbytes + c["s"].nbytes
    jobs = {"base": np.frombuffer(scale.tobytes() + base.tobytes(), "u1")}
    half_codes = ad.code_plane(c, second)
    jobs["dense"] = np.frombuffer(np.float32(scale * 0.5).tobytes() + half_codes.tobytes(), "u1")
    for mode in ("half", "exact"):
        plane = half_codes if mode == "half" else ad.code_plane(c, np.where(misses, marker, second))
        packet = archive(base, plane, c["ids"].T, marker)
        stats[mode + "_archive_extra_bytes"] += len(packet)
        start = time.thread_time_ns()
        data = expand(base, packet, table, scale, marker)
        stats[mode + "_setup_ms"] += (time.thread_time_ns() - start) / 1e6
        stats[mode + "_resident_extra_bytes"] += sum(a.nbytes for a in data)
        jobs[mode] = data
        # Decode the actual runtime buffers. Canonicalize signed zero like adaptive.py.
        delta = unpack_sparse(data, (rows, groups * 32))
        restored = table[base.T] * scale + delta.reshape(rows, -1, 2)
        restored[restored == 0] = 0.0
        if mode == "exact":
            expected = ad.unpack(c["ids"])
        else:
            expected = table[base.T] * scale + table[half_codes.T] * (scale * 0.5)
            expected[expected == 0] = 0.0
        np.testing.assert_array_equal(restored.view("u4"), expected.view("u4"))
    return jobs


def build(tmp):
    native, meta = ad.fp4.build(tmp)
    assert native.has_vnni(), "Need AVX-512 VNNI"
    source = Path(__file__).with_suffix(".cpp")
    output = tmp / "refine.so"
    subprocess.run([os.environ.get("CXX", "c++"), *meta["flags"], source, "-o", output], check=True)
    lib = ct.CDLL(str(output))
    ptr, num = ct.c_void_p, ct.c_int
    lib.project_adaptive.argtypes = [num] + [ptr] * 4 + [num]
    lib.add_dense.argtypes = [ptr] * 4 + [num]
    lib.add_sparse.argtypes = [ptr] * 5 + [num, ptr, ptr, num]
    for f in (lib.project_adaptive, lib.add_dense, lib.add_sparse):
        f.restype = None
    return lib, native, meta


def bind(c, table, jobs, lib, native, keep):
    def addr(a):
        assert a.flags.c_contiguous
        keep.append(a)
        return a.ctypes.data

    w, s = c["w"], c["s"]
    rows, groups = s.shape
    x = np.empty(groups * 32, "f4")
    y = np.empty(rows, "f4")
    tail = (addr(x), addr(y), rows)
    lut = addr(table[:128])
    args = (addr(jobs["base"]), lut, *tail)
    local = {
        "base": (lib.project_adaptive, (0, *args)),
        "dense": (lib.add_dense, (addr(jobs["dense"]), lut, *tail)),
    }
    for key in ("half", "exact"):
        data = jobs[key]
        local[key] = (lib.add_sparse, (*map(addr, data), len(data[-1]), *tail))
    for key, mode in (("fp4", 1), ("vnni16", 4)):
        tile = (
            w.reshape(rows // 64, 64, groups, 16).transpose(2, 0, 3, 1)
            if mode == 1
            else w.reshape(rows // 16, 16, groups, 4, 4).transpose(2, 0, 3, 1, 4)
        )
        local[key] = (native.project, (mode, addr(tile.copy()), addr(s.T.copy()), *tail, groups))
    return x, y, local


def prepare(c, table, jobs, lib, native, calls, keep, rng, errors):
    x, y, local = bind(c, table, jobs, lib, native, keep)
    w, s = c["w"], c["s"]
    rows = len(y)
    for key, call in local.items():
        calls.setdefault(key, []).append(call)

    # Check each kernel against independent decoded weights. Ternary probes have
    # exact sums on this sample. Gaussian inputs expose FP32 accumulation differences.
    full = ad.unpack(c["ids"]).reshape(rows, -1).astype("f8")
    scale = np.frombuffer(jobs["base"], "f4", 1)[0]
    indices = jobs["base"][4:].reshape(-1, rows).T
    initial = table[indices].reshape(rows, -1) * scale
    half = (initial + unpack_sparse(jobs["half"], initial.shape)).astype("f8")
    initial = initial.astype("f8")
    for probe in range(-4, 5):
        if probe < 0:
            x[:] = rng.integers(-1, 2, len(x))
            if probe == -4:
                x.fill(0)
            if probe == -3:
                x[::2] = 0
            if probe == -2:
                x[1::2] = 0
        else:
            rng.standard_normal(out=x, dtype="f4")
        ref = full @ x
        oracle = {"base": initial @ x, "half": half @ x, "exact": ref, "fp4": ref}
        oracle["dense"] = oracle["half"]
        for key, (fn, a) in local.items():
            y.fill(np.nan)
            if key in ("dense", "half", "exact"):
                local["base"][0](*local["base"][1])
            fn(*a)
            assert np.isfinite(y).all()
            if key == "vnni16":
                if probe in (-1, 0):
                    np.testing.assert_array_equal(y, ad.fp4.reference_vnni(w, s, x, 16))
            elif probe < 0:
                np.testing.assert_array_equal(y, oracle[key])
            else:
                assert np.linalg.norm(y - oracle[key]) < 1e-5 * np.linalg.norm(oracle[key])
            if probe >= 0:
                errors[key] += float(np.square(y - ref).sum())
        if probe >= 0:
            errors["energy"] += float(ref @ ref)
    return x


def timing(calls, inputs, rng):
    # Time each full variant independently. Split at the point where a base output is ready.
    order = ["dense", "half", "exact", "fp4", "vnni16"]
    trials = {key: [] for key in order + ["base", "increment"]}
    for rep in range(-4, 60):
        for x in inputs:
            rng.standard_normal(out=x, dtype="f4")
        if rep % 2 == 0:
            rng.shuffle(order)
        for key in order if rep % 2 == 0 else reversed(order):
            start = time.thread_time_ns()
            if key in ("dense", "half", "exact"):
                for fn, args in calls["base"]:
                    fn(*args)
                split = time.thread_time_ns()
            for fn, args in calls[key]:
                fn(*args)
            end = time.thread_time_ns()
            if rep >= 0:
                trials[key].append((end - start) / 1e6)
                if key == "exact":
                    trials["base"].append((split - start) / 1e6)
                    trials["increment"].append((end - split) / 1e6)
    return trials


def ratios(trials):
    rates = {}
    for before, after in (
        ("dense", "half"),
        ("fp4", "increment"),
        ("fp4", "exact"),
        ("vnni16", "exact"),
    ):
        rate = np.array(trials[before]) / trials[after]
        rates[after + "_vs_" + before] = dict(
            median_speedup=float(np.median(rate)), wins=int((rate > 1).sum())
        )
    return rates


def main(tmp):
    stats, errors = Counter(), Counter()
    cases, calls, keep, inputs = ad.load(), {}, [], []
    rng = np.random.default_rng(20261217)
    if ad.opts.time:
        lib, native, meta = build(tmp)
    for fold in (39, 19, 0):
        table = ad.train([c for c in cases.values() if c["layer"] != fold])
        stats["base_bytes"] += table[:128].nbytes
        for c in cases.values():
            if c["layer"] == fold:
                jobs = pack(c, table, stats)
                if ad.opts.time:
                    inputs.append(prepare(c, table, jobs, lib, native, calls, keep, rng, errors))
    stats["half_relative_weight_l2_percent"] = 100 * np.sqrt(
        stats.pop("half_sse") / stats.pop("energy")
    )
    report = dict(sample=stats, zlib=zlib.ZLIB_RUNTIME_VERSION)
    if ad.opts.time:
        energy = errors.pop("energy")
        trials = timing(calls, inputs, rng)
        report.update(
            build=meta,
            relative_output_l2_percent={k: 100 * np.sqrt(v / energy) for k, v in errors.items()},
            paired=ratios(trials),
            sweeps_ms=trials,
        )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        main(Path(td))
