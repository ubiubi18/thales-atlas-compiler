"""Losslessly encode MXFP4 scales using block energy from the original FP4 codes.

Requires both pinned samples, little-endian x86-64 Linux, SSSE3 and C++17.
"""

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

import numpy as np


def inputs(repo, sample):
    sys.path.insert(0, str(repo.resolve()))
    sys.dont_write_bytecode = True
    from fp4 import read_expert

    for label in ("source", "validation"):
        manifest = json.loads((repo / "reproduce" / (label + ".json")).read_text())
        for item in manifest:
            hashes = item["sha256"]
            for name in sorted(k for k in hashes if k.endswith(".weight")):
                _, w, s = read_expert(sample, name)
                assert hashlib.sha256(w).hexdigest() == hashes[name]
                assert hashlib.sha256(s).hexdigest() == hashes[name[:-6] + "scale"]
                assert w.size == 16 * s.size
                yield label, name, w.reshape(-1, 16), s.ravel()


def build(tmp):
    source = Path(__file__).with_suffix(".cpp")
    output = tmp / "scale.so"
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-O3",
            "-std=c++17",
            "-mssse3",
            "-fPIC",
            "-shared",
            source,
            "-o",
            output,
        ],
        check=True,
    )
    lib = ct.CDLL(str(output))
    ptr, num = ct.c_void_p, ct.c_int
    lib.encode.argtypes = [ptr, ptr, num, ptr, ptr]
    lib.decode.argtypes = [ptr, ptr, num, ptr, ptr, num, ptr, num]
    return lib


def one_bit_size(scales):
    """One flag per block, plus a 24-bit index and literal for each exception."""
    assert scales.size < 2**24 and scales.size % 8 == 0
    h = np.bincount(scales, minlength=256)
    lo = int((h[:-1] + h[1:]).argmax())
    exc = np.flatnonzero((scales < lo) | (scales > lo + 1))
    records = exc.astype("<u4") | (scales[exc].astype("<u4") << 24)
    flags = np.packbits(scales == lo + 1, bitorder="little")
    packet = struct.pack("<BI", lo, len(exc)) + flags.tobytes() + records.tobytes()
    low, count = struct.unpack_from("<BI", packet)
    bits = np.frombuffer(packet, "u1", scales.size // 8, 5)
    restored = low + np.unpackbits(bits, bitorder="little")
    records = np.frombuffer(packet, "<u4", count, 5 + bits.size)
    restored[records & 0xFFFFFF] = records >> 24
    np.testing.assert_array_equal(restored, scales)
    return len(packet)


def pack(lib, w, s):
    """Fit 64 distributions of four common scale bytes and one escape symbol."""
    levels = np.array([0, 1, 2, 3, 4, 6, 8, 12], "u2") ** 2
    byte = np.arange(256)
    energy = levels[byte & 7] + levels[(byte >> 4) & 7]
    bins = np.minimum(63, energy[w].sum(axis=1, dtype="u2") >> 5)
    vocab = np.full(256, 4, "u1")
    vocab[[120, 121, 119, 122]] = [0, 1, 2, 3]
    sym = vocab[s]
    h = np.bincount(bins * 5 + sym, minlength=64 * 5).reshape(64, 5)
    # Normalize each context to 2^14 slots with at least one per symbol.
    freq = np.floor((h + 0.5) / (h.sum(1, keepdims=True) + 2.5) * (16384 - 5)).astype("<u2") + 1
    freq[np.arange(64), h.argmax(1)] += (16384 - freq.sum(1)).astype("u2")
    assert (freq > 0).all() and (freq.sum(1) == 16384).all()
    raw = np.empty(3 * len(s) + 16, "u1")
    size = lib.encode(w.ctypes.data, s.ctypes.data, len(s), freq.ctypes.data, raw.ctypes.data)
    esc = s[sym == 4]
    # Two sizes, 640 bytes of per-matrix frequencies, rANS bytes and literal bytes.
    return (
        struct.pack("<II", size, len(esc)) + freq.tobytes() + raw[:size].tobytes() + esc.tobytes()
    )


def unpack(lib, w, packet):
    n, k = struct.unpack_from("<II", packet)
    assert len(packet) == 648 + n + k
    freq = np.frombuffer(packet, "<u2", 320, 8)
    stream = np.frombuffer(packet, "u1", n, 648)
    esc = np.frombuffer(packet, "u1", k, 648 + n)
    s = np.empty(len(w), "u1")
    status = lib.decode(
        w.ctypes.data,
        s.ctypes.data,
        len(w),
        freq.ctypes.data,
        stream.ctypes.data,
        n,
        esc.ctypes.data,
        k,
    )
    assert status == 0
    return s


def run(lib, repo, sample):
    rows, jobs = [], []
    for label, name, w, s in inputs(repo, sample):
        packet = pack(lib, w, s)
        restored = unpack(lib, w, packet)
        np.testing.assert_array_equal(restored, s)
        rows.append(
            dict(
                label=label,
                name=name,
                code_bytes=w.nbytes,
                scale_bytes=s.nbytes,
                one_bit_bytes=one_bit_size(s),
                packet_bytes=len(packet),
            )
        )
        jobs.append((w, packet))
    assert len(rows) == 18
    totals = {
        k: sum(r[k] for r in rows)
        for k in ("code_bytes", "scale_bytes", "one_bit_bytes", "packet_bytes")
    }
    raw = totals["code_bytes"] + totals["scale_bytes"]
    compressed = totals["code_bytes"] + totals["packet_bytes"]
    ts = []
    for rep in range(-2, 20):
        start = time.thread_time_ns()
        for w, p in jobs:
            unpack(lib, w, p)
        if rep >= 0:
            ts.append((time.thread_time_ns() - start) / 1e6)
    return dict(
        totals=totals,
        combined_bytes=compressed,
        one_bit_saved_percent=100 * (totals["scale_bytes"] - totals["one_bit_bytes"]) / raw,
        saved_percent=100 * (1 - compressed / raw),
        bits_per_weight=4 * compressed / totals["code_bytes"],
        median_decode_ms=float(np.median(ts)),
        decode_ms=ts,
        matrices=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("sample", type=Path)
    args = parser.parse_args()
    if not __debug__ or sys.byteorder != "little":
        parser.error("Use little-endian Linux with assertions enabled")
    if (
        not Path("/proc/cpuinfo").exists()
        or "ssse3" not in Path("/proc/cpuinfo").read_text().split()
    ):
        parser.error("Requires x86-64 Linux with SSSE3")
    with tempfile.TemporaryDirectory() as td:
        report = run(build(Path(td)), args.repo, args.sample)
    print(json.dumps(report, indent=2, allow_nan=False))
