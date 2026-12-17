"""Measure lossless random access to a pinned DeepSeek FP8 Engram sample."""
import argparse
import concurrent.futures
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import urllib.request

import numpy as np
import zstandard as zstd

HEADS, ROWS, WIDTH = 24, 8192, 264
PAGE, COUNT = 4096, 19
MODES = {"raw": 0, "sequential": 1, "interleaved4": 4}


def sample(folder, fetch, layer, info):
    def read(head):
        entry = info["heads"][head]
        parts = []
        for kind, width, offset in [("scale", 8, 256 * info["rows"]), ("weight", 256, 0)]:
            path = folder / f"{layer}_{head:02}_{kind}.bin"
            length = ROWS * width
            missing = not path.exists()
            if missing:
                if not fetch:
                    raise FileNotFoundError(f"{path} missing. Pass --fetch to download.")
                start = info["data_start"] + offset + entry["row"] * width
                span = f"{start}-{start + length - 1}"
                request = urllib.request.Request(info["url"], headers={"Range": "bytes=" + span})
                with urllib.request.urlopen(request, timeout=90) as f:
                    if f.status != 206 or not f.getheader("Content-Range", "").startswith(f"bytes {span}/"):
                        raise ValueError(f"Incorrect byte range for {path.name}")
                    data = f.read(length + 1)
            else:
                data = path.read_bytes()
            if len(data) != length or hashlib.sha256(data).hexdigest() != entry[kind]:
                raise ValueError(f"Invalid length or SHA-256 for {path.name}")
            if missing:
                with path.open("xb") as f:
                    f.write(data)
            parts.append(np.frombuffer(data, "u1").reshape(ROWS, width))
        return parts

    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        return [np.stack(parts) for parts in zip(*pool.map(read, range(HEADS)))]


def frequencies(scales, weights):
    # Train on the first half of each head. Reserve a count for every byte.
    s = scales[:, :ROWS // 2].ravel().astype("i4")
    w = weights[:, :ROWS // 2].reshape(-1, 32)
    context = np.clip(s - 118, 0, 4)
    hist = [np.bincount(s, minlength=256)]
    hist.extend(np.bincount(w[context == i].ravel(), minlength=256) for i in range(5))
    h = np.stack(hist).astype("f8")
    freq = 1 + np.floor((16384 - 256) * h / np.maximum(h.sum(1, keepdims=True), 1))
    freq[np.arange(6), h.argmax(1)] += 16384 - freq.sum(1)
    return freq.astype("<u2")


def pack(lib, raw, freq):
    lib.init(freq.ctypes.data)
    n = len(raw)
    stream = np.empty(n * (2 * WIDTH + 4), "u1")
    offsets = np.empty(n + 1, "u4")
    lib.encode(raw.ctypes.data, n, stream.ctypes.data, offsets.ctypes.data)
    pages = np.zeros(((n + COUNT - 1) // COUNT, PAGE), "u1")
    spill = bytearray()
    moved = 0
    for i, page in enumerate(pages):
        first = i * COUNT
        off = offsets[first:first + COUNT + 1]
        start, stop = int(off[0]), int(off[-1])
        ends = off[1:] - start + 2 * COUNT
        if ends[-1] > PAGE:
            # Flag the trailing rows. The last eight page bytes point to their spill area.
            cut = int(np.searchsorted(ends, PAGE - 8, side="right"))
            pointer = pages.nbytes + len(spill)
            page[-8:] = np.frombuffer(pointer.to_bytes(8, "little"), "u1")
            spill.extend(stream[off[cut]:stop].tobytes())
            stop = int(off[cut])
            moved += len(ends) - cut
            ends[cut:] = (off[cut + 1:] - stop) | 0x8000
        page[:2 * len(ends)] = ends.astype("<u2").view("u1")
        page[2 * COUNT:2 * COUNT + stop - start] = stream[start:stop]
    packed = np.concatenate([pages.ravel(), np.frombuffer(spill, "u1")])
    return packed, moved, len(spill)


def gather(lib, lanes, data, ids, dest):
    lib.gather(lanes, data.ctypes.data, ids.ctypes.data, ids.size, dest.ctypes.data)


def verify_file(lib, path, raw, freq, packed):
    with path.open("xb") as f:
        f.write(freq.tobytes().ljust(PAGE, b"\0"))
        packed.tofile(f)
    disk = np.memmap(path, dtype="u1", mode="r")
    lib.init(disk.ctypes.data)
    ids = np.random.default_rng(42).permutation(len(raw)).astype("u4")
    expected = raw[ids]
    for lanes in (1, 4):
        out = expected ^ 255
        # Exercise a partial batch and the scalar tail.
        for batch, dest in [(ids[:-3], out[:-3]), (ids[-3:], out[-3:])]:
            gather(lib, lanes, disk[PAGE:], batch, dest)
        np.testing.assert_array_equal(out, expected)
    return disk.size


def timings(lib, raw, packed):
    rng = np.random.default_rng(20261217)
    trials = {name: [] for name in MODES}
    groups = 512
    out = np.empty((groups * HEADS, WIDTH), "u1")
    for sweep in range(-2, 20):
        ids = rng.integers(0, ROWS, (groups, HEADS), dtype="u4")
        ids += np.arange(HEADS, dtype="u4") * ROWS
        for name in rng.permutation(list(MODES)):
            lanes = MODES[name]
            data = packed if lanes else raw
            t = time.thread_time_ns()
            gather(lib, lanes, data, ids, out)
            elapsed = time.thread_time_ns() - t
            if sweep >= 0:
                trials[name].append(elapsed / (1000 * groups))
            np.testing.assert_array_equal(out, raw[ids.ravel()])
    return trials


def run(lib, folder, fetch, layer, info, tmp):
    scales, weights = sample(folder, fetch, layer, info)
    raw = np.concatenate([scales, weights], axis=-1).reshape(-1, WIDTH)
    freq = frequencies(scales, weights)
    packed, moved, spill = pack(lib, raw, freq)
    size = verify_file(lib, tmp / f"{layer}.bin", raw, freq, packed)
    trials = timings(lib, raw, packed)
    zbytes = 8  # Two frame lengths. No random-access index.
    for arr in (weights, scales):
        frame = zstd.ZstdCompressor(level=3).compress(arr)
        assert zstd.ZstdDecompressor().decompress(frame) == arr.tobytes()
        zbytes += len(frame)
    full = info["rows"]
    estimate = PAGE * (1 + (full + COUNT - 1) // COUNT) + round(spill * full / len(raw))
    return dict(verified_rows=len(raw), raw_bytes=raw.nbytes, packed_bytes=size,
                zstd3_bytes=zbytes, spill_rows=moved, spill_bytes=spill,
                table_bytes=full * WIDTH, estimated_packed_bytes=estimate,
                median_us_per_24={k: float(np.median(v)) for k, v in trials.items()},
                trials_us_per_24=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--fetch", action="store_true", help="Download missing ranges (104 MB total)")
    args = parser.parse_args()
    if not __debug__ or sys.byteorder != "little":
        parser.error("Use little-endian Python with assertions enabled")
    if args.fetch:
        args.sample.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(__file__).with_name("engram_ranges.json").read_text())
    with tempfile.TemporaryDirectory() as td:
        so = Path(td) / "engram.so"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-march=native",
                        "-shared", "-fPIC", Path(__file__).with_suffix(".cpp"), "-o", so], check=True)
        lib = ct.CDLL(str(so))
        ptr, num = ct.c_void_p, ct.c_uint32
        lib.init.argtypes = [ptr]
        lib.encode.argtypes = [ptr, num, ptr, ptr]
        lib.gather.argtypes = [num, ptr, ptr, num, ptr]
        lib.init.restype = lib.encode.restype = lib.gather.restype = None
        layers = {k: run(lib, args.sample, args.fetch, k, v, Path(td)) for k, v in manifest.items()}
    totals = {k: sum(layer[k] for layer in layers.values())
              for k in layers["1"] if isinstance(layers["1"][k], int)}
    totals["sum_of_medians_us_per_48"] = {
        k: sum(layer["median_us_per_24"][k] for layer in layers.values()) for k in MODES
    }
    print(json.dumps(dict(totals=totals, layers=layers), indent=2))


if __name__ == "__main__":
    main()
