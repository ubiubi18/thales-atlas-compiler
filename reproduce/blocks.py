"""Measure standalone TAB1 packets. Each decode starts in a separate process."""

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request

import zstandard as zstd

HERE = Path(__file__).resolve().parent
MODES = ("scale", "palette", "palette_count")
TRAIN, TEST = 4096, 8192


def check(data, digest):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch, expected {digest}")


def window(item, folder, fetch):
    def read(field):
        start, stop, digest = item[field]
        path = folder / (item["name"] + "." + field)
        if path.exists():
            data = path.read_bytes()
            check(data, digest)
            return data
        if not fetch:
            raise FileNotFoundError(f"{path} missing. Pass --fetch to download.")
        span = f"{start}-{stop - 1}"
        request = urllib.request.Request(item["url"], headers={"Range": "bytes=" + span})
        with urllib.request.urlopen(request, timeout=90) as f:
            if f.status != 206 or not f.getheader("Content-Range", "").startswith(f"bytes {span}/"):
                raise ValueError(f"Incorrect range for {path.name}")
            data = f.read(stop - start + 1)
        check(data, digest)
        with path.open("xb") as f:
            f.write(data)
        return data

    codes, scales = read("weight"), read("scale")
    if len(scales) != 13312 or len(codes) != 16 * len(scales):
        raise ValueError("Unexpected window size")
    # Keep the original 1,024-block gap between calibration and evaluation.
    return (item["name"], codes[-16 * TEST:] + scales[-TEST:],
            codes[:16 * TRAIN] + scales[:TRAIN])


def full_matrices(folder):
    sys.path.insert(0, str(HERE.parent))
    from fp4 import read_expert

    for manifest in ("source.json", "validation.json"):
        for item in json.loads((HERE / manifest).read_text()):
            hashes = item["sha256"]
            for name in sorted(k for k in hashes if k.endswith(".weight")):
                _, w, s = read_expert(folder, name)
                check(w, hashes[name])
                check(s, hashes[name[:-6] + "scale"])
                yield name, w.tobytes() + s.tobytes(), None


def measure(binary, name, raw, calibration):
    packet = binary.with_suffix(".tab")
    train = binary.with_suffix(".raw")

    row = dict(name=name, raw=len(raw))
    frame = zstd.ZstdCompressor(level=3).compress(raw)
    if zstd.ZstdDecompressor().decompress(frame) != raw:
        raise ValueError(f"Zstandard mismatch on {name}")
    row["zstd3"] = len(frame)
    for mode, label in enumerate(MODES):
        args = [binary, "pack", str(mode)]
        if calibration:
            train.write_bytes(calibration)
            args.append(train)
        with packet.open("wb") as target:
            subprocess.run(args, input=raw, stdout=target, check=True)
        if calibration:
            train.unlink()
        with packet.open("rb") as source:
            restored = subprocess.check_output([binary, "unpack"], stdin=source)
        if restored != raw:
            raise ValueError(f"Round trip failed on {name} mode {label}")
        row[label] = packet.stat().st_size
    row["packet_sha256"] = hashlib.sha256(packet.read_bytes()).hexdigest()
    return row


def summary(rows):
    sizes = {k: sum(r[k] for r in rows) for k in ("raw", "zstd3", *MODES)}
    weights = sizes["raw"] // 17 * 32
    return dict(matrices=len(rows), verified_weights=weights, verified_scales=weights // 32,
                bytes=sizes, bits_per_weight={k: 8 * n / weights for k, n in sizes.items()},
                saved_percent=100 * (1 - sizes["palette_count"] / sizes["raw"]),
                wins={k: sum(r["palette_count"] < r[k] for r in rows)
                      for k in ("scale", "palette", "zstd3")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path, help="Cache for 40 expert windows")
    parser.add_argument("--fetch", action="store_true", help="Download missing ranges (9 MB total)")
    parser.add_argument("--full", type=Path, help="Also test both sets of nine full expert matrices")
    args = parser.parse_args()
    if args.fetch:
        args.sample.mkdir(parents=True, exist_ok=True)
    windows = json.loads((HERE / "blocks_ranges.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / "blocks"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3", "-DNDEBUG",
                        HERE / "blocks.cpp", "-o", binary], check=True)
        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            samples = pool.map(lambda item: window(item, args.sample, args.fetch), windows)
            rows = [measure(binary, *sample) for sample in samples]
        result = {"held_out": dict(summary=summary(rows), samples=rows)}
        if args.full:
            rows = [measure(binary, *sample) for sample in full_matrices(args.full)]
            result["full"] = dict(summary=summary(rows), samples=rows)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
