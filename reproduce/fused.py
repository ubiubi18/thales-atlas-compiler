"""Summarize the archived trials, or run the same screening and confirmation kernels."""

import argparse
import csv
import io
import math
import os
from pathlib import Path
from statistics import median
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
FIELDS = "cpu job sweep input method ms outputs differing_vs_reference squared_error energy".split()
JOBS = {
    "projection": "row row8 lookup lookup_raw lookup_mask mirror_raw mirror_mask repo_vnni8 "
    "repo_vnni16 vnni8_raw vnni8_mask vnni16_raw vnni16_mask vnni8_inline "
    "vnni16_inline previous",
    "fp8": "lookup bf_raw bf_mask bf4_raw bf4_mask bf_inline bf4_inline",
    "experts": "lookup bf_raw bf_mask bf4_raw bf4_mask bf_inline bf4_inline",
    "confirm": "bf4_inline bf4_mask",
}


def summarize(path):
    trials = {
        job: {key: {} for key in methods.split()} for job, methods in JOBS.items()
    }
    with path.open() as f:
        for r in csv.DictReader(f):
            job = r["job"]
            group = trials[job][r["method"]]
            key = int(r["cpu"]), int(r["sweep"])
            ms = float(r["ms"])
            if key in group or not 0 < ms < math.inf:
                raise ValueError(f"Bad measurement at {key}")
            if job == "confirm" and (
                int(r["differing_vs_reference"]) or int(r["outputs"]) != 30720
            ):
                raise ValueError(f"Invalid confirmation at {key}")
            group[key] = ms
    for job, methods in trials.items():
        first = next(iter(methods.values()))
        if not first or any(row.keys() != first.keys() for row in methods.values()):
            raise ValueError(f"Incomplete {job} sweep")
        print(job, len(first), "paired sweeps")
        for name, row in methods.items():
            print(f"  {name:16s} {median(row.values()):.6f} ms")
    a, b = trials["confirm"].values()
    print(f"Median paired native / mask {median(a[k] / b[k] for k in a):.6f}")
    print(f"Mask wins {sum(b[k] < a[k] for k in a)}/{len(a)}")
    print(f"{30720 * len(a):,} final output values matched bit for bit")


def run_benchmarks(sample, path, runs, short):
    from blocks import full_matrices

    flags = set(
        next(
            s
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("flags")
        ).split()
    )
    required = {
        "avx512f",
        "avx512bw",
        "avx512vl",
        "avx512vbmi",
        "avx512_vnni",
        "avx512_bf16",
    }
    if required - flags:
        raise RuntimeError(f"Missing CPU features {sorted(required - flags)}")
    with tempfile.TemporaryDirectory() as tmp:
        data, binary = Path(tmp) / "matrices", Path(tmp) / "bench"
        with data.open("wb") as target:
            for i, (name, raw, _) in enumerate(full_matrices(sample)):
                kind = i % 3 + 1
                if not name.endswith(f".w{kind}.weight") or len(raw) != 6266880:
                    raise ValueError(f"Unexpected matrix {name}")
                target.write(struct.pack("<I", 5120 if kind == 2 else 2304))
                target.write(raw)
        output = io.StringIO()
        out = csv.writer(output, lineterminator="\n")
        out.writerow(FIELDS)
        for cpus, reps, seed, extra in runs:
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-march=native",
                    "-ffp-contract=off",
                    "-fno-fast-math",
                    *extra,
                    HERE / "fused.cpp",
                    "-o",
                    binary,
                    "-lz",
                    "-l:libdeflate.so.0",
                ],
                check=True,
            )
            for cpu in cpus:
                run = subprocess.run(
                    [
                        "taskset",
                        "-c",
                        str(cpu),
                        binary,
                        data,
                        "2" if short else str(reps),
                        str(seed + cpu),
                    ],
                    stdout=subprocess.PIPE,
                    text=True,
                    check=True,
                )
                rows = csv.reader(run.stdout.splitlines())
                next(rows)
                for row in rows:
                    out.writerow([cpu, *row])
        with path.open("x") as f:
            f.write(output.getvalue())


def benchmark(sample, path, cores, pairs, short):
    runs = [
        (cores, 48, 61000, []),
        (pairs, 96, 86000, ["-DFUSED_CONFIRM"]),
    ]
    run_benchmarks(sample, path, runs, short)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample", type=Path, help="directory with both verified expert samples"
    )
    parser.add_argument(
        "--trials", type=Path, help="CSV to summarize, or new output CSV with --sample"
    )
    parser.add_argument("--cores", type=int, nargs="+", help="screening CPU IDs")
    parser.add_argument("--pairs", type=int, nargs="+", help="confirmation CPU IDs")
    parser.add_argument("--smoke", action="store_true", help="two sweeps per test")
    args = parser.parse_args()
    if args.sample:
        path = args.trials or Path("fused-run.csv")
        if path.exists():
            parser.error(f"{path} exists. Choose a new --trials path.")
        default = [min(os.sched_getaffinity(0))]
        benchmark(
            args.sample, path, args.cores or default, args.pairs or default, args.smoke
        )
    else:
        path = args.trials or HERE / "fused_trials.csv"
    summarize(path)
