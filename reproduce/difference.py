"""Reproduce the difference table experiment or validate its archived paired timings."""
import argparse
import csv
import math
import os
from pathlib import Path
from statistics import median

from fused import run_benchmarks

METHODS = (
    "lookup_raw", "lookup_mask", "mirror_raw", "mirror_mask", "diff22_raw",
    "diff22_mask", "signed16_raw", "signed16_mask", "bf4_inline", "bf4_mask",
)
OUTPUTS = {"fp8": 58368, "experts": 30720}


def summarize(path):
    trials = {job: {name: {} for name in METHODS} for job in OUTPUTS}
    with path.open() as f:
        for record in csv.DictReader(f):
            job, method = record["job"], record["method"]
            key = int(record["cpu"]), int(record["sweep"])
            row = trials[job][method]
            ms = float(record["ms"])
            expected = "outliers" if key[1] % 4 in (0, 3) else "normal"
            if (key in row or not 0 < ms < math.inf or int(record["outputs"]) != OUTPUTS[job]
                    or record["input"] != expected or int(record["differing_vs_reference"])
                    or float(record["squared_error"]) != 0):
                raise ValueError(f"Bad measurement for {job} {method} at {key}")
            row[key] = ms
    keys = trials["fp8"]["lookup_raw"].keys()
    if not keys or any(row.keys() != keys for job in trials.values() for row in job.values()):
        raise ValueError("Incomplete paired sweep")
    for job, rows in trials.items():
        raw, mirror = rows["lookup_raw"], rows["mirror_raw"]
        print(f"{job}, {len(keys)} sweeps, {len(keys)*OUTPUTS[job]:,} identical outputs per method")
        print("method         median_ms  ms/raw  ms/mirror  wins_raw  wins_mirror")
        for name, row in rows.items():
            ratio = median(row[k] / raw[k] for k in keys)
            vs_mirror = median(row[k] / mirror[k] for k in keys)
            wins = sum(row[k] < raw[k] for k in keys)
            wins_mirror = sum(row[k] < mirror[k] for k in keys)
            print(f"{name:14} {median(row.values()):9.4f}  {ratio:6.3f}  {vs_mirror:9.3f}  "
                  f"{wins:8}  {wins_mirror:11}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=Path, help="CSV to summarize, or new output with --sample")
    parser.add_argument("--sample", type=Path, help="folder with both verified expert samples")
    parser.add_argument("--cores", type=int, nargs="+", help="CPU IDs to test sequentially")
    parser.add_argument("--smoke", action="store_true", help="two sweeps per workload")
    args = parser.parse_args()
    if args.sample:
        path = args.trials or Path("difference-run.csv")
        if path.exists():
            parser.error(f"{path} exists. Choose a new --trials path.")
        cores = args.cores or [min(os.sched_getaffinity(0))]
        run_benchmarks(args.sample, path, [(cores, 32, 61000, ["-DFUSED_DIFFERENCE"])], args.smoke)
    else:
        path = args.trials or Path(__file__).with_name("difference_trials.csv")
    summarize(path)
