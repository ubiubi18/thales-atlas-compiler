"""Recompute compact Pi benchmark summaries from the recorded measurements."""
import csv
from collections import Counter
from itertools import product
from pathlib import Path
import re
from statistics import mean, median
import sys

if not __debug__:
    raise SystemExit("Run without -O so validation checks remain enabled.")
sys.path.insert(0, str(Path("ref" if Path("ref").is_dir() else "../code").resolve()))
from summarize import records, save, speed


def read(name):
    with (Path("results") / name).open() as f:
        return list(csv.DictReader(f))


def quality():
    candidates = read("aa.csv")
    assert Counter(r["name"] for r in candidates) == Counter(["aaK", "aaI", "aaH", "aaD", "aaE"])
    best = min((r for r in candidates if int(r["bytes"]) < 350_000_000),
               key=lambda r: float(r["validation_ppl"]))
    result, = read("aa-test.csv")
    assert best["name"] == result["winner"] and best["bytes"] == result["bytes"]
    log = Path("results/aaE-ppl.txt").read_text()
    assert best["name"] == "aaE" and "583 chunks, n_ctx=512" in log
    assert float(re.search(r"Final estimate: PPL = ([\d.]+)", log)[1]) == float(result["test_ppl"])
    data = read("aa-mmlu.csv")
    assert len({r["index"] for r in data}) == len(data) == int(result["questions"]) == 1140
    assert set(Counter(r["subject"] for r in data).values()) == {20}
    assert all(r["correct"] in {"0", "1"} for r in data)
    assert sum(int(r["correct"]) for r in data) == int(result["mmlu_correct"])
    assert abs(mean(float(r["nll"]) for r in data) - float(result["mean_choice_nll"])) < 1e-8
    print(best["name"], best["bytes"], "bytes, perplexity", result["test_ppl"],
          "MMLU", result["mmlu_correct"], "/", len(data))


def generation():
    data = records("ag.tsv")
    assert len(data) == 21 and all(r[1] == "compact" for r in data)
    speed("ag")
    rates = {r["runner"]: float(r["decode_tps"]) for r in read("ag-speed.csv")}
    assert set(rates) == {"stock", "both", "iq-runner"}
    times = {(r[2], int(r[3])): float(r[9]) for r in data if r[0] == "trial"}
    for base in ["stock", "both"]:
        gain = 100 * (rates["iq-runner"] / rates[base] - 1)
        wins = sum(times["iq-runner", i] > times[base, i] for i in range(6))
        print(f"iq-runner vs {base} {gain:+.2f}% median decode, {wins}/6 paired wins")


def micro():
    data = records("ag-micro.tsv")
    assert len(data) == 96
    rows = []
    for name, width, height in [("gate", 1024, 3072), ("down", 3072, 1024)]:
        times = {}
        for op, n, m, sample, run, variant, ms in data:
            if op != name:
                continue
            assert (int(n), int(m)) == (width, height) and float(ms) > 0
            key = int(sample), int(run), int(variant)
            assert key not in times
            times[key] = float(ms)
        assert set(times) == set(product(range(4), range(6), range(2)))
        stock, iq = ([times[i, r, v] for i, r in product(range(4), range(6))] for v in range(2))
        rows.append([name, width, height, len(iq), median(stock), median(iq),
                     median(stock) / median(iq), sum(a > b for a, b in zip(stock, iq))])
    save("ag-kernels.csv", "matrix width rows pairs stock_ms local_ms speedup wins", rows)


if __name__ == "__main__":
    quality()
    generation()
    micro()
