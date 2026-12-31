"""Recompute the original paired KV benchmark from per-request integer counters."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import hashlib
import json
import random

RESULTS = Path(__file__).resolve().parent / "results"
ARMS = ("private", "shared")
BYTES_PER_SLOT = 36 * 2 * 1024 * 4
PPM = 1_000_000


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read_csv(name):
    with (RESULTS / name).open(newline="", encoding="ascii") as f:
        for record in csv.DictReader(f):
            yield {k: v if k in ("pattern", "phase", "arm", "control") else int(v)
                   for k, v in record.items()}


def prompts(seed, b, n, p):
    """Regenerate the synthetic token rows. The seed belongs to one launch."""
    rng = random.Random(seed)
    template = [1 + rng.randrange(119999) for _ in range(n)]
    for j in range(b):
        row = template[:p] + [1 + rng.randrange(119999) for _ in range(n - p)]
        if p < n and b > 1:
            row[p] = 120000 + seed % 1800 * 16 + j
        yield row


def median(values):
    seq = sorted(values)
    return (seq[(len(seq) - 1) // 2] + seq[len(seq) // 2] + 1) // 2


def rounded(n, d):
    return (n + d // 2) // d


def interval(launches, seed):
    # Draw two launches with replacement, then paired rounds within each draw.
    rng = random.Random(seed)
    draws = []
    for _ in range(5000):
        sample = []
        for _ in launches:
            rounds = launches[rng.randrange(len(launches))]
            sample.extend(rounds[rng.randrange(len(rounds))] for _ in rounds)
        draws.append(median(sample))
    draws.sort()
    return draws[124], draws[4874]


def summary(cell, arms, arm):
    pattern, b, n, p = cell
    samples = arms[arm]
    rounds = 5 if n <= 128 else 3
    keys = [(i, j) for i in range(2) for j in range(rounds)]
    require(set(samples) == set(keys), (cell, arm, "missing round"))

    def ratio(metric):
        return [rounded(arms["private"][k][metric] * PPM, samples[k][metric]) for k in keys]

    def bounds(ratios):
        return interval([ratios[:rounds], ratios[rounds:]], 92033197 + b + n)

    def rate(tokens, metric):
        return median(rounded(tokens * 10**12, r[metric]) for r in samples.values())

    wall, decode = ratio("returned_ns"), ratio("decode_ns")
    lo, hi = bounds(wall)
    dlo, dhi = bounds(decode)
    counters = ("boot_ns setup_ns first_ns decode_ns wall_ns returned_ns kv_bytes backing_kv "
                "device_delta scratch_bytes metal_allocated resident footprint peak_footprint")
    medians = {m: median(r[m] for r in samples.values()) for m in counters.split()}
    return dict(pattern=pattern, b=b, n=n, p=p, arm=arm, control="private", rounds=len(keys),
                ratio_ppm=median(wall), lo=lo, hi=hi, wins=sum(x > PPM for x in wall),
                process0_ppm=median(wall[:rounds]), process1_ppm=median(wall[rounds:]),
                first_ratio_ppm=median(ratio("first_ns")), decode_ratio_ppm=median(decode),
                decode_lo=dlo, decode_hi=dhi,
                prefill_milli_tps=rate(n*b, "first_ns"), prefill_each_milli_tps=rate(n, "first_ns"),
                decode_milli_tps=rate(3*b, "decode_ns"), decode_each_milli_tps=rate(3, "decode_ns"),
                answer_milli_tps=rate(4*b, "returned_ns"), answer_each_milli_tps=rate(4, "returned_ns"),
                **medians)


def verify_artifacts():
    sums = (RESULTS / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    expected = {"requests.csv", "summary.csv", "kernels.csv", "prefill.csv", "oracle.json"}
    for line in sums:
        digest, name = line.split()
        require(name in expected, name)
        expected.remove(name)
        require(hashlib.sha256((RESULTS / name).read_bytes()).hexdigest() == digest, name)
    require(not expected, "missing evidence")

    examples = defaultdict(list)
    for r in read_csv("prefill.csv"):
        b, n, p = r["streams"], r["tokens"], r["prefix"]
        require(r["private_slots"] == b*n and r["shared_slots"] == p + b*(n-p), r)
        require(r["private_ns"] > 0 and r["shared_ns"] > 0 and r["shared_first"] in (0, 1), r)
        examples[b, n, p].append(r)
    require(set(examples) == {(4, 12, 6), (16, 512, 512), (16, 512, 256), (16, 512, 0)}, "prefill grid")
    for shape, rows in examples.items():
        require([r["round"] for r in rows] == list(range(5)), shape)
        timings = [median(r[k] for r in rows) for k in ("private_ns", "shared_ns")]
        print("Single-layer prefill", shape, "median ns", *timings)


def verify():
    verify_artifacts()
    by_pair = defaultdict(dict)
    seeds = {}
    counts = Counter()
    for r in read_csv("requests.csv"):
        b, n, p, k = (r[key] for key in ("b", "n", "p", "k"))
        phase, arm, seed = r["phase"], r["arm"], r["seed"]
        key = (phase, seed, r["rep"])
        require(phase in ("warm", "trace", "cold") and arm in ARMS and arm not in by_pair[key], key)
        by_pair[key][arm] = r
        pattern = "single" if b == 1 else "same" if p == n else "partial" if p else "unrelated"
        require(pattern == r["pattern"] and 0 <= p <= n and n + k - 1 <= 1152, key)
        require(b in (1, 4, 8, 16) and n > 0 and k in (1, 2, 3, 4), key)
        case = (b, n, p, k, r["launch"])
        if seed not in seeds:
            seeds[seed] = case
            rows = list(prompts(seed, b, n, p))
            common = next((i for i in range(n) if any(a[i] != rows[0][i] for a in rows)), n)
            require((0 if b == 1 else common) == p, key)
        require(seeds[seed] == case, key)
        cut = p if arm == "shared" else 0
        slots = cut + b * (n + k - 1 - cut)
        require(r["cut"] == cut and r["kv_bytes"] == slots * BYTES_PER_SLOT <= r["backing_kv"], key)
        require(r["returned_ns"] >= r["wall_ns"] >= r["first_ns"] + r["decode_ns"], key)
        require(r["matched_words"] == (151936 * b * k if phase == "trace" and arm == "shared" else 0), key)
        require(r["saturations"] == r["id_errors"] == r["digest_errors"] == 0, key)
        counts[phase] += 1
        counts["logits"] += r["matched_words"]
        counts["ids"] += b * k

    grid = defaultdict(lambda: {a: {} for a in ARMS})
    cold = {}
    paired_wins = 0
    shared_pairs = 0
    for (phase, seed, rep), pair in by_pair.items():
        require(set(pair) == set(ARMS) and {r["order"] for r in pair.values()} == {0, 1}, (seed, rep))
        a, s = pair["private"], pair["shared"]
        b, n, p, k, launch = seeds[seed]
        if phase == "cold":
            require(b == 16 and n == p and (n, k) not in cold, seed)
            cold[n, k] = pair
        if phase != "warm":
            continue
        require(("trace", seed, -1) in by_pair and k == 4, seed)
        cell = (s["pattern"], b, n, p)
        for arm in ARMS:
            require((launch, rep) not in grid[cell][arm], cell)
            grid[cell][arm][launch, rep] = pair[arm]
        if p:
            shared_pairs += 1
            paired_wins += int(a["returned_ns"] > s["returned_ns"])

    require(counts == dict(trace=172, warm=640, cold=10, logits=428459520, ids=27944), counts)
    require(len(seeds) == 91 and len(grid) == 40, "case coverage")
    require(set(cold) == {(512, 1), (12, 4), (128, 4), (512, 4), (768, 4)}, "cold cases")
    for metric in ("kv_bytes", "backing_kv", "device_delta"):
        case = cold[512, 1]
        require(case["private"][metric] - case["shared"][metric] == 2160 * 2**20, metric)

    expected = list(read_csv("summary.csv"))
    require(len(expected) == 80, "summary length")
    seen = set()
    for row in expected:
        cell = tuple(row[k] for k in ("pattern", "b", "n", "p"))
        arm = row["arm"]
        require(cell in grid and (cell, arm) not in seen, cell)
        seen.add((cell, arm))
        result = summary(cell, grid[cell], arm)
        require(result == row, (cell, arm, [k for k in row if row[k] != result.get(k)]))
        if arm == "shared" and row["b"] == 16 and row["n"] == 512:
            print(row["pattern"], "request ratio in ppm", row["ratio_ppm"], [row["lo"], row["hi"]])

    oracle = json.loads((RESULTS / "oracle.json").read_text())
    require(oracle["saturations"] == oracle["mismatches"] == 0, "oracle error")
    print("Replayed 80 summaries from 320 warm pairs.", paired_wins, "wins in", shared_pairs,
          "pairs with a prefix. Cold KV saving 2160 MiB.")
    print("Recorded checks covered", counts["logits"], "logits and", counts["ids"], "IDs.")


if __name__ == "__main__":
    verify()
