"""Deterministic token traces, independent hit bounds and paired statistics."""
from dataclasses import dataclass
from hashlib import sha256
import json
from math import comb
from random import Random


LENGTH, OUTPUT, WIDTH = 1024, 32, 4
CASES = tuple(f"{state}-{shape}" for state in ("cold", "warm")
              for shape in ("identical", "partial", "unrelated", "fanout")) + (
                  "warm-salt", "warm-shift", "warm-continuation", "warm-pressure")


@dataclass(frozen=True)
class Prompt:
    ids: tuple[int, ...]
    salt: str = "fixture-A"


def stream(index, size=LENGTH):
    # Distinct first tokens for the ranges used. No tokenizer or model data.
    rng = Random(index + 3001)
    return (1000 + index,) + tuple(rng.randrange(2000, 10000) for _ in range(size - 1))


ROOT = Prompt(stream(0))


def batch(name, past=None):
    if name not in CASES:
        raise ValueError(name)
    shape = name.split("-")[1]
    result = []
    for i in range(WIDTH):
        if shape == "identical":
            req = ROOT
        elif shape in ("partial", "fanout", "pressure"):
            shared = LENGTH // 2 + 3 if shape == "partial" else LENGTH - 31
            req = Prompt(ROOT.ids[:shared] + stream(10 + i, LENGTH - shared))
        elif shape == "unrelated":
            req = Prompt(stream(20 + i))
        elif shape == "salt":
            req = Prompt(ROOT.ids, f"isolated-{i}")
        elif shape == "shift":
            req = Prompt((900 + i,) + ROOT.ids[:-1])
        else:
            # Append a private follow-up to each branch's actual returned IDs.
            before = batch("cold-fanout")[i]
            req = Prompt(before.ids + tuple(past[i]) + stream(30 + i, 9))
        result.append(req)
    return result


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def exact_limit(req, earlier):
    longest = 0
    for other in earlier:
        if other.salt != req.salt:
            continue
        n = 0
        for a, b in zip(req.ids, other.ids):
            if a != b:
                break
            n += 1
        longest = max(longest, n)
    return min(len(req.ids) - 1, longest)


def validate_hits(name, prompts, history, results):
    if len(prompts) != len(results):
        raise ValueError("incomplete batch")
    # Same-step scheduling can serve a full page from another submitted stream.
    # An unprimed batch must still have at least one cold request.
    counts = [row["cached"] for row in results]
    if not history and min(counts) != 0:
        raise ValueError("false hit after reset")
    for i, req in enumerate(prompts):
        others = history + prompts[:i] + prompts[i + 1:]
        bound = exact_limit(req, others)
        if type(counts[i]) is not int or not 0 <= counts[i] <= bound:
            raise ValueError(f"{name} stream {i} reused beyond the exact prefix")
        results[i]["max_eligible_tokens"] = bound
    if name in ("warm-identical", "warm-partial", "warm-fanout") and not min(counts):
        raise ValueError(f"{name} did not demonstrate warm APC on every request")


def plan(pairs, seed):
    if not 1 <= pairs <= 64:
        raise ValueError("choose 1 to 64 pairs")
    rng = Random(seed)
    arms = ["native", "retained"]
    order = [i % 2 for i in range(pairs)]
    if pairs % 2:
        order[-1] = rng.randrange(2)
    rng.shuffle(order)
    jobs = []
    for i, first in enumerate(order):
        cases = list(CASES)
        rng.shuffle(cases)
        jobs.append({"pair": i, "arms": arms[first:] + arms[:first], "cases": cases})
    return jobs


def median(items):
    values = sorted(items)
    n = len(values)
    return (values[n // 2] + values[(n - 1) // 2]) // 2


def paired(values):
    """Integer median, conservative distribution-free 95% interval and sign test."""
    x = sorted(values)
    n = len(x)
    if n == 0:
        raise ValueError("no complete pairs")
    tails = 0
    ci = None
    for k in range(n // 2):
        tails += comb(n, k)
        if 40 * tails > 1 << n:
            break
        ci = [x[k], x[-1 - k]]
    pos = sum(a > 0 for a in x)
    neg = sum(a < 0 for a in x)
    denom = 1 << (pos + neg)
    num = min(denom, 2 * sum(comb(pos + neg, k) for k in range(min(pos, neg) + 1)))
    return {"pairs": n, "median": median(x), "median_ci95": ci,
            "positive": pos, "negative": neg, "ties": n - pos - neg,
            "sign_p_fraction": [num, denom]}
