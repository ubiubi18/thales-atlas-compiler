"""Fit matrix-specific tables and test activation-aware correction on two DeepSeek samples."""

from collections import Counter
import json
from pathlib import Path
import tempfile
import time

import numpy as np

import adaptive as ad
import refine

LIMIT = 0.025**2


def measure(c, table):
    scale, _, decoded = ad.assign(c, table)
    delta = (c["x"] - decoded).astype("f8")
    h = c["counts"]
    return scale, int(h[delta.any(1)].sum()), float(h @ (delta**2).sum(1))


def specialize(c, shared):
    """Maximize exact matches by local swaps under the shared table's error budget."""
    scale, misses, sse = measure(c, shared)
    x = c["x"].astype("f8") / scale
    x[(x[:, 0] < 0) | ((x[:, 0] == 0) & (x[:, 1] < 0))] *= -1
    points, inverse = np.unique(np.vstack([x, shared[:128]]), axis=0, return_inverse=True)
    counts = np.bincount(inverse[:-128], weights=c["counts"], minlength=len(points))
    chosen = inverse[-128:].copy()
    dist = np.minimum(
        ((points[:, None] - points) ** 2).sum(2), ((points[:, None] + points) ** 2).sum(2)
    )
    for _ in range(64):
        # Each row of costs replaces one slot. Only its users lose their nearest point.
        current = dist[:, chosen]
        owner = current.argmin(1)
        low = current.min(1)
        current[np.arange(len(points)), owner] = np.inf
        new = np.minimum(dist, low[:, None])
        penalty = (np.minimum(dist, current.min(1)[:, None]) - new) * counts[:, None]
        costs = np.tile(counts @ new, (128, 1))
        np.add.at(costs, owner, penalty)
        change = counts[chosen, None] - counts[None, :]
        if chosen[-1] == chosen[0]:  # Duplicate zero in the initial table.
            change[-1] = -counts
        change[0] = np.inf
        change[:, chosen] = np.inf
        change[costs * scale**2 > sse] = np.inf
        best = change.min()
        i, j = np.unravel_index(np.where(change == best, costs, np.inf).argmin(), costs.shape)
        if best > 0 or (best == 0 and costs[i, j] >= counts @ low):
            break
        chosen[i] = j
    half = points[chosen].astype("f4")
    table = np.vstack([half, -half])
    # The encoder searches scales again. Check its actual output before accepting.
    _, left, error = measure(c, table)
    return table if left <= misses and error <= sse else shared


def needs_correction(sensitivity, x, y):
    # Diagonal estimate of ||R x||². Cross terms can make it miss the target.
    return sensitivity @ (x * x) > LIMIT * (y @ y)


def setup(c, table, jobs, previous, old_jobs, lib, native, keep):
    x, y, calls = refine.bind(c, table, jobs, lib, native, keep)
    old_x, old_y, old = refine.bind(c, previous, old_jobs, lib, native, keep)
    residual = refine.unpack_sparse(jobs["exact"], (len(y), len(x)))
    sensitivity = np.einsum("ij,ij->j", residual, residual, dtype="f8").astype("f4")
    residual_energy = sensitivity.sum(dtype="f8")
    np.testing.assert_allclose(residual_energy, measure(c, table)[2], rtol=1e-6)
    static = residual_energy > LIMIT * c["energy"]

    def run(mode):
        ops = old if mode == "previous" else calls
        key = mode if mode in ("fp4", "vnni16") else "base"
        fn, args = ops[key]
        fn(*args)
        if mode == "gate":
            correct = needs_correction(sensitivity, x, y)
        elif mode == "static":
            correct = static
        else:
            correct = mode in ("exact", "previous")
        if correct:
            fn, args = ops["exact"]
            fn(*args)
        return correct

    # These ternary inputs have exactly representable sums on the sampled weights.
    for probe in (np.zeros_like(x), np.arange(len(x)) % 3 - 1):
        x[:] = old_x[:] = probe
        run("fp4")
        expected = y.copy()
        run("previous")
        np.testing.assert_array_equal(old_y, expected)
        run("exact")
        np.testing.assert_array_equal(y, expected)
        if not x.any():
            assert not run("gate")
            np.testing.assert_array_equal(y, expected)
    return x, y, old_x, old_y, run


def benchmark(batch, spike):
    rng = np.random.default_rng(20261217)
    order = ["base", "static", "gate", "exact", "previous", "fp4", "vnni16"]
    trials = {key: [] for key in order}
    errors, decisions = Counter(), Counter()
    for rep in range(-4, 60):
        for x, _, old_x, _, _ in batch:
            rng.standard_normal(out=x, dtype="f4")
            if spike:
                x[rng.integers(len(x))] = np.sqrt(len(x))
            x *= np.sqrt(len(x)) / np.linalg.norm(x)
            old_x[:] = x
        if rep % 2 == 0:
            rng.shuffle(order)
        outputs, corrected = {}, {}
        for key in order if rep % 2 == 0 else reversed(order):
            start = time.thread_time_ns()
            flags = [run(key) for _, _, _, _, run in batch]
            elapsed = time.thread_time_ns() - start
            if rep >= 0:
                trials[key].append(elapsed / 1e6)
                outputs[key] = [row[3 if key == "previous" else 1].astype("f8") for row in batch]
                corrected[key] = flags
        if rep < 0:
            continue
        for i, ref in enumerate(outputs["fp4"]):
            energy = ref @ ref
            errors["energy"] += energy
            for key, values in outputs.items():
                diff = values[i] - ref
                errors[key] += diff @ diff
                if key in ("exact", "previous"):
                    assert diff @ diff < 1e-10 * energy
            delta = outputs["base"][i] - ref
            above = delta @ delta > LIMIT * energy
            decisions["above_target"] += int(above)
            for key in ("static", "gate"):
                refine_it = corrected[key][i]
                expected = outputs["exact" if refine_it else "base"][i]
                np.testing.assert_array_equal(outputs[key][i], expected)
                decisions[key + "_refined"] += int(refine_it)
                decisions[key + "_missed"] += int(above and not refine_it)
    energy = errors.pop("energy")
    paired = {}
    for before, after in (
        ("previous", "exact"),
        ("fp4", "exact"),
        ("exact", "gate"),
        ("static", "gate"),
    ):
        rate = np.asarray(trials[before]) / trials[after]
        paired[after + "_vs_" + before] = dict(
            speedup=float(np.median(rate)), wins=int((rate > 1).sum())
        )
    return dict(
        projections=len(batch) * len(trials["gate"]),
        decisions=decisions,
        relative_output_l2_percent={k: 100 * np.sqrt(v / energy) for k, v in errors.items()},
        median_ms={k: float(np.median(v)) for k, v in trials.items()},
        paired=paired,
        sweeps_ms=trials,
    )


def evaluate(training, cases, build):
    folds, batch, keep, rows = {}, [], [], {}
    old, new = Counter(), Counter()
    for name, c in cases.items():
        fold = c["layer"] if training is cases else None
        if fold not in folds:
            folds[fold] = ad.train([d for d in training.values() if d["layer"] != fold])
        shared = folds[fold]
        table = specialize(c, shared)
        old_jobs = refine.pack(c, shared, old)
        # 127 is now a real point. Negative zero (128) remains unused.
        jobs = refine.pack(c, table, new, marker=128)
        row = dict(pairs=int(c["counts"].sum()))
        for label, atlas, stats in (("shared", shared, old), ("local", table, new)):
            _, misses, sse = measure(c, atlas)
            stats["sse"] += sse
            row[label] = dict(misses=misses, weight_l2_percent=100 * np.sqrt(sse / c["energy"]))
        assert row["local"]["misses"] <= row["shared"]["misses"]
        assert row["local"]["weight_l2_percent"] <= row["shared"]["weight_l2_percent"]
        rows[name] = row
        if build:
            batch.append(setup(c, table, jobs, shared, old_jobs, *build, keep))
    report = dict(pairs=new["pairs"], mxfp4_bytes=new["mxfp4_bytes"], matrices=rows)
    for label, stats, tables in (("shared", old, len(folds)), ("local", new, len(cases))):
        base = stats["base_bytes"] + tables * 1024
        report[label] = dict(
            exact_pair_percent=100 * (1 - stats["base_misses"] / stats["pairs"]),
            weight_l2_percent=100 * np.sqrt(stats["sse"] / stats["energy"]),
            misses=stats["base_misses"],
            literals=stats["literals"],
            base_bytes=base,
            exact_archive_bytes=base + stats["exact_archive_extra_bytes"],
            exact_resident_bytes=base + stats["exact_resident_extra_bytes"],
        )
    if build:
        report["gate_extra_bytes"] = sum(x.nbytes for x, *_ in batch)
        report["gaussian"] = benchmark(batch, False)
        report["spike"] = benchmark(batch, True)
    return report


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        train = ad.load()
        validation = ad.load("validation.json")
        assert {c["layer"] for c in train.values()}.isdisjoint(
            c["layer"] for c in validation.values()
        )
        report = {"threshold_percent": 100 * np.sqrt(LIMIT)}
        build = None
        if ad.opts.time:
            lib, native, report["build"] = refine.build(Path(td))
            build = (lib, native)
        report["original"] = evaluate(train, train, build)
        report["validation"] = evaluate(train, validation, build)
        print(json.dumps(report, indent=2, allow_nan=False))
