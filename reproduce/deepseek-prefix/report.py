"""Recompute paired results from raw, per-arm integer records."""
import csv
import json
from pathlib import Path

from workload import CASES, OUTPUT, WIDTH, digest, median, paired


HARDWARE = ("rank", "device", "device_total_bytes", "backend", "quantization",
            "architecture", "linear_methods", "kv_dtypes", "kv_layout_sha256", "kv_storage_count",
            "kv_storage_bytes", "kv_planned_bytes", "kv_blocks")


def configuration(rows):
    if [r["rank"] for r in rows] != [0, 1]:
        raise ValueError("missing rank")
    return [{k: row[k] for k in HARDWARE} for row in rows]


def metrics(item):
    rows = item["streams"]
    result = {k: item[k] for k in ("batch_ns", "batch_first_ns", "decode_mtok_s",
                                    "end_to_end_mtok_s", "active_blocks_sampled_peak",
                                    "setup_ns", "cached_blocks_before", "cached_blocks_after",
                                    "distinct_continuations")}
    result["request_ns"] = median([r["request_ns"] for r in rows])
    result["ttft_ns"] = median([r["ttft_ns"] for r in rows])
    result["hits_tokens"] = sum(r["cached"] for r in rows)
    for rank, gpu in enumerate(item["gpu_after"]):
        for key in ("device_used_bytes", "kv_storage_bytes", "torch_peak_allocated_bytes",
                    "torch_peak_reserved_bytes"):
            result[f"gpu{rank}_{key}"] = gpu[key]
    return result


def compare(pairs):
    errors, timing, start = [], {s: {} for s in CASES}, []
    devices = configuration(pairs[0][0]["devices"])
    protected = touched = 0
    for i, (native, retained) in enumerate(pairs):
        start.append(retained["startup_ns"] - native["startup_ns"])
        for arm, run in (("native", native), ("retained", retained)):
            if (run["arm"] != arm or run["pair"] != i or configuration(run["devices"]) != devices
                    or sorted(run["cases"]) != sorted(CASES)
                    or [x["case"] for x in run["records"]] != run["cases"]):
                raise ValueError("incompatible pairing, device layout or trace")
        if native["cases"] != retained["cases"]:
            raise ValueError("different case order")
        for a, b in zip(native["records"], retained["records"], strict=True):
            name = a["case"]
            touched += b["policy"]["touches"]
            protected += b["policy"]["rotations"]
            if a["history_digest"] != b["history_digest"] or a["seed_count"] != b["seed_count"]:
                errors.append([i, name, "setup or generated history differs"])
                continue
            for arm, run, item in (("native", native, a), ("retained", retained, b)):
                if any(configuration(item[k]) != devices for k in ("gpu_before", "gpu_after")):
                    raise ValueError("active configuration changed")
                if len(item["streams"]) != WIDTH:
                    raise ValueError("wrong stream count")
                for j, r in enumerate(item["streams"]):
                    key = r["prompt_digest"]
                    expected = native["isolated"].get(key)
                    if key != a["streams"][j]["prompt_digest"]:
                        errors.append([i, name, arm, j, "different prompt"])
                    if len(r["ids"]) != OUTPUT or expected != r["ids"]:
                        errors.append([i, name, arm, j, "differs from isolated native IDs"])
                    if run["isolated"].get(key) != r["ids"]:
                        errors.append([i, name, arm, j, "differs from own isolated IDs"])
                    if not 0 <= r["cached"] <= r["max_eligible_tokens"]:
                        errors.append([i, name, arm, j, "invalid APC hit"])
            x, y = metrics(a), metrics(b)
            for k, v in x.items():
                timing[name].setdefault(k, []).append((v, y[k]))
    if not touched:
        errors.append(["no retained native hits"])
    result = {"complete_pairs": len(pairs), "devices": devices, "errors": errors,
              "retained_full_page_touches": touched, "observed_rotations": protected,
              "startup_delta_ns": paired(start), "cases": {}}
    for name in CASES:
        # Keep raw timings on failure, suppress comparisons on unmatched outputs.
        if errors:
            break
        result["cases"][name] = {
            k: {"native_median": median([a for a, _ in vals]),
                "retained_median": median([b for _, b in vals]),
                "retained_minus_native": paired([b - a for a, b in vals])}
            for k, vals in timing[name].items()}
    return result


def load_and_compare(folder):
    folder = Path(folder)
    meta = json.loads((folder / "manifest.json").read_bytes())
    checks = json.loads((folder / "checksums.json").read_bytes())
    runs, rows = [], []
    for job in meta["jobs"]:
        pair = []
        for arm in ("native", "retained"):
            file = f"{job['pair']:02d}-{arm}.json"
            run = json.loads((folder / file).read_bytes())
            if (digest(run) != checks[file] or run["manifest"] != digest(meta)
                    or run["cases"] != job["cases"]):
                raise ValueError(f"{file} does not match the recorded run")
            pair.append(run)
            for r in run["records"]:
                for s, answer in enumerate(r["streams"]):
                    rows.append(dict(pair=run["pair"], arm=arm, case=r["case"], stream=s,
                                     **{k: v for k, v in answer.items() if k != "ids"},
                                     ids_sha256=digest(answer["ids"])))
        runs.append(pair)
    result = compare(runs)
    with (folder / "requests.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = folder / "report.json"
    report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(report, len(rows), "streams,", result["observed_rotations"], "second chances")
    if result["errors"]:
        raise RuntimeError("comparison withheld, see errors in report.json")
    if not result["observed_rotations"]:
        print("No eviction was changed. Do not attribute timing differences to retention.")
    print("case  retained-minus-native medians   request_ns  ttft_ns  decode_mtok_s  hits")
    for name, case in result["cases"].items():
        print(f"{name:20}", *(case[k]["retained_minus_native"]["median"]
                               for k in ("request_ns", "ttft_ns", "decode_mtok_s", "hits_tokens")))
    return result
