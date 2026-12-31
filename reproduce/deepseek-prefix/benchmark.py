"""Serialized dual RTX 5090 comparison. Pre-staged, pinned weights only."""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter_ns

from report import load_and_compare
from thales_prefix.pins import LOCK
from workload import LENGTH, WIDTH, OUTPUT, digest, plan


HERE = Path(__file__).resolve().parent
MODELS = json.loads((HERE / "models.json").read_bytes())


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True, indent=2)
        f.write("\n")


def hash_file(path):
    h = sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 2**20):
            h.update(chunk)
    return h.hexdigest()


def check_snapshot(root, profile, full=True):
    expected = MODELS[profile]["files"]
    shards = {name for name in expected if name.endswith(".safetensors")}
    if {p.name for p in root.glob("*.safetensors")} != shards:
        raise ValueError(f"expected only the {len(shards)} pinned shards in {root}")
    snapshot = {}
    for name, (size, hash_id) in expected.items():
        path = root / name
        stat = path.stat()
        if stat.st_size != size or (full and hash_file(path) != hash_id):
            raise ValueError(f"checkpoint mismatch in {name}")
        snapshot[name] = [size, stat.st_mtime_ns, stat.st_dev, stat.st_ino]
    return digest(snapshot)


def check_offload(profile, path):
    if profile != "flash1214":
        if path:
            raise ValueError("the small profiles do not use offload")
        return {}
    if not path:
        raise ValueError("Flash-1214 requires a separately working native offload profile")
    opts = json.loads(path.read_bytes())
    allowed = {"offload_backend", "cpu_offload_gb", "cpu_offload_params", "engram_config"}
    if (not isinstance(opts, dict) or set(opts) - allowed
            or opts.get("offload_backend") != "uva"
            or type(opts.get("cpu_offload_gb")) is not int or opts["cpu_offload_gb"] <= 0
            or opts.get("engram_config", {}) not in ({}, {"cpu_offload": True})
            or not isinstance(opts.get("cpu_offload_params", []), list)
            or not all(isinstance(s, str) for s in opts.get("cpu_offload_params", []))):
        raise ValueError("only a native UVA placement configuration is accepted")
    return opts


def sources():
    files = [HERE / p for p in ("benchmark.py", "measure.py", "workload.py",
                                  "report.py", "models.json", "thales_prefix/engine.json")]
    files += sorted((HERE / "thales_prefix").glob("*.py"))
    return {str(p.relative_to(HERE)): hash_file(p) for p in files}


def run(args, jobs):
    if args.devices[0] == args.devices[1] or min(args.devices) < 0:
        raise ValueError("choose two distinct GPU ordinals")
    if not 128 <= args.kv_mib <= 8192:
        raise ValueError("choose 128 to 8192 MiB of KV per GPU")
    model, out = args.model.resolve(strict=True), args.out.resolve()
    if out.exists():
        raise FileExistsError("choose a new output directory")
    offload = check_offload(args.profile, args.offload)
    driver = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        text=True).splitlines()
    packages = {p: version(p) for p in ("vllm", "torch", "transformers", "compressed-tensors")}
    if packages["vllm"].split("+")[0] != LOCK["version"]:
        raise RuntimeError("wrong vLLM release")
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDA_VISIBLE_DEVICES=",".join(map(str, args.devices)),
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1",
               DO_NOT_TRACK="1", PYTHONHASHSEED="31", VLLM_WORKER_MULTIPROC_METHOD="spawn",
               VLLM_ENABLE_V1_MULTIPROCESSING="0")
    subprocess.run([sys.executable, "-B", "-c", "from measure import preflight; preflight()"],
                   env=env, check=True, cwd=HERE)
    start = perf_counter_ns()
    model_state = check_snapshot(model, args.profile)
    profile = MODELS[args.profile]
    meta = {"profile": args.profile, "model": profile["repo"], "revision": profile["revision"],
            "model_manifest_sha256": digest(profile), "snapshot": model_state,
            "model_check_ns": perf_counter_ns() - start, "engine_commit": LOCK["commit"],
            "packages": packages, "python": sys.version.split()[0], "drivers": sorted(set(driver)),
            "source": sources(), "jobs": jobs, "seed": args.seed, "devices": args.devices,
            "offload": offload, "kv_mib": args.kv_mib, "width": WIDTH,
            "input_tokens": LENGTH, "output_tokens": OUTPUT}
    out.mkdir(parents=True)
    save(out / "manifest.json", meta)
    checks = {}
    for job in jobs:
        for arm in job["arms"]:
            print("pair", job["pair"], arm, flush=True)
            file = f"{job['pair']:02d}-{arm}.json"
            subprocess.run([sys.executable, "-B", str(HERE / "benchmark.py"),
                            "_arm", str(out), str(model), str(job["pair"]), arm],
                           env=env, check=True, cwd=HERE)
            checks[file] = digest(json.loads((out / file).read_bytes()))
    save(out / "checksums.json", checks)
    load_and_compare(out)


def arm_worker(args):
    from measure import measure
    meta = json.loads((args.out / "manifest.json").read_bytes())
    if meta["source"] != sources():
        raise RuntimeError("source changed")
    job = meta["jobs"][args.pair]
    profile = meta["profile"]
    if check_snapshot(args.model, profile, False) != meta["snapshot"]:
        raise RuntimeError("snapshot changed")
    result = measure(dict(pair=args.pair, arm=args.arm, cases=job["cases"],
                          manifest=digest(meta)), args.model, meta["offload"],
                     meta["kv_mib"], profile)
    if check_snapshot(args.model, profile, False) != meta["snapshot"]:
        raise RuntimeError("snapshot changed during measurement")
    save(args.out / f"{args.pair:02d}-{args.arm}.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    dry = sub.add_parser("plan")
    bench = sub.add_parser("run")
    for p in (dry, bench):
        p.add_argument("--pairs", type=int, default=8)
        p.add_argument("--seed", type=int, default=31)
    bench.add_argument("--model", type=Path, required=True)
    bench.add_argument("--out", type=Path, required=True)
    bench.add_argument("--profile", choices=MODELS, default="v2lite")
    bench.add_argument("--devices", type=int, nargs=2, default=[0, 1])
    bench.add_argument("--kv-mib", type=int, default=1024)
    bench.add_argument("--offload", type=Path)
    report = sub.add_parser("report")
    report.add_argument("out", type=Path)
    worker = sub.add_parser("_arm")
    worker.add_argument("out", type=Path)
    worker.add_argument("model", type=Path)
    worker.add_argument("pair", type=int)
    worker.add_argument("arm", choices=("native", "retained"))
    args = parser.parse_args()
    if args.action == "plan":
        print(json.dumps(plan(args.pairs, args.seed), indent=2))
    elif args.action == "run":
        run(args, plan(args.pairs, args.seed))
    elif args.action == "_arm":
        arm_worker(args)
    else:
        load_and_compare(args.out)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Benchmark stopped: {error}") from None
