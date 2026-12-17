"""Reproduce the README measurements from the public kernels and frozen weights."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from statistics import median

HERE = Path(__file__).resolve().parent


def run(script, *args):
    print(f"Running {script}", file=sys.stderr)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    out = subprocess.check_output([sys.executable, "-B", script, *args], env=env)
    return json.loads(out)


def ratio(pairs, control, candidate):
    return median(a / b for batch in pairs for a, b in
                  zip(batch[control], batch[candidate], strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Thales Atlas Compiler checkout")
    parser.add_argument("--sample", type=Path, help="Include nine DeepSeek matrices from this directory")
    parser.add_argument("--vnni", nargs="?", const="int8", choices=("int8", "int16"),
                        help="Include VNNI with INT8 (default) or INT16 activations and --sample")
    opts = parser.parse_args()
    if not __debug__ or (opts.vnni and not opts.sample):
        parser.error("Enable assertions and supply --sample when using --vnni")
    repo = opts.repo.resolve()
    digits = run(repo / "bench.py")
    summary = {"digit_accuracy_percent": {name: digits["summary"][name]["accuracy_percent"]
                                         for name in ("polar_fit", "int4_fit", "fp32")}}
    data = {"summary": summary, "compiler": digits["compiler"], "numpy": digits["numpy"],
            "explicit_avx512": digits["explicit_avx512"], "large_ms": {}}
    repeats = [run(HERE / "compare.py", repo) for _ in range(2)]
    for mode in ("native", "portable"):
        pairs = [r[mode]["large_ms"] for r in repeats]
        data["large_ms"][mode] = pairs
        summary[mode + "_atlas_vs_int4"] = ratio(pairs, "int4", "polar")
    if opts.sample:
        fp4 = run(HERE / "check_fp4.py", repo, opts.sample)
        data["fp4_ms"] = fp4["sweeps_ms"]
        data["weight_error"] = fp4["weight_error"]
        summary["requantization_vs_decoded_mxfp4"] = fp4["weight_error"]["summary"]
        summary["lookup_vs_tiled_decode"] = ratio([data["fp4_ms"]], "tiled_decode", "tiled_lookup")
        summary["bit_exact_projections_checked"] = sum(row["vectors_checked"] for row in fp4["rows"])
    if opts.vnni:
        vnni = run(HERE / "verify_vnni.py", repo, opts.sample, opts.vnni)
        bits = vnni["metadata"]["activation_bits"]
        data["vnni_ms"] = vnni["sweeps_ms"]
        data["vector_errors"] = vnni["vector_errors"]
        summary["vnni_activation_bits"] = bits
        summary["vnni_vs_lookup"] = ratio([data["vnni_ms"]], "lookup", f"dot{bits}")
        summary["pooled_relative_l2_percent"] = 100 * vnni["results"]["pooled_relative_output_l2"]
        if bits == 16:
            data["pair16"] = vnni["pair16"]
            summary["shared_vs_separate_int16"] = vnni["pair16"]["median_paired_speedup"]
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
