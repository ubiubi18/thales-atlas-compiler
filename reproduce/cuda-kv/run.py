"""Build and validate the sm_120 image before timing any prompts."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from attention import benchmark, verify
from audit import compile_image, require
from driver import Device, Driver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--devices", nargs="+", type=int, default=[0], metavar="ORDINAL")
    parser.add_argument("--bench", nargs=3, type=int, metavar=("STREAMS", "TOKENS", "COMMON"))
    parser.add_argument("--rounds", type=int, default=7)
    args = parser.parse_args()
    require(len(args.devices) in (1, 2) and len(set(args.devices)) == len(args.devices)
            and all(0 <= i < 65536 for i in args.devices), "select one or two distinct CUDA ordinals")
    if args.bench:
        b, n, p = args.bench
        require(2 <= b <= 16 and 1 <= n <= 768 and 0 <= p <= n, "invalid prefill shape")
    require(1 <= args.rounds <= 101, "rounds must be in 1..101")
    with tempfile.TemporaryDirectory(prefix="cuda-kv-") as tmp:
        image, audit = compile_image(Path(tmp))
    api = Driver()
    with ExitStack() as stack:
        devices = [Device(api, i, image, stack) for i in args.devices]
        result = dict(schema=1, audit=audit, driver=api.version,
                      devices=[dict(ordinal=d.ordinal, name=d.name) for d in devices])
        result["checked"] = verify(devices)
        if args.bench:
            result["prefill"] = benchmark(devices, *args.bench, args.rounds)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"CUDA KV failed: {error}")
