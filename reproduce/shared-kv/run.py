"""Build only in a temporary directory. No downloads, model or Python packages."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

import replay

HERE = Path(__file__).resolve().parent


def run(*args):
    subprocess.run(args, cwd=HERE, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--metal", action="store_true", help="compare Metal against a 128-bit reference")
    mode.add_argument("--bench", nargs=3, metavar=("STREAMS", "TOKENS", "PREFIX"),
                      help="time one layer of synthetic attention on Metal")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="shared-kv-") as tmp:
        build = Path(tmp)
        app = build / "kv"
        flags = ["-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror"]
        if not (args.bench or args.metal):
            replay.verify()
            run(os.environ.get("CXX", "c++"), *flags, "test.cpp", "-o", app)
            run(app)
            return
        xcode = Path("/Applications/Xcode.app/Contents/Developer")
        if xcode.is_dir():
            os.environ.setdefault("DEVELOPER_DIR", str(xcode))
        air, lib = build / "kv.air", build / "kv.metallib"
        run("xcrun", "metal", "-std=metal3.1", "-O3", "-fno-fast-math", "-c", "kv.metal", "-o", air)
        run("xcrun", "metallib", air, "-o", lib)
        run("xcrun", "clang++", *flags, "-fobjc-arc", "metal.mm",
            "-framework", "Foundation", "-framework", "Metal", "-o", app)
        if args.bench:
            run(app, lib, "--bench", *args.bench)
        else:
            run(app, lib)


if __name__ == "__main__":
    main()
