"""Reject engine drift before touching a scheduler or starting a measurement."""
from hashlib import sha256
from importlib.metadata import distribution
import json
from pathlib import Path


LOCK = json.loads(Path(__file__).with_name("engine.json").read_text())


def verify_source(root):
    for path, digest in LOCK["sha256"].items():
        if sha256((Path(root) / path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"source mismatch for vllm/{path}")


def verify_engine():
    import vllm
    package = distribution("vllm")
    if package.version.split("+")[0] != LOCK["version"]:
        raise RuntimeError(f"expected vllm {LOCK['version']}, got {package.version}")
    # Check what this interpreter imports, including editable source builds.
    verify_source(Path(vllm.__file__).resolve().parent)
