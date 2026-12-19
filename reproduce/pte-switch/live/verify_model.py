"""Verify the exact Qwen3-8B inputs. Optionally materialize missing files."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(Path(__file__).with_name("model-manifest.json").read_text())
    for name, spec in manifest["files"].items():
        path = args.model / name
        if not path.exists() and args.download:
            from huggingface_hub import hf_hub_download
            hf_hub_download("Qwen/Qwen3-8B", name, revision=manifest["revision"], local_dir=args.model)
        size = path.stat().st_size
        if size != spec["size"]:
            raise ValueError(f"{name}: size mismatch")
        if "sha256" in spec:
            with path.open("rb") as file:
                match = hashlib.file_digest(file, "sha256").hexdigest() == spec["sha256"]
        else:
            blob = f"blob {size}\0".encode() + path.read_bytes()
            match = hashlib.sha1(blob).hexdigest() == spec["git_blob_sha1"]
        if not match:
            raise ValueError(f"{name}: digest mismatch")
        print("verified", name, size, flush=True)
    index = json.loads((args.model / "model.safetensors.index.json").read_text())
    if set(index["weight_map"].values()) != {f for f in manifest["files"] if f.endswith(".safetensors")}:
        raise ValueError("unexpected shard list")


if __name__ == "__main__":
    main()
