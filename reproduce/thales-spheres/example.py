"""Train the rebalanced six-sphere example and check its archive and scores."""
import argparse
import json
from pathlib import Path

import torch

import compact
import language as lm
import mixed
from restore import expand
from six import Six

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=lm.SOURCE)
    opts = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    alphabet, training, held_out = lm.corpus(opts.corpus)
    book = Six(13)
    seed = 801
    quantized, _ = mixed.fit(training, seed, 2, book)
    packet = book.encode(alphabet, quantized)
    dense = mixed.expanded(quantized, 2)
    expected = lm.encode(alphabet, dense, 0)
    archive, _ = compact.encode(packet)

    out = lm.OUT / "example"
    out.mkdir(parents=True, exist_ok=True)
    (out / "model.bin").write_bytes(packet)
    (out / "model.tz").write_bytes(archive)
    stored = (out / "model.tz").read_bytes()
    if compact.decode(stored) != packet or expand(stored) != expected:
        raise ValueError("Archive or expansion differs from the trained integer model")
    (out / "expanded.bin").write_bytes(expected)

    scores = lm.score(held_out, dense, 0)
    records = json.loads((ROOT / "recorded/outward/rebalanced.json").read_bytes())
    original = next(row for row in records["models"] if row["seed"] == seed)
    same = (lm.digest(packet) == original["sha256"]
            and lm.digest(expected) == original["dense_sha256"]
            and scores["logits_sha256"] == original["logits_sha256"])
    print(f"Exact round trip. {len(archive)} archive bytes, {len(packet)} packed, {len(expected)} expanded.")
    print("Expanded SHA-256", lm.digest(expected))
    print("Held-out scores", scores["checked"], "BPC", round(scores["bpc"], 6))
    print("Matches the recorded seed, including integer scores:", same)


if __name__ == "__main__":
    main()
