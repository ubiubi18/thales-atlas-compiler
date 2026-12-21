# SPDX-License-Identifier: MIT
"""Optional MLX comparison of the released weights and ordinary Q4 on WikiText-2."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3 import Model, ModelArgs
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from paroquant.inference.backends.mlx.load import _patch_quantized_layers

from benchmark import BASE_SHA, CANDIDATE, digest
from run import ROOT, verify_files

TEST_SHA = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
EMBED = "model.embed_tokens"


class Vocabulary:
    """The same representation serves both input embeddings and output logits."""

    def __init__(self, tensors):
        def take(key):
            return tuple(tensors.pop(key + "." + part) for part in ("weight", "scales", "biases"))
        self.hot = take(EMBED)
        self.cold = take("rare")
        self.basis = tensors.pop("rare.basis")
        self.order = tensors.pop("rare.inverse")
        self.k = len(self.hot[0])
        mx.eval(self.hot, self.cold, self.basis, self.order)

    def __call__(self, tokens):
        rows = self.order[tokens.reshape(-1)]

        def embed(source, indices):
            return mx.dequantize(*(v[indices] for v in source), group_size=64, bits=4)

        hot = embed(self.hot, mx.minimum(rows, self.k - 1))
        cold = embed(self.cold, mx.maximum(rows - self.k, 0)) @ self.basis
        return mx.where((rows < self.k)[:, None], hot, cold).reshape(*tokens.shape, 1024)

    def as_linear(self, x):
        def project(z, weights):
            return mx.quantized_matmul(z, *weights, transpose=True, group_size=64, bits=4)

        hot = project(x, self.hot)
        cold = project(x @ self.basis.T, self.cold)
        return mx.concatenate([hot, cold], axis=-1)[..., self.order]


def load(path, shared):
    weights = mx.load(str(path))
    cfg = json.loads((ROOT / "base-config.json").read_text())
    model = Model(ModelArgs.from_dict(cfg))
    if shared:
        _patch_quantized_layers(model, weights, 4, 64)
        model.model.embed_tokens = Vocabulary(weights)
    else:
        nn.quantize(model, group_size=64, bits=4)
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    mx.eval(model.parameters())
    return model


def windows(path, panel):
    if digest(path) != TEST_SHA:
        raise ValueError("Expected the pinned WikiText-2 raw test file.")
    enc = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    text = "\n".join(pq.read_table(path, columns=["text"])["text"].to_pylist())
    stream = np.asarray(enc.encode(text, add_special_tokens=False).ids, dtype="<u4")
    if len(stream) != 298939:
        raise ValueError("Unexpected token count.")
    ranges = [(256, 1024), (131072, 384)] if panel == "original" else [(270000, 220)]
    starts = [offset + i * stride for offset, stride in ranges for i in range(128)]
    return np.stack([stream[start:start + 129] for start in starts])


def evaluate(model, rows):
    correct, loss, predictions = [], [], []
    for row in rows:
        x = mx.array(row)
        logits = model(x[None, :-1])[0].astype(mx.float32)
        nll = mx.logsumexp(logits, axis=1) - logits[mx.arange(128), x[1:]]
        pred = mx.argmax(logits, axis=1)
        mx.eval(nll, pred)
        predictions.append(np.array(pred))
        correct.append(np.array(pred) == row[1:])
        loss.append(np.array(nll))
    loss = np.asarray(loss, dtype=np.float64)
    if not np.isfinite(loss).all():
        raise ValueError("Nonfinite prediction loss.")
    return np.stack(correct), loss, np.stack(predictions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", type=Path, help="pinned WikiText-2 test parquet file")
    parser.add_argument("--panel", choices=("original", "fresh"), default="original")
    parser.add_argument("--baseline", type=Path, default=ROOT / "cache/plain.safetensors")
    args = parser.parse_args()
    verify_files(json.loads((ROOT / "check.json").read_text()))
    if digest(args.baseline) != BASE_SHA:
        raise ValueError("Expected the verified plain baseline.")
    rows = windows(args.test, args.panel)
    mx.set_cache_limit(768 * 1024**2)
    counts = []
    for name, file in [("plain", args.baseline), (CANDIDATE, ROOT / "cache/qwen3-thales.safetensors")]:
        model = load(file, name == CANDIDATE)
        hits, loss, _ = evaluate(model, rows)
        counts.append(int(hits.sum()))
        print(f"{args.panel} {name}: {counts[-1]}/{hits.size} correct, "
              f"{hits.mean():.3%} accuracy, perplexity {np.exp(loss.mean()):.3f}", flush=True)
        del model
        mx.clear_cache()
    print(f"Change in correct guesses: {counts[1] - counts[0]:+d}")


if __name__ == "__main__":
    main()
