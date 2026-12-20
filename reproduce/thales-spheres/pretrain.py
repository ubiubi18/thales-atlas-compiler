"""Training utilities shared with the pair-projection experiment."""
import hashlib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def diameter_vector(p):
    s = 4 * p + 3
    n, x, y = 1025 * s, 820 * s, 410 * s
    assert y*y == x*(n-x)
    return np.array([2*x-n, 2*y], dtype=np.int64)


def ray(gain):
    delta = diameter_vector(128 + gain) - diameter_vector(128)
    assert np.all(delta % 820 == 0)
    return delta // 820


def directions(a, b):
    return np.array([(a, b), (b, a), (a, -b), (b, -a)], dtype=np.int8)


THALES = directions(*ray(1))
for g in range(-31, 32):
    assert np.array_equal(ray(g), g*THALES[0])


def digest(data):
    return hashlib.sha256(data).hexdigest()


def discrete(t, scale, limit):
    v = torch.round(t.detach()*scale).clamp(-limit, limit) / scale
    return v + (t - t.detach())


def pack(values, bits):
    words = np.ravel(values)
    assert words.min() >= 0 and words.max() < (1 << bits)
    splits = (words.astype(np.uint8)[:,None] >> np.arange(bits)) & 1
    return np.packbits(splits, bitorder="little").tobytes()
