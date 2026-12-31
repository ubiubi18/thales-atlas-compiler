"""Synthetic projected inputs and an independent wide-integer attention oracle."""
from array import array
from dataclasses import dataclass
from functools import lru_cache

from audit import require

WIDTH = 128
HEADS = 32
KV_HEADS = 8
LIMIT = 1152
SENTINEL = -(1 << 31)


def nearest(x, d):
    q, rem = divmod(abs(x), d)
    q += 2 * rem >= d
    return -q if x < 0 else q


def mass_table():
    state = 1 << 61
    result = array("i")
    for _ in range(18433):
        result.append(nearest(state, 1 << 41))
        state = nearest(state * 2303592308553809902, 1 << 61)
    require(result[0] == 1 << 20 and all(0 <= x <= 1 << 20 for x in result), "mass bounds")
    return result


MASS = mass_table()


@dataclass(frozen=True)
class Plan:
    b: int
    n: int
    cap: int
    p: int

    def __post_init__(self):
        require(1 <= self.b <= 16 and 0 <= self.p <= self.n and 1 <= self.n <= self.cap <= LIMIT,
                "invalid KV shape")
        require(self.b > 1 or self.p == 0, "single stream cannot share")

    @property
    def slots(self):
        return self.p + self.b * (self.cap - self.p)

    @property
    def layout(self):
        return (self.p << 16) | (self.cap - self.p)

    def slot(self, j, pos):
        require(0 <= j < self.b and 0 <= pos < self.cap, "invalid coordinate")
        return pos if pos < self.p else pos + j * (self.cap - self.p)

    def tiles(self):
        for i in range(0, self.p, 128):
            yield 1, i, min(128, self.p-i)
        block = 128 // self.b
        for i in range(self.p, self.n, block):
            yield self.b, i, min(block, self.n-i)
        for i in range(self.n, self.cap):
            yield self.b, i, 1


def schedule(rows, states, outputs=1):
    """State is (immutable reader and adapter identity, origin, generation)."""
    require(len(rows) == len(states) and rows and outputs >= 1, "invalid batch")
    b, n = len(rows), len(rows[0])
    require(all(len(row) == n for row in rows), "ragged prompts")
    p = 0
    if b > 1 and states[0][0] is not None and states[0][1] == 0 and all(s == states[0] for s in states):
        while p < n and all(r[p] == rows[0][p] for r in rows):
            p += 1
    return Plan(b, n, n + outputs - 1, p)


def plans(b, n, p, k=1):
    shared = Plan(b, n, n + k - 1, p)
    rows = [[i if i < p else (j+1)*n+i for i in range(n)] for j in range(b)]
    require(schedule(rows, [(1, 0, 0)] * b, k) == shared, "fixture prefix")
    return Plan(b, n, shared.cap, 0), shared


@lru_cache(maxsize=3)
def bank(kind):
    # A deterministic reservoir keeps input construction outside the GPU timer.
    state = 117637 + kind
    result = array("i")
    for _ in range(65536 + HEADS*WIDTH):
        state ^= (state << 13) & 0xffffffff
        state ^= state >> 17
        state ^= (state << 5) & 0xffffffff
        if kind == 2:
            result.append(state % 4294967295 - 2147483647)
        else:
            result.append(state % (131071 if kind == 0 else 262143) - (65535 if kind == 0 else 131071))
    return result


class Fixture:
    def __init__(self, shared, ties=False):
        self.shared, self.ties = shared, ties

    def vector(self, kind, stream, pos, first, heads):
        if self.ties:
            if kind == 2 and pos == 1:
                return array("i", [1, -1]) * (heads * WIDTH // 2)
            return array("i", [0]) * (heads * WIDTH)
        stream_tag = 0 if pos < self.shared.p else stream + 1
        start = ((pos * 127 + stream_tag * 4421) & 65535) + first*WIDTH
        return bank(kind)[start:start + heads*WIDTH]

    def pack(self, plan, kind, first, heads):
        # Construct storage directly by concatenation, independently of slot().
        data = array("i")
        for pos in range(plan.p):
            data.extend(self.vector(kind, 0, pos, first, heads))
        for stream in range(plan.b):
            for pos in range(plan.p, plan.cap):
                data.extend(self.vector(kind, stream, pos, first, heads))
        require(len(data) == plan.slots * heads * WIDTH, "packed input length")
        return data

    def oracle(self, stream, pos, head):
        """One logical query, with unbounded Python integers and no physical slot mapping."""
        q = self.vector(0, stream, pos, head, 1)
        scores = []
        for i in range(pos+1):
            k = self.vector(1, stream, i, head//4, 1)
            dot = 0
            for t in range(0, WIDTH, 4):
                part = sum(q[t+j] * k[t+j] for j in range(4))
                dot += nearest(part, 8192)
            scores.append(nearest(dot * 11585, 1 << 20))
        maximum = max(scores)
        mass = [MASS[min(18432, nearest(maximum-s, 4))] for s in scores]
        denominator = sum(mass)
        require(1 << 20 <= denominator <= LIMIT << 20, "denominator bounds")
        sums = [0] * WIDTH
        for i, weight in enumerate(mass):
            v = self.vector(2, stream, i, head//4, 1)
            for t in range(WIDTH):
                sums[t] += v[t] * weight
        require(max(map(abs, sums)) < 1 << 62, "numerator bound")
        return array("i", scores), array("i", (nearest(x, denominator) for x in sums))
