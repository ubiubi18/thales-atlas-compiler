"""One layer of grouped-query attention. Submit all devices before synchronizing."""
from array import array
from contextlib import ExitStack, contextmanager
import hashlib
from time import monotonic_ns

from audit import require
from reference import Fixture, HEADS, MASS, SENTINEL, WIDTH, nearest, plans


class Shard:
    def __init__(self, dev, index, devices, plan, fixture):
        dev.select()
        self.dev, self.plan = dev, plan
        self.heads = HEADS // devices
        self.first = self.heads * index
        self.log_heads = self.heads.bit_length() - 1
        self.words = self.heads * WIDTH

        def upload(kind, first, heads):
            data = fixture.pack(plan, kind, first, heads)
            return dev.alloc(len(data), data)

        self.q = upload(0, self.first, self.heads)
        self.k = upload(1, self.first // 4, self.heads // 4)
        self.v = upload(2, self.first // 4, self.heads // 4)
        self.table = dev.alloc(len(MASS), MASS)
        self.error = dev.alloc(1, array("i", [0]))
        self.z = dev.alloc(min(128, plan.b * plan.cap) * self.heads * plan.cap)
        self.y = dev.alloc(plan.slots * self.words, array("i", [SENTINEL]) * (plan.slots * self.words))

    def submit(self, tile, warps=None):
        self.dev.select()
        active, start, count = tile
        args = (self.plan.layout, self.log_heads, start, count)
        end = start + count
        grid = ((end + 3) // 4, count*self.heads, active)
        self.dev.launch("kv_scores", grid, 128, self.q, self.k, self.z, self.error, *args)
        if warps is None:
            warps = 8 if active * count == 1 and 128 <= end <= 512 else 4
        require(warps in (4, 8), "bad warp count")
        self.dev.launch(f"kv_attend{warps}", (self.heads, count, active), warps * 32,
                        self.z, self.v, self.table, self.y, self.error, *args)

    def result(self):
        self.dev.select()
        flags = self.error.read()[0]
        require(flags == 0, f"device {self.dev.ordinal} integer error mask {flags}")
        return self.y.read()

    def compare_oracle(self, fixture, tile):
        self.dev.select()
        active, start, count = tile
        end = start + count
        z = self.z.read(active * count * self.heads * end)
        y = self.result()
        scored = attended = 0
        for j in range(active):
            for i in range(count):
                pos = start + i
                for h in range(self.heads):
                    head = self.first + h
                    scores, values = fixture.oracle(j, pos, head)
                    off = ((j*count + i)*self.heads + h) * end
                    dst = (self.plan.slot(j, pos)*self.heads + h) * WIDTH
                    require(z[off:off+pos+1] == scores, ("scores", j, pos, head))
                    require(all(t == SENTINEL for t in z[off+pos+1:off+end]), "causal mask")
                    require(y[dst:dst+WIDTH] == values, ("attention", j, pos, head))
                    scored += len(scores)
                    attended += len(values)
        return scored, attended


@contextmanager
def allocated(devices):
    with ExitStack() as stack:
        for device in devices:
            stack.enter_context(device.buffers())
        yield


def team(devices, plan, fixture):
    return [Shard(d, i, len(devices), plan, fixture) for i, d in enumerate(devices)]


def execute(shards, tiles, warps=None):
    begin = monotonic_ns()
    for tile in tiles:
        for s in shards:
            s.submit(tile, warps)
    for s in shards:
        s.dev.sync()
    return monotonic_ns() - begin


def check_repeat(dev):
    rows, width = 16, 151936
    dev.select()
    first = array("i", range(width))
    logits = dev.alloc(rows*width, first + array("i", [SENTINEL]) * ((rows-1)*width))
    ids = dev.alloc(rows, array("i", [width-1] + [-1]*(rows-1)))
    dev.launch("kv_repeat", (width//128, rows-1, 1), 128, logits, ids)
    dev.sync()
    require(logits.read() == first*rows and ids.read() == array("i", [width-1])*rows, "row copy")


def verify(devices):
    totals = dict(scores=0, attention=0, copies=0)
    with allocated(devices):
        for dev in devices:
            check_repeat(dev)
            totals["copies"] += 1
    # (streams, input length, prefix, output count, last query only, ties)
    cases = [(1, 1, 0, 1, False, False), (2, 2, 1, 1, False, True),
             (4, 7, 3, 3, False, False), (2, 4, 4, 3, False, False),
             (2, 5, 0, 1, False, False), (2, 129, 127, 1, True, False),
             (2, 1152, 1151, 1, True, False)]
    for b, n, p, k, last, ties in cases:
        plan = plans(b, n, p, k)[1]
        fixture = Fixture(plan, ties)
        with allocated(devices):
            lanes = team(devices, plan, fixture)
            tiles = [(b, n-1, 1)] if last else list(plan.tiles())
            for tile in tiles:
                for groups in (4, 8):
                    for lane in lanes:
                        lane.dev.select()
                        for buf in (lane.z, lane.y):
                            buf.write(array("i", [SENTINEL])*buf.words)
                    execute(lanes, [tile], groups)
                    for lane in lanes:
                        scores, values = lane.compare_oracle(fixture, tile)
                        totals["scores"] += scores
                        totals["attention"] += values
    require(totals == dict(scores=178688, attention=434176, copies=len(devices)),
            "incomplete oracle coverage")
    return totals


def compare(base, shared):
    """Match every logical output. Hash in global stream, position, head order."""
    plan = shared[0].plan
    combined = hashlib.sha256()
    buffers = []
    for left, right in zip(base, shared, strict=True):
        dense = left.result()
        require(SENTINEL not in dense, "an output was not written")
        a, b = memoryview(dense).cast("B"), memoryview(right.result()).cast("B")
        width = left.words * 4
        prefix = plan.p * width
        for j in range(plan.b):
            start = j * plan.cap * width
            end = start + plan.cap * width
            tail = prefix + j * (plan.cap - plan.p) * width
            require(a[start:start+prefix] == b[:prefix], "prefix output changed")
            require(a[start+prefix:end] == b[tail:tail+end-start-prefix], "tail output changed")
        buffers.append((a, width))
    for pos in range(plan.b * plan.cap):
        for buf, width in buffers:
            combined.update(buf[pos*width:(pos+1)*width])
    return combined.hexdigest()


def median(values):
    seq = sorted(values)
    return (seq[(len(seq)-1)//2] + seq[len(seq)//2] + 1) // 2


def benchmark(devices, b, n, p, rounds):
    require(2 <= b <= 16 and 1 <= n <= 768 and 0 <= p <= n, "invalid benchmark shape")
    require(1 <= rounds <= 101, "rounds must be in 1..101")
    dense, shared = plans(b, n, p)
    fixture = Fixture(shared)
    rows = []
    with allocated(devices):
        teams = [team(devices, plan, fixture) for plan in (dense, shared)]
        tiles = [list(plan.tiles()) for plan in (dense, shared)]
        for arm in (0, 1):
            execute(teams[arm], tiles[arm])
        expected = compare(*teams)
        seed = 117637
        for rep in range(rounds):
            seed = (1664525*seed + 1013904223) & 0xffffffff
            first = (seed >> 31) & 1
            ns = [0, 0]
            for arm in (first, 1-first):
                ns[arm] = execute(teams[arm], tiles[arm])
            require(compare(*teams) == expected, "non-repeatable output")
            rows.append(dict(round=rep, shared_first=first, private_ns=ns[0], shared_ns=ns[1]))
        per_gpu = [[(s.k.words + s.v.words)*4 for s in lanes] for lanes in teams]
    if len(devices) == 2:
        # A separate, untimed full-head control catches wrong cross-device head order.
        with allocated(devices[:1]):
            control = team(devices[:1], dense, fixture)
            execute(control, tiles[0])
            digest = hashlib.sha256(control[0].result()).hexdigest()
            require(digest == expected, "two shards disagree with full-head control")
    return dict(streams=b, inputs=n, prefix=p, private_kv_bytes_per_gpu=per_gpu[0],
                shared_kv_bytes_per_gpu=per_gpu[1], full_head_control=len(devices) == 2,
                private_median_ns=median(r["private_ns"] for r in rows),
                shared_median_ns=median(r["shared_ns"] for r in rows),
                paired_ratio_ppm=median(nearest(r["private_ns"]*10**6, r["shared_ns"]) for r in rows),
                output_sha256=expected, rounds=rows)
