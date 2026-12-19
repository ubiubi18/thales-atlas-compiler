"""AN matrix engine with resident packed weights, per-row/group scales and two output lanes."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from amaranth import Elaboratable, Module, Mux, Signal, signed, unsigned
from amaranth.lib.memory import Memory
from amaranth.back import rtlil
from amaranth.sim import Simulator
from am_spec import BANKS, LANES, VECTORS, accumulation_width, bank_width, weight_width
from am_rtl import Tile


class Bank(Elaboratable):
    def __init__(self, mode, pipeline=False, *, host_gain=False):
        if host_gain and mode == 'dense4_pack':
            raise ValueError('Grouped Q4 needs a different gain for each partial sum')
        self.host_gain = host_gain
        self.pipeline = pipeline
        self.extra = (1 if mode == "dense4_pack" else 2) if pipeline else 0
        self.mode = mode
        self.core = Tile(mode)
        self.width = weight_width(mode)
        self.words = (self.width+31)//32
        self.num_scales = 2048 if mode == 'dense4_pack' else 448
        # Setup only. Targets 0..words-1 stage little-endian 32-bit chunks.
        # Target words commits the line. Target words+1 writes one pair of gains.
        self.load = Signal()
        self.target = Signal(4)
        self.address = Signal(11)
        # Shared loader address by default. A narrower scale RAM can be driven separately.
        self.scale_address = self.address
        self.word = Signal(32)
        self.valid = Signal()
        self.pair = Signal(16)
        self.ready_pair = Signal()
        width = accumulation_width(mode) if host_gain else bank_width(mode)
        self.lo = Signal(signed(width))
        self.hi = Signal(signed(width))
        self.ports = [self.load, self.target, self.address, self.word,
                      self.valid, self.pair, self.ready_pair, self.lo, self.hi]

    def elaborate(self, platform):
        m = Module()
        core = self.core
        m.submodules.dot = core
        grouped = self.mode == 'dense4_pack'
        weights = Memory(shape=unsigned(self.width), depth=2048, init=[])
        m.submodules.weights = weights
        ww, wr = weights.write_port(), weights.read_port()
        if not self.host_gain:
            scales = Memory(shape=unsigned(32), depth=self.num_scales, init=[])
            m.submodules.scales = scales
            sw, sr = scales.write_port(), scales.read_port()
        line = Signal(32*self.words, reset_less=True)
        for i in range(self.words):
            with m.If(self.load & (self.target == i)):
                m.d.sync += line.word_select(i, 32).eq(self.word)
        m.d.comb += [
            ww.en.eq(self.load & (self.target == self.words)), ww.addr.eq(self.address),
            ww.data.eq(line[:self.width])
        ]
        if not self.host_gain:
            m.d.comb += [sw.en.eq(self.load & (self.target == self.words+1)),
                         sw.addr.eq(self.scale_address), sw.data.eq(self.word)]

        def reg(value):
            v = Signal(value.shape())
            m.d.sync += v.eq(value)
            return v

        # The host provides quantized input pairs in the eight matrices' fixed order.
        # One layer has 24 tiles of 32 cycles, then four of 64 cycles.
        accept = self.valid & ~self.load
        slot = Signal(11)
        with m.If(accept):
            m.d.sync += slot.eq(slot+1)
        p = reg(slot)
        x = reg(self.pair)
        down = p[8:10] == 3
        first = (p[:5] == 0) & (~down | ~p[5])
        last = (p[:5] == 31) & (~down | p[5])
        m.d.comb += [
            wr.addr.eq(slot), wr.en.eq(accept),
            core.x0.eq(x[:8]), core.x1.eq(x[8:]), core.weights.eq(wr.data),
            core.valid.eq(reg(accept)),
            core.first.eq(p[:3] == 0 if grouped else first),
            core.last.eq(p[:3] == 7 if grouped else last)
        ]
        if grouped:
            group_start = (p[3:5] == 0) & (~down | ~p[5])
            group_end = last
            for _ in range(core.delay+1):
                group_start, group_end = reg(group_start), reg(group_end)

        # A completed group arrives no more often than every eight cycles.
        # Two multipliers apply two stored scales per cycle while the tile continues.
        lanes = [Signal.like(s, reset_less=True) for s in core.sums]
        remaining = Signal(range(9))
        issue = remaining != 0
        start = Signal()
        finish = Signal()
        with m.If(core.done):
            m.d.sync += remaining.eq(8)
            m.d.sync += [a.eq(b) for a, b in zip(lanes, core.sums)]
            if grouped:
                m.d.sync += [start.eq(group_start), finish.eq(group_end)]
        with m.Elif(issue):
            m.d.sync += remaining.eq(remaining-1)
            m.d.sync += [a.eq(b) for a,b in zip(lanes[:-2],lanes[2:])]

        if self.host_gain:
            # One fixed gain per row can be restored by the consumer after transport.
            m.d.comb += [self.ready_pair.eq(issue), self.lo.eq(lanes[0]), self.hi.eq(lanes[1])]
            return m
        address = Signal(range(self.num_scales))
        m.d.comb += [sr.addr.eq(address), sr.en.eq(issue)]
        with m.If(issue):
            m.d.sync += address.eq(Mux(address == self.num_scales-1, 0, address+1))
        def scale(value, factor):
            value = reg(value)
            if not self.pipeline:
                return reg(value*factor)
            # Register the RAM output. Split a wide signed product into unsigned
            # low and signed high halves so no DSP is chained with a wide adder.
            value, factor = reg(value), reg(factor)
            if grouped:
                return reg(value*factor)
            lo = reg(value[:16]*factor)
            hi = reg(value[16:].as_signed()*factor)
            return reg(lo+(hi << 16))

        def delay(v):
            for _ in range(2+self.extra):
                v = reg(v)
            return v

        products = [scale(lanes[i], sr.data.word_select(i, 16)) for i in range(2)]
        have = delay(issue)
        if grouped:
            begin, end = delay(start), delay(finish)
            m.d.sync += self.ready_pair.eq(have & end)
            # Delay lines revisit a given pair after exactly eight valid products.
            with m.If(have):
                for out, term in zip((self.lo, self.hi), products):
                    fifo = [Signal.like(out, reset_less=True) for _ in range(8)]
                    total = Mux(begin, term, fifo[-1]+term)
                    m.d.sync += [out.eq(total), fifo[0].eq(total)]
                    m.d.sync += [a.eq(b) for a,b in zip(fifo[1:], fifo[:-1])]
        else:
            m.d.sync += [self.ready_pair.eq(have), self.lo.eq(products[0]), self.hi.eq(products[1])]
        return m


def simulate(mode, pipeline=False):
    raw = (VECTORS/('bank_'+mode+'.json')).read_bytes()
    data = json.loads(raw)
    dut = Bank(mode, pipeline)
    sim = Simulator(dut)
    sim.add_clock(1e-6)
    digest = hashlib.sha256()
    rows = []

    async def bench(ctx):
        setup = 0
        ctx.set(dut.load, 1)
        for i, line in enumerate(data['weights']):
            ctx.set(dut.address, i)
            for k in range(dut.words):
                ctx.set(dut.target, k)
                ctx.set(dut.word, (line >> (32*k)) & 0xffffffff)
                await ctx.tick()
            ctx.set(dut.target, dut.words)
            await ctx.tick()
            setup += dut.words+1
        for i, gains in enumerate(data['gains']):
            ctx.set(dut.target, dut.words+1)
            ctx.set(dut.address, i)
            ctx.set(dut.word, gains)
            await ctx.tick()
            setup += 1
        ctx.set(dut.load, 0)
        # Run two adjacent streams and one stream with bubbles, without reloading.
        stream, expected = [], {}
        for trial, obj in enumerate(data['trials']):
            start = len(stream)
            outputs = iter(obj['outputs'])
            for slot, x in enumerate(obj['inputs']):
                if trial == 2 and (slot % 17 == 0 or slot % 64 == 63):
                    stream.append(None)
                stream.append(x)
                count = 64 if slot % 1024 >= 768 else 32
                if slot % count == count-1:
                    for lane in range(8):
                        edge = len(stream)-1+dut.core.delay+5+dut.extra+lane
                        assert edge not in expected
                        expected[edge] = (next(outputs), next(outputs))
            assert next(outputs, None) is None
            rows.append(dict(mode=mode, trial=trial, setup_cycles=setup, inputs=len(obj['inputs']),
                             elapsed_to_last_pair=max(expected)-start+1, bubbles=len(stream)-start-len(obj['inputs']),
                             checked_lanes=len(obj['outputs']), errors=0))
        stream += [None]*(dut.core.delay+dut.extra+15)
        checked = 0
        for edge, pair in enumerate(stream):
            ctx.set(dut.valid, int(pair is not None))
            ctx.set(dut.pair, 0xff81 if pair is None else pair)
            await ctx.tick()
            assert ctx.get(dut.ready_pair) == int(edge in expected), (mode, edge, 'valid')
            if edge in expected:
                actual = ctx.get(dut.lo), ctx.get(dut.hi)
                assert actual == expected[edge], (mode, edge, actual, expected[edge])
                for val in actual:
                    digest.update(val.to_bytes(8, 'little', signed=True))
                checked += 2
        assert checked == 3*896
    sim.add_testbench(bench)
    sim.run()
    return [dict(**row, vectors_sha256=hashlib.sha256(raw).hexdigest(),
                 outputs_sha256=digest.hexdigest()) for row in rows]


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions are required')
    arg = argparse.ArgumentParser()
    arg.add_argument('action', choices=('emit', 'test'))
    arg.add_argument('--pipeline', action='store_true')
    parsed = arg.parse_args()
    action, pipeline = parsed.action, parsed.pipeline
    prefix = 'pipe' if pipeline else 'bank'
    if action == 'emit':
        Path('rtl').mkdir(exist_ok=True)
        for name in BANKS:
            dut = Bank(name, pipeline)
            content = rtlil.convert(dut, name='core', ports=dut.ports, emit_src=False)
            Path('rtl', prefix+'_'+name+'.il').write_text(content)
    else:
        results = []
        for name in BANKS:
            results.extend(simulate(name, pipeline))
            print(name, 'verified', flush=True)
        Path('raw').mkdir(exist_ok=True)
        with Path('raw/am-'+prefix+'-rtl.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(results)
