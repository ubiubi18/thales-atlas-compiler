"""Streaming 16-output dot-product cores. Emit RTLIL or check clocked behavior."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from amaranth import Array, Const, Elaboratable, Module, Mux, Signal, signed
from amaranth.back import rtlil
from amaranth.sim import Simulator
from am_spec import (CORES, FRACTION, LANES, LENGTH, VECTORS, accumulation_width,
                     weight_width)

# Q14 constants. Row k+4 is a quarter turn from row k.
THALES = [(16384, 0), (15124, 6302), (11585, 11585), (6302, 15124)]
EVEN = [(16384, 0), (15137, 6270), (11585, 11585), (6270, 15137)]


class Tile(Elaboratable):
    def __init__(self, mode):
        self.mode = mode
        self.valid = Signal()
        self.first = Signal()
        self.last = Signal()
        self.x0 = Signal(signed(8))
        self.x1 = Signal(signed(8))
        self.weights = Signal(weight_width(mode))
        self.done = Signal()
        self.sums = [Signal(signed(accumulation_width(mode)), name=f'acc{i}') for i in range(LANES)]
        self.ports = [self.valid, self.first, self.last, self.x0, self.x1,
                      self.weights, self.done, *self.sums]
        # Delay in rising edges from an accepted input to the corresponding result.
        self.delay = 6 if mode in FRACTION else (5 if mode == 'dense4_pack' else 3)

    def elaborate(self, platform):
        m = Module()

        def reg(value, shape=None):
            # Valid is reset separately. Data in empty pipeline slots is irrelevant.
            q = Signal(shape if shape is not None else value.shape(), reset_less=True)
            m.d.sync += q.eq(value)
            return q

        valid, first, last = self.valid, self.first, self.last
        for _ in range(self.delay):
            strobe = Signal()
            m.d.sync += strobe.eq(valid)
            valid, first, last = strobe, reg(first), reg(last)
        x, y, w = reg(self.x0), reg(self.x1), reg(self.weights)
        if self.mode in FRACTION:
            table = EVEN if self.mode.startswith('even') else THALES
            axis = w[9*LANES:]
            a, b = [Array(Const(p[j], signed(16)) for p in table)[axis] for j in range(2)]
            ax, ay, bx, by = [reg(z, signed(23)) for z in (a*x, a*y, b*x, b*y)]
            p0, p1 = reg(ax+by, signed(23)), reg(ay-bx, signed(23))
            frac = FRACTION[self.mode]

            def round_project(z):
                shift = 14-frac
                if shift:
                    # Round nearest, ties away from zero, also for negative values.
                    z = (z + (1 << (shift-1)) - (z < 0)) >> shift
                return reg(z, signed(9+frac))

            u, v = round_project(p0), round_project(p1)
            w = reg(reg(reg(w[:9*LANES])))
            terms = []
            for i in range(LANES):
                p = reg(Mux(w[8*LANES+i], v, u))
                coeff = reg(w.word_select(i, 8).as_signed())
                terms.append(reg(p*coeff))
        elif self.mode == 'dense4_pack':
            # Pack a signed pair of weights per activation into one 17 x 8 product.
            # A negative low half borrows one from the arithmetic high half.
            xr, yr = reg(x), reg(y)
            terms = []
            for i in range(0, LANES, 2):
                out = []
                for j, activation in enumerate((xr, yr)):
                    a = w.word_select(2*i+j, 4).as_signed()
                    b = w.word_select(2*i+2+j, 4).as_signed()
                    packed = reg(a+(b << 12), signed(17))
                    product = reg(activation*packed)
                    lo = reg(product[:12].as_signed())
                    hi = reg(product[12:].as_signed()+product[11], signed(12))
                    out.append((lo, hi))
                for lane in range(2):
                    terms.append(reg(out[0][lane]+out[1][lane]))
        else:
            width = 4 if self.mode == 'dense4' else 8
            terms = []
            for i in range(LANES):
                s = reg(x*w.word_select(2*i, width).as_signed())
                t = reg(y*w.word_select(2*i+1, width).as_signed())
                terms.append(reg(s+t))

        m.d.sync += self.done.eq(valid & last)
        with m.If(valid):
            for accum, term in zip(self.sums, terms):
                m.d.sync += accum.eq(Mux(first, term, accum+term))
        return m


def simulate(mode):
    source = 'dense4' if mode == 'dense4_pack' else mode
    raw = (VECTORS/(source+'.json')).read_bytes()
    cases = json.loads(raw)
    if mode == 'dense4_pack':
        # Cover every 8-bit activation and every ordered pair of signed 4-bit
        # weights once. Eight pairs in parallel. Isolate x; y is zero.
        for x in range(-128, 128):
            for start in range(0, 256, 8):
                w = 0
                expected = []
                for i in range(8):
                    a, b = divmod(start+i, 16)
                    a -= 8
                    b -= 8
                    w |= ((a & 15) | ((b & 15) << 8)) << (16*i)
                    expected.extend((x*a, x*b))
                cases.append(dict(pairs=[[x, 0, w]], expected=expected, trained=False))
    dut = Tile(mode)
    sim = Simulator(dut)
    sim.add_clock(1e-6)  # Arbitrary functional test period.
    stream = []
    expected = {}
    counts = dict(mode=mode, delay=dut.delay, frames=0, trained=0,
                  inputs=0, bubbles=0, checked_lanes=0, errors=0)
    for k, case in enumerate(cases):
        pairs = case['pairs']
        assert 1 <= len(pairs) <= LENGTH.get(mode, 64)
        counts['frames'] += 1
        counts['trained'] += int(case['trained'])
        for j, (x, y, w) in enumerate(pairs):
            if k % 3 == 2 and (j % 7 == 0 or j == len(pairs)-1):
                # Exercise a noisy invalid cycle, including start/end strobes.
                stream.append((0, 1, 1, -128, 127, 17))
                counts['bubbles'] += 1
            assert -128 <= x <= 127 and -128 <= y <= 127
            assert 0 <= w < 1 << len(dut.weights)
            stream.append((1, int(j == 0), int(j == len(pairs)-1), x, y, w))
            counts['inputs'] += 1
        expected[len(stream)-1+dut.delay] = case['expected']
    stream.extend([(0, 0, 0, 0, 0, 0)] * (dut.delay+2))
    digest = hashlib.sha256()

    async def bench(ctx):
        for tick, record in enumerate(stream):
            for signal, value in zip(dut.ports[:6], record):
                ctx.set(signal, value)
            await ctx.tick()
            assert ctx.get(dut.done) == int(tick in expected), (mode, tick, 'done')
            if tick in expected:
                actual = [ctx.get(s) for s in dut.sums]
                assert actual == expected[tick], (mode, tick, actual, expected[tick])
                for val in actual:
                    digest.update(val.to_bytes(8, 'little', signed=True))
                counts['checked_lanes'] += LANES
    sim.add_testbench(bench)
    sim.run()
    assert counts['checked_lanes'] == LANES*len(cases)
    return dict(**counts, vectors_sha256=hashlib.sha256(raw).hexdigest(),
                outputs_sha256=digest.hexdigest())


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions are required')
    arg = argparse.ArgumentParser()
    arg.add_argument('action', choices=('emit', 'test'))
    action = arg.parse_args().action
    if action == 'emit':
        Path('rtl').mkdir(exist_ok=True)
        for name in CORES:
            tile = Tile(name)
            content = rtlil.convert(tile, name='core', ports=tile.ports, emit_src=False)
            Path('rtl', name+'.il').write_text(content)
    else:
        results = []
        for name in CORES:
            results.append(simulate(name))
            print(name, results[-1]['checked_lanes'], 'verified', flush=True)
        Path('raw').mkdir(exist_ok=True)
        with Path('raw/am-rtl.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(results)
