"""Replay the same eight AM maps with a rate-limited input and a modeled return FIFO."""
import hashlib
import json
from amaranth.sim import Simulator
from am_bank import Bank
from am_spec import BANKS, VECTORS
from feedback_rtl import Reuse, MAPS, ROW_MODES, program, restore, write_csv


def sweep(mode, path):
    reuse = path != 'original'
    host_gain = path == 'receiver'
    raw = (VECTORS / ('bank_'+mode+'.json')).read_bytes()
    data = json.loads(raw)
    example = data['trials'][0]
    dut = Reuse(mode, host_gain=host_gain) if reuse else Bank(mode, pipeline=True)
    b = dut.bank if reuse else dut
    sim = Simulator(dut)
    sim.add_clock(1e-6)
    rows = []

    async def bench(ctx):
        await program(ctx, b, data)
        for width in (16, 8, 4, 2):
            # Each independent direction has the same width. An input pair is
            # presented on the edge that completes its 16 bits. Outputs join the
            # return queue after that edge. The next map waits for the full result.
            gap = 16 // width
            offset = sent = cycles = drain = peak = 0
            values = []
            for n, m in MAPS:
                count = n*m//32
                take = n//2 if reuse else count
                pairs = example['inputs'][offset:offset+take]
                offset += count
                ticks = accepted = pending = 0
                start = len(values)
                while len(values) < start+m:
                    ticks += 1
                    offer = accepted < take and ticks % gap == 0
                    ctx.set(dut.valid, int(offer))
                    if offer:
                        assert not reuse or ctx.get(dut.ready)
                        ctx.set(dut.pair, pairs[accepted])
                        accepted += 1
                    await ctx.tick()
                    pending = max(0, pending-width)
                    if ctx.get(b.ready_pair):
                        values.extend([ctx.get(b.lo), ctx.get(b.hi)])
                        pending += 2*len(b.lo)
                        peak = max(peak, pending)
                    assert ticks <= gap*count + 64
                assert accepted == take
                delay = b.core.delay + (10 if host_gain else b.extra + 12 + int(reuse))
                assert ticks == count + take*(gap-1) + delay
                cycles += ticks
                sent += accepted
                ctx.set(dut.valid, 0)
                while pending > 0:
                    await ctx.tick()
                    assert not ctx.get(b.ready_pair)
                    drain += 1
                    pending -= width
            if host_gain:
                values = restore(values, data['gains'])
            assert offset == 2048 and values == example['outputs']
            rows.append(dict(mode=mode, path=path,
                             bits_per_cycle_each_way=width, input_pairs=sent, checked_values=len(values),
                             cycles_to_output=cycles, extra_drain_cycles=drain,
                             cycles_with_return=cycles+drain, peak_queue_bits=peak,
                             vectors_sha256=hashlib.sha256(raw).hexdigest(),
                             outputs_sha256=hashlib.sha256(b''.join(
                                 x.to_bytes(8, 'little', signed=True) for x in values)).hexdigest()))

    sim.add_testbench(bench)
    sim.run()
    return rows


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions are required')
    results = []
    for name in BANKS:
        paths = ('original', 'reuse', 'receiver') if name in ROW_MODES else ('original', 'reuse')
        for path in paths:
            rows = sweep(name, path)
            print(name, rows[0]['path'], [r['cycles_with_return'] for r in rows], flush=True)
            results.extend(rows)
    write_csv('feedback-link.csv', results)
