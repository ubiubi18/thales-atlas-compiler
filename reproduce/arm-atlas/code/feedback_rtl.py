"""Replay each activation vector locally across the 16-row output tiles in AM."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from amaranth import Elaboratable, Module, Mux, Signal, unsigned
from amaranth.back import rtlil
from amaranth.lib.memory import Memory
from amaranth.sim import Simulator
from am_bank import Bank
from am_spec import BANKS, VECTORS, accumulation_width

ROW_MODES = tuple(name for name in BANKS if name != "dense4_pack")

# (input width, number of rows), in the order required by the weight store.
MAPS = ((64,192), (64,64), (64,128), (128,64))*2
RAW = Path('raw')


class Reuse(Elaboratable):
    def __init__(self, mode, *, host_gain=False):
        self.bank = b = Bank(mode, pipeline=True, host_gain=host_gain)
        self.valid = Signal()
        self.ready = Signal()
        self.pair = Signal(16)
        self.ports = [b.load,b.target,b.address,b.word,self.valid,self.ready,self.pair,
                      b.ready_pair,b.lo,b.hi]

    def elaborate(self, platform):
        m = Module()
        b = self.bank
        m.submodules.bank = b
        cache = Memory(shape=unsigned(16),depth=64,init=[])
        m.submodules.cache = cache
        wr, rd = cache.write_port(), cache.read_port()
        # One layer is 1,024 accepted pairs. The four matrices begin at pair
        # offsets 0, 384, 512 and 768. The last vector occupies two blocks of 32.
        slot = Signal(10)
        block = slot[5:10]
        first = (block==0) | (block==12) | (block==16) | (block==24) | (block==25)
        index = Mux(slot[8:10]==3, slot[:6], slot[:5])
        advance = ~b.load & (~first | self.valid)
        m.d.comb += [
            self.ready.eq(~b.load & first),
            wr.en.eq(self.ready & self.valid), wr.addr.eq(index), wr.data.eq(self.pair),
            rd.en.eq(advance & ~first), rd.addr.eq(index)
        ]
        # The first tile writes RAM and passes the input through. Later tiles read
        # the same RAM. The two paths have identical one-cycle latency.
        bypass = Signal()
        pair = Signal(16, reset_less=True)
        m.d.sync += [b.valid.eq(advance), bypass.eq(first), pair.eq(self.pair)]
        m.d.comb += b.pair.eq(Mux(bypass,pair,rd.data))
        with m.If(advance):
            m.d.sync += slot.eq(slot+1)
        return m


async def program(ctx, b, payload):
    """Program weights and gains once, with the original 32-bit memory protocol."""
    assert len(payload['weights'])==2048 and len(payload['gains'])==b.num_scales
    ctx.set(b.load,1)
    for i, line in enumerate(payload['weights']):
        ctx.set(b.address,i)
        for k in range(b.words):
            ctx.set(b.target,k)
            ctx.set(b.word,(line >> (32*k)) & 0xffffffff)
            await ctx.tick()
        ctx.set(b.target,b.words)
        await ctx.tick()
    for i, word in enumerate([] if b.host_gain else payload['gains']):
        ctx.set(b.target,b.words+1)
        ctx.set(b.address,i)
        ctx.set(b.word,word)
        await ctx.tick()
    ctx.set(b.load,0)


def restore(values, gains, offset=0):
    """Scale completed rows using the same unsigned 16-bit integers as the hardware."""
    assert len(gains) == 448 and offset + len(values) <= 896
    return [v * ((gains[i//2] >> (16*(i%2))) & 65535)
            for i, v in enumerate(values, offset)]


def vector_check(mode):
    raw = (VECTORS/('bank_'+mode+'.json')).read_bytes()
    data = json.loads(raw)
    dut = Reuse(mode)
    b = dut.bank
    sim = Simulator(dut)
    sim.add_clock(1e-6)
    digest = hashlib.sha256()
    rows = []

    async def bench(ctx):
        await program(ctx,b,data)
        cycle = 0
        expected = {}
        # The test offers the next vector immediately and holds the input stable
        # during backpressure. Reference output edges use the independent map sizes.
        schedule = []
        offers = []
        for trial, item in enumerate(data['trials']):
            start = len(schedule)
            before = len(offers)
            index = 0
            outputs = iter(item['outputs'])
            for n,m in MAPS:
                width = n//2
                vector = item['inputs'][index:index+width]
                for tile in range(m//16):
                    assert item['inputs'][index:index+width]==vector
                    for j,word in enumerate(vector):
                        if not tile and trial==2 and (j%11==0 or j+1==width):
                            schedule.append((1,0))
                        if not tile:
                            offers.append(word)
                        schedule.append((int(tile==0),1))
                    index += width
                    for lane in range(8):
                        edge = len(schedule)-1+b.core.delay+6+b.extra+lane
                        assert edge not in expected
                        expected[edge] = next(outputs),next(outputs)
            assert next(outputs,None) is None and index==len(item['inputs'])==2048
            rows.append(dict(mode=mode,trial=trial,input_pairs=len(offers)-before,original_pairs=index,
                             cycles_to_last_pair=max(expected)-start+1,stalls=len(schedule)-start-index,
                             verified_lanes=len(item['outputs'])))
        schedule.extend([(1,0)]*(b.core.delay+b.extra+16))
        used = checked = 0
        for cycle,(ready,valid) in enumerate(schedule):
            ctx.set(dut.pair,offers[used] if used<len(offers) else 0xbeef)
            ctx.set(dut.valid,valid)
            assert ctx.get(dut.ready)==ready,(mode,cycle,'ready')
            used += ready*valid
            await ctx.tick()
            assert ctx.get(b.ready_pair)==int(cycle in expected),(mode,cycle,'output strobe')
            if cycle in expected:
                actual = ctx.get(b.lo),ctx.get(b.hi)
                assert actual==expected[cycle],(mode,cycle,actual,expected[cycle])
                for value in actual:
                    digest.update(value.to_bytes(8,'little',signed=True))
                checked += 2
        assert used==3*320 and checked==3*896

    sim.add_testbench(bench)
    sim.run()
    return [dict(**r,vectors_sha256=hashlib.sha256(raw).hexdigest(),
                 outputs_sha256=digest.hexdigest()) for r in rows]


def write_csv(name, rows):
    RAW.mkdir(exist_ok=True)
    with (RAW/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def route(host_gain=False):
    # Keep this follow-up's intermediate netlists separate from the AM run.
    import os
    from am_route import build,report
    label = 'receiver' if host_gain else 'feedback'
    modes = ROW_MODES if host_gain else BANKS
    root = Path(label+'-build')
    root.mkdir(exist_ok=True)
    os.chdir(root)
    Path('rtl').mkdir(exist_ok=True)
    for name in modes:
        dut=Reuse(name,host_gain=host_gain)
        s=rtlil.convert(dut,name='core',ports=dut.ports,emit_src=False)
        Path('rtl','pipe_'+name+'.il').write_text(s)
        build('pipe_'+name)
    table = label+'-routes.csv'
    report(['pipe_'+name for name in modes],table)
    # am_route defaults to the width of the final gain product. This variant
    # sends the unscaled accumulator over the link.
    if host_gain:
        with (RAW/table).open() as f:
            rows = list(csv.DictReader(f))
        for row in rows:
            row['accumulator_bits'] = accumulation_width(row['mode'])
        write_csv(table, rows)
    Path('../raw').mkdir(exist_ok=True)
    for file in (table,label+'-reports.json'):
        Path('../raw',file).write_bytes((RAW/file).read_bytes())


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions are required')
    arg=argparse.ArgumentParser()
    arg.add_argument('action',choices=['test','route','receiver-route'])
    action = arg.parse_args().action
    if action != 'test':
        route(action == 'receiver-route')
    else:
        results=[]
        for name in BANKS:
            results.extend(vector_check(name))
            print(name, 'ready/valid and all output cycles verified',flush=True)
        write_csv('feedback-rtl.csv',results)
