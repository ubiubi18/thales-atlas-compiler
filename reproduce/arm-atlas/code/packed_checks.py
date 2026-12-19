"""Check all signed widths, descriptor padding, full-width fallback and TX backpressure."""
import random
from amaranth.sim import Simulator
from board_data import unpack_packed
from board_packed import PackedReturn


def expected(values):
    widths = []
    data = bytearray()
    for start in range(0,len(values),16):
        tile = values[start:start+16]
        w = max((x if x>=0 else ~x).bit_length()+1 for x in tile)
        mask = (1<<w)-1
        widths.append(w)
        data += sum((x&mask)<<(i*w) for i,x in enumerate(tile)).to_bytes(2*w,'little')
    header = sum(w<<(5*i) for i,w in enumerate(widths)).to_bytes((5*len(widths)+7)//8,'little')
    if len(header)+len(data) >= len(values)*30//8:
        return sum((x&((1<<30)-1))<<(30*i) for i,x in enumerate(values)).to_bytes(len(values)*30//8,'little')
    return header+data


def test():
    dut = PackedReturn()
    sim = Simulator(dut)
    sim.add_clock(1e-6)
    rng = random.Random(78231)
    cases = []
    for n in (4,8,12):
        # The target group includes a signed minimum and maximum. At least
        # one narrow group ensures a 30-bit group also travels in short form.
        for w in range(1,31):
            widths = [w,1]+[rng.randint(1,30) for _ in range(n-2)]
            cases.append(widths)
        cases += [[30]*n, [29]*(n//2)+[30]*(n-n//2), [1]*n]

    async def bench(ctx):
        for widths in cases:
            values = []
            for w in widths:
                limit = 1<<(w-1)
                tile = [-limit,limit-1]+[rng.randrange(-limit,limit) for _ in range(14)]
                rng.shuffle(tile)
                values.extend(tile)
            reference = expected(values)
            assert unpack_packed(reference,len(values)) == values
            pairs = [(a&0x3fffffff) | ((b&0x3fffffff)<<30) for a,b in zip(values[::2],values[1::2])]
            ctx.set(dut.pairs,len(pairs))
            ctx.set(dut.begin,1)
            await ctx.tick()
            ctx.set(dut.begin,0)
            for i,data in enumerate(pairs):
                ctx.set(dut.number,i)
                ctx.set(dut.data,data)
                ctx.set(dut.push,1)
                await ctx.tick()
            ctx.set(dut.push,0)
            assert ctx.get(dut.size)==len(reference)
            ctx.set(dut.start,1)
            await ctx.tick()
            ctx.set(dut.start,0)
            observed = bytearray()
            held = None
            for _ in range(40*len(reference)+300):
                accept = rng.randrange(3)==0
                ctx.set(dut.ready,accept)
                byte = ctx.get(dut.byte) if ctx.get(dut.valid) else None
                if held is not None:
                    assert byte==held
                held = None if accept else byte
                if accept and byte is not None:
                    observed.append(byte)
                read = ctx.get(dut.read)
                address = ctx.get(dut.address)
                await ctx.tick()
                if read:
                    ctx.set(dut.result,pairs[address])
                if len(observed)==len(reference):
                    break
            assert observed==reference
            for _ in range(12):
                assert not ctx.get(dut.valid)
                await ctx.tick()

    sim.add_testbench(bench)
    sim.run()
    valid = expected([0]*64)
    for packet in (valid[:-1],valid+b'\0',b'\0'+valid[1:],b'\x1f'+valid[1:],
                   valid[:2]+bytes([valid[2]|128])+valid[3:],bytes(241)):
        try:
            unpack_packed(packet,64)
        except ValueError:
            continue
        raise AssertionError('malformed packet accepted')
    print(f'PASS {len(cases)} RTL packets, signed widths 1 through 30 and six malformed packets')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Use ordinary Python with assertions enabled')
    test()
