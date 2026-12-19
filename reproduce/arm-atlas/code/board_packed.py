"""Variable-width ULX3S return path. Shares the existing 96-pair output memory."""
from amaranth import Cat, Const, Elaboratable, Module, Mux, Signal


class PackedReturn(Elaboratable):
    def __init__(self):
        # The matrix engine supplies two signed 30-bit results on each push.
        self.begin = Signal()
        self.pairs = Signal(7)
        self.push = Signal()
        self.number = Signal(7)
        self.data = Signal(60)
        self.size = Signal(10)
        # Read port on the existing result buffer, one cycle of latency.
        self.read = Signal()
        self.address = Signal(7)
        self.result = Signal(60)
        # The UART is much slower than a bit per clock. Hold each byte until accepted.
        self.start = Signal()
        self.valid = Signal()
        self.ready = Signal()
        self.byte = Signal(8)

    def elaborate(self, platform):
        m = Module()
        count = Signal(7)
        header = Signal(4)
        raw = Signal(10)
        total = Signal(10)
        tags = Signal(60)
        mask = Signal(29)
        combined = Signal(29)
        width = Signal(5)
        # An all-sign lane needs one bit. Each other bit differing from
        # the sign needs its own position and one more bit for the sign.
        m.d.comb += [
            combined.eq(mask | (self.data[:29] ^ self.data[29].replicate(29)) |
                        (self.data[30:59] ^ self.data[59].replicate(29))),
            width.eq(1),
            self.size.eq(Mux(total < raw, total, raw)),
        ]
        for bit in range(29):
            with m.If(combined[bit]):
                m.d.comb += width.eq(bit+2)
        with m.If(self.begin):
            # Shifts keep descriptor and fallback size calculations out of the DSPs.
            groups = self.pairs[3:]
            nbytes = ((groups << 2) + groups + 7) >> 3
            m.d.sync += [count.eq(self.pairs), header.eq(nbytes), total.eq(nbytes),
                         raw.eq((groups << 6)-(groups << 2)), tags.eq(0), mask.eq(0)]
        with m.Elif(self.push):
            with m.If(self.number[:3] == 7):
                m.d.sync += [tags.word_select(self.number[3:],5).eq(width),
                             total.eq(total+(width << 1)), mask.eq(0)]
            with m.Else():
                m.d.sync += mask.eq(combined)

        # A tie uses the original representation. Payload length distinguishes
        # that case, so incompressible data costs no additional bytes.
        pending = Signal(60)
        last_tag = Signal(4)
        w = Signal(5)
        word = Signal(30)
        high = Signal(30)
        second = Signal()
        left = Signal(5)
        offset = Signal(3)
        buffer = Signal(8)
        full = Signal()
        m.d.comb += [self.valid.eq(full), self.byte.eq(buffer)]
        with m.If(full & self.ready):
            m.d.sync += full.eq(0)

        with m.FSM(init='WAIT'):
            with m.State('WAIT'):
                with m.If(self.start):
                    m.d.sync += [self.address.eq(0), offset.eq(0), last_tag.eq(header),
                                 pending.eq(tags)]
                    with m.If(total < raw):
                        m.next = 'TAGS'
                    with m.Else():
                        m.next = 'READ'
            with m.State('TAGS'):
                m.d.comb += [self.valid.eq(1), self.byte.eq(pending[:8])]
                with m.If(self.ready):
                    m.d.sync += [pending.eq(pending >> 8), last_tag.eq(last_tag-1)]
                    with m.If(last_tag == 1):
                        m.next = 'READ'
            with m.State('READ'):
                m.d.comb += self.read.eq(1)
                m.next = 'PAIR'
            with m.State('PAIR'):
                active_width = Mux(total < raw, tags[:5], Const(30,5))
                m.d.sync += [word.eq(self.result[:30]), high.eq(self.result[30:]),
                             second.eq(0), left.eq(active_width), w.eq(active_width)]
                m.next = 'BIT'
            with m.State('BIT'):
                with m.If(~full):
                    m.d.sync += [buffer.eq(Cat(buffer[1:],word[0])), offset.eq(offset+1),
                                 full.eq(offset==7), word.eq(word >> 1), left.eq(left-1)]
                    with m.If(left == 1):
                        with m.If(~second):
                            m.d.sync += [word.eq(high), second.eq(1), left.eq(w)]
                        with m.Else():
                            with m.If(self.address[:3] == 7):
                                m.d.sync += tags.eq(tags >> 5)
                            with m.If(self.address+1 == count):
                                m.d.sync += self.address.eq(0)
                                m.next = 'WAIT'
                            with m.Else():
                                m.d.sync += self.address.eq(self.address+1)
                                m.next = 'READ'
        return m
