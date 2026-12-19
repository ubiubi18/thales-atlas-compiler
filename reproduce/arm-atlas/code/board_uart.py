"""Single-clock 8N1 transceiver for the ULX3S USB serial port."""
from amaranth import Cat, Const, Elaboratable, Module, Signal
from amaranth.lib.cdc import FFSynchronizer


class Serial(Elaboratable):
    def __init__(self):
        self.rx = Signal(init=1)
        self.tx = Signal(init=1)
        self.received = Signal()
        self.data = Signal(8)
        self.bad_stop = Signal()
        self.send = Signal()
        self.byte = Signal(8)
        self.ready = Signal()

    def elaborate(self, platform):
        m = Module()
        period = 25  # 25 MHz / 1 Mbaud
        pin = Signal(init=1)
        m.submodules.sync_rx = FFSynchronizer(self.rx, pin, init=1, stages=2)
        delay = Signal(range(period))
        phase = Signal(range(11))
        shift = Signal(8)
        m.d.sync += [self.received.eq(0), self.bad_stop.eq(0)]
        with m.If(phase == 0):
            with m.If(~pin):
                m.d.sync += [phase.eq(1), delay.eq(period//2-1)]
        with m.Elif(delay != 0):
            m.d.sync += delay.eq(delay-1)
        with m.Else():
            m.d.sync += delay.eq(period-1)
            with m.If(phase == 1):
                # Ignore a start pulse shorter than half a bit.
                with m.If(pin):
                    m.d.sync += phase.eq(0)
                with m.Else():
                    m.d.sync += phase.eq(2)
            with m.Elif(phase == 10):
                m.d.sync += [phase.eq(0), self.bad_stop.eq(~pin),
                             self.received.eq(pin), self.data.eq(shift)]
            with m.Else():
                m.d.sync += [shift.eq(Cat(shift[1:], pin)), phase.eq(phase+1)]

        hold = Signal(range(period))
        left = Signal(range(11))
        bits = Signal(10, init=1023)
        m.d.comb += [self.ready.eq(left == 0), self.tx.eq(bits[0])]
        with m.If(self.ready):
            with m.If(self.send):
                m.d.sync += [bits.eq(Cat(Const(0, 1), self.byte, Const(1, 1))),
                             left.eq(10), hold.eq(period-1)]
        with m.Elif(hold != 0):
            m.d.sync += hold.eq(hold-1)
        with m.Else():
            m.d.sync += [bits.eq(Cat(bits[1:], Const(1, 1))),
                         left.eq(left-1), hold.eq(period-1)]
        return m


def update_crc(m, state, byte):
    """One byte of CRC-16/XMODEM. The check covers the frame body."""
    value = state
    for bit in reversed(range(8)):
        next_value = Signal(16)
        m.d.comb += next_value.eq((value << 1) ^ ((value[15] ^ byte[bit]).replicate(16) & 0x1021))
        value = next_value
    return value
