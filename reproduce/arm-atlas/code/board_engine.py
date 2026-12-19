"""ULX3S top level. Only the clock and the USB-serial RX/TX pins leave this design."""
from amaranth import (Array, Cat, ClockDomain, ClockSignal, Const, Elaboratable, Module,
                      Mux, ResetInserter, ResetSignal, Signal, unsigned)
from amaranth.lib.memory import Memory
from am_bank import Bank
from feedback_rtl import Reuse, MAPS
from board_uart import Serial, update_crc
from board_data import TARGETS


class Board(Elaboratable):
    def __init__(self, path):
        self.path = path
        self.clk = Signal(name='clk')
        self.rx = Signal(name='rx', init=1)
        self.tx = Signal(name='tx', init=1)
        self.ports = [self.clk, self.rx, self.tx]

    def elaborate(self, platform):
        m = Module()
        m.domains.sync = ClockDomain('sync')
        startup = Signal(init=1, reset_less=True)
        m.d.sync += startup.eq(0)
        m.d.comb += [ClockSignal().eq(self.clk), ResetSignal().eq(startup)]
        uart = Serial()
        m.submodules.uart = uart
        m.d.comb += [uart.rx.eq(self.rx), self.tx.eq(uart.tx)]

        reuse = self.path != 'original'
        packed = self.path == 'packed'
        host_gain = packed or self.path == 'receiver'
        engine = (Reuse('thales17', host_gain=host_gain) if reuse
                  else Bank('thales17', pipeline=True))
        bank = engine.bank if reuse else engine
        reload_weights = Signal()
        m.submodules.engine = ResetInserter(reload_weights)(engine)
        width = len(bank.lo)
        assert bank.words == 5 and width in (30, 46)
        load_bytes = 2048*20 + (0 if host_gain else 448*4)
        inputs = [n//2 if reuse else n*rows//32 for n, rows in MAPS]
        outputs = [rows//2 for _, rows in MAPS]
        layer = Signal(3)
        in_pairs = Array(Const(n, 9) for n in inputs)[layer]
        out_pairs = Array(Const(n, 7) for n in outputs)[layer]
        out_bytes = Array(Const(n*2*width//8, 16) for n in outputs)[layer]

        # A map can start only after a complete frame. The consumer may be much
        # slower than the two-lane producer, so capture the entire output as well.
        imem = Memory(shape=unsigned(16), depth=max(inputs), init=[])
        omem = Memory(shape=unsigned(2*width), depth=max(outputs), init=[])
        m.submodules.imem, m.submodules.omem = imem, omem
        put, get = imem.write_port(), imem.read_port()
        capture, read = omem.write_port(), omem.read_port()
        m.d.comb += [get.en.eq(0), read.en.eq(0)]
        offered = Signal(9)
        returned = Signal(7)
        ticks = Signal(16)
        m.d.comb += [engine.pair.eq(get.data), capture.addr.eq(returned),
                     capture.data.eq(Cat(bank.lo, bank.hi))]
        ready = engine.ready if reuse else Const(1)
        if packed:
            from board_packed import PackedReturn
            m.submodules.compressor = compressor = PackedReturn()
            m.d.comb += [compressor.pairs.eq(out_pairs), compressor.number.eq(returned),
                         compressor.push.eq(capture.en), compressor.data.eq(capture.data),
                         read.en.eq(compressor.read), read.addr.eq(compressor.address),
                         compressor.result.eq(read.data)]

        # Stage a little-endian 32-bit chunk every four bytes. A separate clock
        # commits a completed five-word line to the resident weight RAM.
        byte = uart.data
        staging = Signal(32)
        addr = Signal(11)
        part = Signal(3)
        commit = Signal()
        gains = Signal()
        program = Signal()
        if not host_gain:
            # Keep even inactive write addresses inside the 448-word scale memory.
            bank.scale_address = Mux(gains & program, addr, 0)
        m.d.comb += [bank.load.eq(program | commit), bank.address.eq(addr),
                     bank.target.eq(Mux(commit, 5, Mux(gains, 6, part))),
                     bank.word.eq(Cat(staging[8:], byte))]
        m.d.sync += commit.eq(0)
        with m.If(commit):
            m.d.sync += addr.eq(addr+1)
            with m.If(addr == 2047):
                m.d.sync += gains.eq(1)

        # T3 + opcode + tag + byte count (LE) + body + CRC (BE).
        # A rejected load always leaves the accelerator disarmed if RAM changed.
        op, tag, status = Signal(8), Signal(8), Signal(8)
        length, pos = Signal(16), Signal(16)
        crc, first_crc = Signal(16), Signal(8)
        crc_in = update_crc(m, crc, Mux(uart.send, uart.byte, byte))
        loaded = Signal()
        active = Signal()
        idle = Signal(23)
        length_now = Cat(length[:8], byte)
        is_map = (op >= 0x10) & (op <= 0x17)
        m.d.sync += idle.eq(Mux(~active | uart.received, 0, idle+1))

        reply_bytes = Signal(16)
        body = Signal(64)
        send_outputs = Signal()
        header = Signal(112)
        left = Signal(5)
        group = Signal(4*width)
        pair_index = Signal(7)

        with m.FSM(init='WAIT') as protocol:
            with m.State('WAIT'):
                with m.If(uart.received & (byte == ord('T'))):
                    m.d.sync += active.eq(1)
                    m.next = 'MAGIC'
            with m.State('MAGIC'):
                with m.If(uart.received):
                    with m.If(byte == ord('3')):
                        m.d.sync += crc.eq(0)
                        m.next = 'OP'
                    with m.Elif(byte != ord('T')):
                        m.d.sync += active.eq(0)
                        m.next = 'WAIT'
            with m.State('OP'):
                with m.If(uart.received):
                    m.d.sync += [op.eq(byte), crc.eq(crc_in)]
                    m.next = 'TAG'
            with m.State('TAG'):
                with m.If(uart.received):
                    m.d.sync += [tag.eq(byte), crc.eq(crc_in)]
                    m.next = 'LEN0'
            with m.State('LEN0'):
                with m.If(uart.received):
                    m.d.sync += [length[:8].eq(byte), crc.eq(crc_in)]
                    m.next = 'LEN1'
            with m.State('LEN1'):
                with m.If(uart.received):
                    m.d.sync += [length[8:].eq(byte), crc.eq(crc_in), pos.eq(0),
                                 status.eq(2), staging.eq(0)]
                    with m.If((op == 1) & (length_now == 0)):
                        m.d.sync += status.eq(0)
                    with m.Elif((op == 2) & (length_now == load_bytes)):
                        m.d.comb += reload_weights.eq(1)
                        m.d.sync += [loaded.eq(0), layer.eq(0), addr.eq(0),
                                     part.eq(0), gains.eq(0), status.eq(0)]
                    with m.Elif(is_map):
                        with m.If(~loaded):
                            m.d.sync += status.eq(3)
                        with m.Elif(op[:3] != layer):
                            m.d.sync += status.eq(4)
                        with m.Elif(length_now == (in_pairs << 1)):
                            m.d.sync += status.eq(0)
                    with m.If(length_now == 0):
                        m.next = 'CRC0'
                    with m.Else():
                        m.next = 'PAYLOAD'
            with m.State('PAYLOAD'):
                with m.If(uart.received):
                    m.d.sync += [crc.eq(crc_in), pos.eq(pos+1), staging.eq(Cat(staging[8:], byte))]
                    with m.If((status == 0) & (op == 2) & (pos[:2] == 3)):
                        m.d.comb += program.eq(1)
                        with m.If(gains):
                            m.d.sync += addr.eq(addr+1)
                        with m.Elif(part == 4):
                            m.d.sync += [part.eq(0), commit.eq(1)]
                        with m.Else():
                            m.d.sync += part.eq(part+1)
                    with m.If((status == 0) & is_map & pos[0]):
                        m.d.comb += [put.en.eq(1), put.addr.eq(pos[1:]),
                                     put.data.eq(Cat(staging[24:], byte))]
                    with m.If(pos+1 == length):
                        m.next = 'CRC0'
            with m.State('CRC0'):
                with m.If(uart.received):
                    m.d.sync += first_crc.eq(byte)
                    m.next = 'CRC1'
            with m.State('CRC1'):
                with m.If(uart.received):
                    m.d.sync += [active.eq(0), reply_bytes.eq(0), send_outputs.eq(0), body.eq(0)]
                    m.next = 'REPLY'
                    with m.If(crc != Cat(byte, first_crc)):
                        m.d.sync += status.eq(1)
                    with m.Elif(status == 0):
                        with m.If(op == 1):
                            ident = bytes((1, TARGETS.index(self.path), width, 25, 1, 0))
                            m.d.sync += [reply_bytes.eq(8),
                                         body.eq(Cat(Const(int.from_bytes(ident, 'little'), 48),
                                                     loaded, Const(0,7), layer, Const(0,5)))]
                        with m.Elif(op == 2):
                            m.d.sync += loaded.eq(1)
                        with m.Else():
                            m.d.comb += [get.en.eq(1), get.addr.eq(0)]
                            m.d.sync += [offered.eq(0), returned.eq(0), ticks.eq(0)]
                            if packed:
                                m.d.comb += compressor.begin.eq(1)
                            m.next = 'RUN'
            with m.State('RUN'):
                m.d.sync += ticks.eq(ticks+1)
                with m.If(offered < in_pairs):
                    m.d.comb += engine.valid.eq(1)
                    with m.If(ready):
                        m.d.sync += offered.eq(offered+1)
                        with m.If(offered+1 < in_pairs):
                            m.d.comb += [get.en.eq(1), get.addr.eq(offered+1)]
                with m.If(bank.ready_pair):
                    m.d.comb += capture.en.eq(1)
                    m.d.sync += returned.eq(Mux(returned+1 == out_pairs, 0, returned+1))
                    with m.If(returned+1 == out_pairs):
                        if packed:
                            m.d.sync += [body.eq(ticks), send_outputs.eq(1), layer.eq(layer+1)]
                            m.next = 'SIZE'
                        else:
                            m.d.sync += [body.eq(ticks), send_outputs.eq(1), reply_bytes.eq(out_bytes+2),
                                         layer.eq(layer+1)]
                            m.next = 'REPLY'
                with m.Elif(ticks == 1023):
                    # Require a fresh load after an internal pipeline error.
                    m.d.sync += [loaded.eq(0), status.eq(5)]
                    m.next = 'REPLY'
            if packed:
                with m.State('SIZE'):
                    m.d.sync += reply_bytes.eq(compressor.size+2)
                    m.next = 'REPLY'
            with m.State('REPLY'):
                m.d.sync += [header.eq(Cat(Const(0x3352,16), status, tag, reply_bytes, body)),
                             pos.eq(0), crc.eq(0), pair_index.eq(0),
                             left.eq(Mux(send_outputs, 8, 6+reply_bytes))]
                m.next = 'HEADER'
            with m.State('HEADER'):
                m.d.comb += [uart.send.eq(1), uart.byte.eq(header[:8])]
                with m.If(uart.ready):
                    with m.If(pos >= 2):
                        m.d.sync += crc.eq(crc_in)
                    m.d.sync += [header.eq(header >> 8), left.eq(left-1), pos.eq(pos+1)]
                    with m.If(left == 1):
                        with m.If(send_outputs):
                            if packed:
                                m.d.comb += compressor.start.eq(1)
                                m.next = 'COMPRESSED'
                            else:
                                m.next = 'READ0'
                        with m.Else():
                            m.next = 'CHECK0'
            if packed:
                with m.State('COMPRESSED'):
                    m.d.comb += [uart.send.eq(compressor.valid), uart.byte.eq(compressor.byte),
                                 compressor.ready.eq(uart.ready)]
                    with m.If(uart.ready & compressor.valid):
                        m.d.sync += [pos.eq(pos+1), crc.eq(crc_in)]
                        with m.If(pos+1 == 6+reply_bytes):
                            m.next = 'CHECK0'
            else:
                # Four signed results fit exactly in 15 or 23 bytes.
                with m.State('READ0'):
                    m.d.comb += [read.en.eq(1), read.addr.eq(pair_index)]
                    m.next = 'READ1'
                with m.State('READ1'):
                    m.d.comb += [read.en.eq(1), read.addr.eq(pair_index+1)]
                    m.d.sync += group[:2*width].eq(read.data)
                    m.next = 'PACK'
                with m.State('PACK'):
                    m.d.sync += [group[2*width:].eq(read.data), left.eq(width//2),
                                 pair_index.eq(pair_index+2)]
                    m.next = 'RESULTS'
                with m.State('RESULTS'):
                    m.d.comb += [uart.send.eq(1), uart.byte.eq(group[:8])]
                    with m.If(uart.ready):
                        m.d.sync += [group.eq(group >> 8), left.eq(left-1),
                                     pos.eq(pos+1), crc.eq(crc_in)]
                        with m.If(left == 1):
                            with m.If(pos+1 == 6+reply_bytes):
                                m.next = 'CHECK0'
                            with m.Else():
                                m.next = 'READ0'
            with m.State('CHECK0'):
                m.d.comb += [uart.send.eq(1), uart.byte.eq(crc[8:])]
                with m.If(uart.ready):
                    m.next = 'CHECK1'
            with m.State('CHECK1'):
                m.d.comb += [uart.send.eq(1), uart.byte.eq(crc[:8])]
                with m.If(uart.ready):
                    m.next = 'WAIT'
        # Override the pending receive state on a truncated frame or invalid stop bit.
        with m.If(active & ((idle.all() & ~uart.received) | uart.bad_stop)):
            m.d.sync += [active.eq(0), protocol.state.eq(protocol.encoding['WAIT'])]
        return m
