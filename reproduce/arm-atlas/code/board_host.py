"""Stop-and-wait board client. Never programs a device or scans for ports."""
from binascii import crc_hqx
import os
import struct
import subprocess
from time import perf_counter_ns
from board_data import MAPS, TARGETS, unpack, unpack_packed


def frame(op, tag, body):
    data = struct.pack('<BBH',op,tag,len(body)) + body
    return b'T3' + data + crc_hqx(data,0).to_bytes(2,'big')


def parse(packet, tag):
    if len(packet)<8 or packet[:2]!=b'R3' or packet[3]!=tag:
        raise ValueError('bad board response header or tag')
    if len(packet)!=8+int.from_bytes(packet[4:6],'little'):
        raise ValueError('incorrect board frame length')
    if crc_hqx(packet[2:-2],0)!=int.from_bytes(packet[-2:],'big'):
        raise ValueError('bad response CRC')
    return packet[2],packet[6:-2]


def exact(stream,n):
    result = stream.read(n)
    if len(result)!=n:
        raise RuntimeError('incomplete reply or serial timeout')
    return result


class Simulator:
    kind = 'cxxrtl'

    def __init__(self, path):
        self.binary = path.resolve()

    def __enter__(self):
        self.proc = subprocess.Popen([self.binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        return self

    def exchange(self, packet, test=0):
        self.proc.stdin.write(struct.pack('<IB',len(packet),test)+packet)
        self.proc.stdin.flush()
        length,cycles = struct.unpack('<IQ',exact(self.proc.stdout,12))
        if length>1200:
            raise RuntimeError('invalid simulator envelope')
        return exact(self.proc.stdout,length),cycles

    def __exit__(self, exc, *_):
        try:
            self.proc.stdin.close()
            status = self.proc.wait(timeout=10)
        finally:
            if self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait()
            self.proc.stdout.close()
        if not exc and status:
            raise RuntimeError('simulation failed')


class Port:
    kind = 'serial'

    def __init__(self, path, *, baudrate=1000000):
        self.baudrate = baudrate
        if not os.path.isabs(path) or not path.startswith('/dev/'):
            raise ValueError('specify the actual local serial device path')
        self.path = path

    def __enter__(self):
        import serial
        self.serial = serial.Serial(port=None, baudrate=self.baudrate, timeout=5, write_timeout=5,
                                    exclusive=True, rtscts=False, dsrdtr=False)
        self.serial.dtr = False
        self.serial.rts = False
        self.serial.port = self.path
        self.serial.open()
        self.serial.reset_input_buffer()
        return self

    def exchange(self, packet, test=0):
        if test:
            raise ValueError('pin fault tests run in simulation only')
        if self.serial.write(packet)!=len(packet):
            raise RuntimeError('short serial write')
        prefix = exact(self.serial,6)
        n = int.from_bytes(prefix[4:6],'little')
        if prefix[:2]!=b'R3' or n>1152:
            raise ValueError('invalid serial response')
        return prefix + exact(self.serial,n+2),None

    def __exit__(self, *_):
        self.serial.close()


class BoardClient:
    def __init__(self, link, path):
        self.link = link
        self.path = path
        self.width = 30 if path in ('receiver','packed') else 46
        self.tag = 0
        self.clear_stats()
        self.gains = None

    def clear_stats(self):
        self.sent = self.received = self.compute = self.wire = self.roundtrip_ns = 0

    def command(self, op, body=b'', *, fault=0, corrupt=False, expect=0):
        if self.link.kind!='cxxrtl' and (fault or corrupt or expect):
            raise ValueError('simulator test on hardware transport')
        self.tag = (self.tag+1) & 255
        data = frame(op, self.tag, body)
        if corrupt:
            data = data[:-1] + bytes([data[-1]^1])
        start = perf_counter_ns()
        answer,cycles = self.link.exchange(data, fault)
        self.roundtrip_ns += perf_counter_ns()-start
        self.sent += len(data)
        self.received += len(answer)
        self.wire += cycles or 0
        status,result = parse(answer,self.tag)
        if status!=expect:
            raise RuntimeError(f'command {op} returned board status {status}, expected {expect}')
        if status and result:
            raise RuntimeError('unexpected error payload')
        return result

    def identify(self, **kwargs):
        result = self.command(1,**kwargs)
        expected = bytes((1,TARGETS.index(self.path),self.width,25,1,0))
        if len(result)!=8 or result[:6]!=expected or result[6]>1 or result[7]>7:
            raise RuntimeError('wrong board image or protocol revision')
        return tuple(result[6:])

    def load(self, weights, gains, *, corrupt=False):
        if len(weights)!=2048 or len(gains)!=896:
            raise ValueError('wrong parameter count')
        blob = b''.join(w.to_bytes(20,'little') for w in weights)
        if self.width==46:
            blob += struct.pack('<896H',*gains)
        if self.command(2,blob,corrupt=corrupt,expect=int(corrupt)):
            raise ValueError('unexpected upload payload')
        self.gains = None if corrupt else gains

    def matrix(self, index, vector, fault=0):
        n,rows = MAPS[index]
        if self.gains is None or len(vector)!=n:
            raise ValueError('missing parameters or incorrect activation length')
        data = vector*(rows//16) if self.path=='original' else vector
        result = self.command(0x10+index,data,fault=fault)
        ticks = int.from_bytes(result[:2],'little')
        expected = n*rows//32 + {'original':20, 'reuse':21, 'receiver':16, 'packed':16}[self.path]
        if ticks!=expected:
            raise RuntimeError(f'wrong pipeline latency {ticks}, expected {expected}')
        self.compute += ticks
        y = (unpack_packed(result[2:],rows) if self.path=='packed'
             else unpack(result[2:], self.width, rows))
        if self.width==30:
            start = sum(r for _,r in MAPS[:index])
            return [x*self.gains[start+j] for j,x in enumerate(y)]
        return y
