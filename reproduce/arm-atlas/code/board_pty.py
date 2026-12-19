"""Exercise the hardware client on an isolated local pseudo-terminal backed by CXXRTL."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import pty
from select import select
import sys
from board_host import BoardClient, Port, Simulator, frame
from board_data import synthetic


def read_all(fd,n):
    data = bytearray()
    while len(data)<n:
        if not select([fd],[],[],10)[0]:
            raise TimeoutError('no request from the local client')
        part = os.read(fd,n-len(data))
        if not part:
            raise OSError('closed pseudo-terminal')
        data += part
    return bytes(data)


def serve(fd):
    with Simulator(Path('board-build/sim-receiver')) as sim:
        for _ in range(12):  # identify, load, identify, eight maps, identify
            head = read_all(fd,6)
            packet = head + read_all(fd,2+int.from_bytes(head[4:6],'little'))
            reply,_ = sim.exchange(packet)
            # Fragment replies independently of the USB driver's buffering.
            while reply:
                n = os.write(fd,reply[:13])
                if not n:
                    raise OSError('short PTY write')
                reply = reply[n:]

        # Start overwriting a valid image, then stop after half the weights.
        # Test 4 lets the simulated receiver time out without the rest of the frame.
        packet = frame(2, 91, bytes(2048*20))
        reply,_ = sim.exchange(packet[:6+1024*20], test=4)
        assert not reply
        probe = BoardClient(sim,'receiver')
        assert probe.identify()==(0,0)
        probe.command(0x10,bytes(64),expect=3)


def main():
    weights,gains,tests = synthetic()
    vectors,expected = tests[0]
    master,slave = pty.openpty()
    try:
        # macOS pseudo-terminals reject the custom IOSSIOSPEED ioctl. A PTY is
        # only a byte stream. The simulated pins still use 25 clocks per bit.
        speed = 115200 if sys.platform=='darwin' else 1000000
        with Port(os.ttyname(slave),baudrate=speed) as port, ThreadPoolExecutor(1) as pool:
            port.serial.timeout = 120  # CPU wall time for the simulated weight upload
            peer = pool.submit(serve,master)
            client = BoardClient(port,'receiver')
            assert client.identify()==(0,0)
            client.load(weights,gains)
            assert client.identify()==(1,0)
            output = []
            for index,x in enumerate(vectors):
                output.extend(client.matrix(index,x))
            assert client.identify()==(1,0) and expected==output
            peer.result()
    finally:
        os.close(slave)
        os.close(master)
    print(f'PASS local PTY at nominal {speed} with 12 exchanges, 896 matched integers and interrupted reload protection')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Use ordinary Python with assertions enabled')
    main()
