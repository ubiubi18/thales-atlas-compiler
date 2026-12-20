"""Expand the one-byte sphere and 4/5/6-bit models using only the Python standard library."""
import argparse
import hashlib
from math import isqrt
from pathlib import Path
import struct

from sphere import CODEBOOK

V, C, D, H = 65, 16, 48, 128
START = 8 + V + V*D
END = START + 32768
DEFAULT = Path(__file__).resolve().parent / "results/mix-recent4-801.bin"


def unbox(data):
    """Convert each of the 8192 signed cuboid corners to three 6-bit fields."""
    at = START + 14336
    if data[:4] == b"TLY1":
        from layers import book, MODES
        if len(data) != 34427 or data[4] not in MODES:
            raise ValueError("Invalid layered model")
        shapes = list(struct.iter_unpack("3B", book(data[4])))
        if max(data[at:at+8192]) >= 8*len(shapes):
            raise ValueError("Reserved corner code")
        books = [shapes]*4
        constraint = 3
    elif len(data)==34811 and data[:4]==b"TCB1" and data[4] in (1, 2, 3):
        books = [list(struct.iter_unpack("3B", data[p:p+96])) for p in range(at,at+384,96)]
        at += 384
        constraint = data[4]
    else:
        raise ValueError("Invalid cuboid model")
    tables = []
    for shapes in books:
        if len(set(shapes)) != len(shapes):
            raise ValueError("Duplicate shape")
        table = []
        for xyz in shapes:
            r2 = sum(t*t for t in xyz)
            if (min(xyz) == 0 or max(xyz) > 31 or (constraint == 1 and r2 != 729)
                    or (constraint == 2 and isqrt(r2)**2 != r2)):
                raise ValueError("Invalid cuboid shape")
            for corner in range(8):
                table.append(sum((32 + (-v if corner & (4 >> k) else v)) << (6*k)
                                 for k, v in enumerate(xyz)))
        tables.append(table)
    buffer = used = 0
    payload = bytearray()
    for i, index in enumerate(data[at:at+8192]):
        buffer |= tables[(i//16)%4][index] << used
        used += 18
        while used >= 8:
            payload.append(buffer & 255)
            buffer >>= 8
            used -= 8
    return b"TMX1\x02" + data[5:START+14336] + payload + data[at+8192:]


def gains(data, bits, step):
    """Little-endian signed fields with a midpoint offset."""
    buffer = used = 0
    mask = (1 << bits) - 1
    for byte in data:
        buffer |= byte << used
        used += 8
        while used >= bits:
            yield ((buffer & mask) - (1 << (bits - 1))) * step
            buffer >>= bits
            used -= bits
    if used:
        raise ValueError("Truncated gain stream")


def expand(data):
    if data[:4] == b"TZ01":
        from compact import decode
        data = decode(data)
    if data[:4] == b"TLY1" and len(data)>4 and data[4]>=8:
        from scale_code import expand_packet
        return expand_packet(data)
    if data[:4] in (b"TCB1", b"TLY1"):
        data = unbox(data)
    if len(data) != 44667:
        raise ValueError("Expected 44667 bytes")
    magic, mode, n, ctx, width = struct.unpack_from("<4s4B", data)
    if (n, ctx, width) != (V, C, D) or len(set(data[8:8+V])) != V:
        raise ValueError("Invalid header or alphabet")
    if any(abs(x) > 16 for x in memoryview(data)[8+V:START].cast("b")):
        raise ValueError("Invalid embedding")
    if (magic, mode) == (b"T3D1", 1):
        book = [struct.pack("3b", *xyz) for xyz in CODEBOOK]
        first = b"".join(book[i] for i in data[START:END])
        target = b"T3D1"
    elif magic == b"TMX1" and mode in (2, 3):
        far = gains(data[START:START+4096], 4, 8)
        middle = gains(data[START+4096:START+14336], 5, 4)
        recent = gains(data[START+14336:END], 6, 4)
        basis = ((-1,2,2), (2,-1,2), (2,2,-1)) if mode == 2 else ((2,0,0), (0,2,0), (0,0,2))
        first = bytearray()
        for _ in range(H):
            for position in range(12):
                direction = basis[position % 3]
                for _ in range(16):
                    gain = next(far if position < 4 else middle)
                    first.extend((component * gain) & 255 for component in direction)
            first.extend(next(recent) & 255 for _ in range(4*D))
        target = b"TLM1"
    else:
        raise ValueError("Expected the literal sphere or one of the two recent-four models")
    return target + b"\0" + data[5:START] + first + data[END:]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=DEFAULT)
    parser.add_argument("--out", type=Path, help="Create this new file without overwriting anything")
    args = parser.parse_args()
    try:
        packed = args.checkpoint.read_bytes()
        restored = expand(packed)
        if args.out:
            with args.out.open("xb") as f:
                f.write(restored)
    except (OSError, ValueError) as e:
        parser.error(str(e))
    print(f"{len(packed)} bytes -> {len(restored)} bytes")
    print("Expanded SHA-256", hashlib.sha256(restored).hexdigest())


if __name__ == "__main__":
    main()
