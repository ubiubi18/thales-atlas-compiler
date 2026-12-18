"""Replace only the vocabulary in the exact A and B files."""
from pathlib import Path
import struct
import sys

payload=Path('cache/packed.bin').read_bytes()
for tag in ('A','B'):
    original=(Path(sys.argv[1])/f'{tag}-Exact.tac').read_bytes()
    header=bytearray(original[:64])
    magic,mode,d,r,t=struct.unpack_from('<5I',header)
    if (magic,mode,d,r,t)!=(0x31424154,1 if tag=='A' else 2,288,15951,433869):
        raise ValueError('Wrong source model')
    struct.pack_into('<2I',header,20,len(payload),0x32444854)
    body=original[64+r*(d+4)+2*32000:]
    dst=Path('models')/f'{tag}-Packed.tac'
    dst.write_bytes(header+payload+body)
    if dst.read_bytes()[64+len(payload):]!=body:
        raise ValueError('Body or tokenizer changed')
    print(dst,dst.stat().st_size)
