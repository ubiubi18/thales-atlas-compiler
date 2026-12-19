"""Lossless frame storage controls. Reconstruct the complete AS01 file before inference."""
from collections import Counter
import csv
from hashlib import sha256
import heapq
import io
import itertools
import lzma
from pathlib import Path
import zlib

# Each 16-output tile stores one sorted pair of 3-bit axis indices and 12 other bytes.
TILES = (384,128,256,256)*2
PAIRS = [a+8*b for a,b in itertools.combinations(range(8),2)]
ORTHOGONAL = [i+8*(i+4) for i in range(4)]
PREFIX = 41628


def integers(data, bits):
    assert len(data)*8%bits==0
    buf = int.from_bytes(data,'little')
    return [(buf>>i)&((1<<bits)-1) for i in range(0,len(data)*8,bits)]


def packed(fields):
    value = size = 0
    for v,b in fields:
        assert 0<=v<(1<<b)
        value |= v<<size
        size += b
    return value.to_bytes((size+7)//8,'little')


def lengths(values):
    counts = Counter(values)
    heap = [(size,[value]) for value,size in counts.items()]
    heapq.heapify(heap)
    sizes = dict.fromkeys(PAIRS,0)
    if len(heap)==1:
        sizes[heap[0][1][0]]=1
    while len(heap)>1:
        n,a = heapq.heappop(heap)
        m,b = heapq.heappop(heap)
        for label in a+b:
            sizes[label]+=1
        heapq.heappush(heap,(m+n,a+b))
    return bytes(sizes[p] for p in PAIRS)


def codes(sizes):
    out = {}
    code = prev = 0
    for width,pair in sorted(zip(sizes,PAIRS,strict=True)):
        if not width:
            continue
        code <<= width-prev
        assert code < 1<<width
        # The first bit of each canonical prefix is written to the low bit.
        out[pair] = (int(format(code,f'0{width}b')[::-1],2),width)
        code += 1
        prev = width
    return out


def encode(data, learned):
    assert len(data)==67996 and data[:4]==b'AS01' and data[20] in (4,5,6,7)
    f = io.BytesIO(data)
    header = b'ASL1'+f.read(PREFIX)[4:]
    tables,frames,tail = [],[],bytearray()
    for tiles in TILES:
        tables.append(f.read(32))
        frames.extend(integers(f.read(tiles*6//8),6))
        tail.extend(f.read(12*tiles))
    assert f.tell()==len(data)
    shared = len(set(tables))==1
    lists = tables[0] if shared else b''.join(tables)
    if learned:
        mode = 2
        sizes = lengths(frames)
        book = codes(sizes)
        stream = sizes+packed(book[v] for v in frames)
    else:
        mode = int(not set(frames).issubset(ORTHOGONAL))
        opts,width = (PAIRS,5) if mode else (ORTHOGONAL,2)
        stream = packed((opts.index(v),width) for v in frames)
    return header+bytes([mode+4*shared])+lists+stream+tail


def decode(blob):
    f = io.BytesIO(blob)
    prefix = f.read(PREFIX)
    assert prefix[:4]==b'ASL1'
    mode, = f.read(1)
    assert mode in (0,1,2,4,5,6)
    count = 1 if mode&4 else 8
    tables = [f.read(32) for _ in range(count)]
    mode &= 3
    if mode==2:
        reverse = {code:value for value,code in codes(f.read(28)).items()}
        size = len(blob)-f.tell()-12*sum(TILES)
        assert 0<size<=6912
        buf = int.from_bytes(f.read(size),'little')
        frames = []
        used = 0
        for _ in range(sum(TILES)):
            for width in range(1,28):
                key = (buf&((1<<width)-1),width)
                if key in reverse:
                    frames.append(reverse[key])
                    buf >>= width
                    used += width
                    break
            else:
                raise ValueError('bad prefix')
        assert buf==0 and (used+7)//8==size
    else:
        opts,width = (PAIRS,5) if mode else (ORTHOGONAL,2)
        frames = [opts[i] for i in integers(f.read(sum(TILES)*width//8),width)]
    data = bytearray(b'AS01'+prefix[4:])
    start = 0
    for i,tiles in enumerate(TILES):
        data.extend(tables[i%count])
        data.extend(packed((x,6) for x in frames[start:start+tiles]))
        data.extend(f.read(12*tiles))
        start += tiles
    assert len(data)==67996 and f.tell()==len(blob)
    return bytes(data)


def main():
    rows = []
    with Path('raw/as-training.csv').open() as f:
        for record in csv.DictReader(f):
            if record['step']!='1536':
                continue
            seed,mode = record['seed'],record['mode']
            data = Path(f'private/as/{seed}-{mode}.as01').read_bytes()
            assert sha256(data).hexdigest()==record['sha256']
            plain, huffman = data, data
            if mode in ('even','thales','pairs','learned'):
                plain,huffman = encode(data,False),encode(data,True)
                assert decode(plain)==decode(huffman)==data
            zipped = zlib.compress(data,9)
            xz = lzma.compress(data,preset=6)
            assert zlib.decompress(zipped)==lzma.decompress(xz)==data
            rows.append(dict(seed=seed,mode=mode,bytes=len(data),fixed=len(plain),
                             huffman=len(huffman),zlib9=len(zipped),xz6=len(xz),roundtrip=1))
    assert len(rows)==40
    with Path('raw/as-archive.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('use ordinary Python')
    main()
