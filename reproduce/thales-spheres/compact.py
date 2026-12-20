"""Lossless secondary compression for model packets, with four interleaved byte-rANS states."""
from collections import Counter
import json
import lzma
from pathlib import Path
import struct
import time
import zlib

OUT = Path(__file__).resolve().parent / "results"
L, M = 1<<23, 4096
HEAD = struct.Struct("<4sBI")
SIZES = {b"TMX1":44667,b"TLY1":34427,b"TCB1":34811}


def encode_block(raw, alphabet):
    counts = Counter(raw)
    if max(counts)>=alphabet:
        raise ValueError("Symbol outside alphabet")
    # Largest remainders with a floor of one for each observed symbol.
    weights = [counts[i]*M/len(raw) for i in range(alphabet)]
    f = [max(int(w),int(w>0)) for w in weights]
    delta = M-sum(f)
    if delta>0:
        order=sorted(counts,key=lambda i:(f[i]-weights[i],i))
        for i in order[:delta]:
            f[i]+=1
    while sum(f)>M:
        i=max((i for i in counts if f[i]>1),key=lambda j:f[j]-weights[j])
        f[i]-=1
    starts=[]
    header=bytearray()
    position=0
    for v in f:
        starts.append(position)
        position+=v
        if v>=128:
            header.extend((128|(v&127),v>>7))
        else:
            header.append(v)
    assert position==M
    state=[L]*4
    tail=bytearray()
    for i in range(len(raw)-1,-1,-1):
        symbol=raw[i]
        value=state[i%4]
        freq=f[symbol]
        while value>=(L//M)*256*freq:
            tail.append(value&255)
            value>>=8
        state[i%4]=(value//freq)*M+value%freq+starts[symbol]
    return bytes(header)+struct.pack("<4I",*state)+bytes(reversed(tail))


def decode_block(blob,offset,n,alphabet):
    table=[]
    for symbol in range(alphabet):
        f=blob[offset]
        offset+=1
        if f>=128:
            f=(f&127)+128*blob[offset]
            offset+=1
        if len(table)+f>M:
            raise ValueError("Invalid frequencies")
        table.extend([(symbol,f,len(table))]*f)
    if len(table)!=M:
        raise ValueError("Incomplete frequencies")
    state=list(struct.unpack_from("<4I",blob,offset))
    offset+=16
    if not all(L<=v<256*L for v in state):
        raise ValueError("Invalid initial state")
    result=bytearray()
    for i in range(n):
        value=state[i%4]
        symbol,f,start=table[value%M]
        result.append(symbol)
        value=f*(value//M)+value%M-start
        while value<L:
            value=256*value+blob[offset]
            offset+=1
        state[i%4]=value
    if state!=[L]*4:
        raise ValueError("Wrong block ending")
    return bytes(result),offset


def layout(magic):
    # Raw size, symbol width, number of symbols in the coding alphabet.
    return ((3120,8,33),(4096,4,16),(10240,5,32),
            (18432,6,64) if magic==b"TMX1" else (8192,8,256),(8320,8,256))


def unpack(raw,bits):
    if bits==8:
        return raw
    values=bytearray()
    mask=(1<<bits)-1
    for k in range(0,len(raw),bits):
        t=int.from_bytes(raw[k:k+bits],"little")
        values.extend((t>>(i*bits))&mask for i in range(8))
    return bytes(values)


def pack(raw,bits):
    if bits==8:
        return raw
    data=bytearray()
    for i in range(0,len(raw),8):
        t=sum(v<<(bits*k) for k,v in enumerate(raw[i:i+8]))
        data.extend(t.to_bytes(bits,"little"))
    return bytes(data)


def gaps(magic):
    # Uncoded sections before each coded stream. Includes alphabet, book and hidden biases.
    return (73,0,0,384 if magic==b"TCB1" else 0,256)


def encode(data):
    magic=data[:4]
    if len(data)!=SIZES[magic] or (magic==b"TMX1" and data[4] not in (2,3)):
        raise ValueError("Expected a recent-four packet")
    offset=mask=0
    body=bytearray()
    parts=[]
    for i,((n,bits,alphabet),gap) in enumerate(zip(layout(magic),gaps(magic))):
        body.extend(data[offset:offset+gap])
        offset+=gap
        raw=data[offset:offset+n]
        values=unpack(raw,bits)
        if i==0:
            values=bytes((x+16)&255 for x in values)
        coded=encode_block(values,alphabet)
        if len(coded)<n:
            mask |= 1<<i
        else:
            coded=raw
        body.extend(coded)
        parts.append(len(coded))
        offset+=n
    assert len(data)-offset==130
    return HEAD.pack(b"TZ01",mask,zlib.crc32(data))+body+data[offset:],parts


def decode(blob):
    try:
        version,flags,checksum=HEAD.unpack_from(blob)
        magic=blob[HEAD.size:HEAD.size+4]
        if version!=b"TZ01" or flags>31 or magic not in SIZES:
            raise ValueError("Invalid compressed header")
        offset=HEAD.size
        data=bytearray()
        for i,((n,bits,alphabet),gap) in enumerate(zip(layout(magic),gaps(magic))):
            data.extend(blob[offset:offset+gap])
            offset+=gap
            if flags&(1<<i):
                values,offset=decode_block(blob,offset,n*8//bits,alphabet)
                if i==0:
                    values=bytes((x-16)&255 for x in values)
                data.extend(pack(values,bits))
            else:
                data.extend(blob[offset:offset+n])
                offset+=n
        data.extend(blob[offset:])
        if len(data)!=SIZES[magic] or zlib.crc32(data)!=checksum:
            raise ValueError("Incorrect file length or checksum")
        return bytes(data)
    except (IndexError,struct.error) as error:
        raise ValueError("Truncated compressed file") from error


def flat(data):
    # A reversible layout control. The original magic already specifies all field widths.
    return (data[:3193]+unpack(data[3193:7289],4)+unpack(data[7289:17529],5)+data[17529:])


def run(file):
    from hashlib import sha256
    from restore import expand
    packet=file.read_bytes()
    start=time.perf_counter_ns()
    blob,parts=encode(packet)
    elapsed=time.perf_counter_ns()-start
    archive=file.with_suffix(".tz")
    archive.write_bytes(blob)
    assert decode(archive.read_bytes())==packet
    plain=flat(packet)
    full=expand(packet)
    sizes={}
    for name,codec in (("zlib",zlib),("lzma",lzma)):
        for suffix,raw in (("",packet),("_flat",plain),("_dense",full)):
            stream=codec.compress(raw,9) if name=="zlib" else codec.compress(raw)
            assert codec.decompress(stream)==raw
            sizes[name+suffix]=len(stream)
    assert plain[:3193]+pack(plain[3193:11385],4)+pack(plain[11385:27769],5)+plain[27769:]==packet
    return dict(model=file.stem,raw=len(packet),bytes=len(blob),blocks=parts,encode_ns=elapsed,
                source_sha256=sha256(packet).hexdigest(),sha256=sha256(blob).hexdigest(),**sizes)


if __name__=="__main__":
    files=[]
    for folder in (OUT,OUT/"replication",OUT/"outward"):
        for pattern in ("mix-recent4-*","mix-axis4-*","cube-*","layer-*","control-*"):
            files.extend(f for f in folder.glob(pattern+".bin") if f.stem.rsplit("-",1)[1].isdigit())
    rows=[run(f) for f in sorted(files)]
    for name in ("layer-radial3-801","mix-recent4-801"):
        print(next(r for r in rows if r["model"]==name))
    sample=(OUT/"layer-radial3-801.tz").read_bytes()
    for bad in (sample[:8],sample[:-1],sample+b"1",sample[:85]+bytes([sample[85]^1])+sample[86:]):
        try:
            decode(bad)
        except ValueError:
            continue
        raise AssertionError("Corruption accepted")
    (OUT/"compact.json").write_text(json.dumps(rows,indent=2)+"\n")
    print(len(rows),"packets recovered")
