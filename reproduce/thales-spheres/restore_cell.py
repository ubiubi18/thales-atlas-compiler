"""Restore a frozen 44,667-byte model using the small on-disk Thales lookup."""
import argparse
from bisect import bisect_right
from hashlib import sha256
from itertools import accumulate
from pathlib import Path
import struct
import zlib

from restore import expand

PACKET=struct.Struct("<4sB64H")
INDEX=struct.Struct("<4sII32s")
GROUP=struct.Struct("<IHBB")
START=PACKET.size+17529
END=8706


def make_index(packet,groups,rows,original):
    body=groups+rows
    check=zlib.crc32(body,zlib.crc32(packet))
    return INDEX.pack(b"ROW1",len(groups)//GROUP.size,check,sha256(original).digest())+body


def restore(packet,table):
    if len(table)<INDEX.size or len(packet)<START+8+END:
        raise ValueError("Incomplete model or index")
    magic,count,check,digest=INDEX.unpack_from(table)
    body=memoryview(table)[INDEX.size:]
    if magic!=b"ROW1" or not 1<=count<=8192 or zlib.crc32(body,zlib.crc32(packet))!=check:
        raise ValueError("The lookup and packet must be a matching intact pair")
    signature,mode,*freq=PACKET.unpack_from(packet)
    if signature!=b"TCL1" or mode not in (1,9,12,13) or min(freq)<1 or sum(freq)!=1024:
        raise ValueError("Invalid frequencies or model type")
    cdf=list(accumulate(freq,initial=0))
    rows=body[count*GROUP.size:]

    def find(r):
        lo,hi=0,count
        while lo+1<hi:
            mid=(lo+hi)//2
            if GROUP.unpack_from(body,mid*GROUP.size)[0]<=r:
                lo=mid
            else:
                hi=mid
        a,offset,n,flags=GROUP.unpack_from(body,lo*GROUP.size)
        x=flags&63
        indices=range(offset,offset+n)
        for k in reversed(indices) if flags&64 else indices:
            v,low,high=rows[3*k:3*k+3]
            y=32-v if flags&64 else 32+v
            if y>=64 or y<0 or (flags&64 and v==0):
                continue
            left,right=(32-high,min(32,33-low)) if flags&128 else (32+low,min(64,33+high))
            if left>=right:
                continue
            xy=freq[x]*freq[y]
            b=a+xy*(cdf[right]-cdf[left])
            if a<=r<b:
                z=bisect_right(cdf,(r-a)//xy+cdf[left])-1
                return a+xy*(cdf[z]-cdf[left]),xy*freq[z],x|(y<<6)|(z<<12)
            a=b
        raise ValueError("Invalid interval")

    state=struct.unpack_from("<Q",packet,START)[0]
    pos=START+8
    packed=bytearray()
    buffer=bits=0
    for _ in range(8192):
        residue=state&((1<<30)-1)
        a,width,xyz=find(residue)
        state=(state>>30)*width+residue-a
        while state<1<<40:
            if pos>=len(packet)-END:
                raise ValueError("Truncated code")
            state=state*256+packet[pos]
            pos+=1
        buffer|=xyz<<bits
        bits+=18
        while bits>=8:
            packed.append(buffer&255)
            buffer>>=8
            bits-=8
    raw=packet[PACKET.size:START]+packed+packet[-END:]
    if pos!=len(packet)-END or state!=1<<40 or sha256(raw).digest()!=digest:
        raise ValueError("Incorrect reconstruction")
    return raw


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--out",type=Path,help="Create this new packed model file")
    args=parser.parse_args()
    try:
        data=args.checkpoint.read_bytes()
        index=args.checkpoint.with_suffix(".tcr").read_bytes()
        restored=restore(data,index)
        full=expand(restored)
        if args.out:
            with args.out.open("xb") as f:
                f.write(restored)
    except (OSError,ValueError,struct.error,IndexError) as err:
        parser.error(str(err))
    print(f"{len(data)} packet bytes + {len(index)} lookup bytes -> {len(restored)} bytes")
    print("Packed SHA-256",sha256(restored).hexdigest())
    print("Expanded SHA-256",sha256(full).hexdigest())
