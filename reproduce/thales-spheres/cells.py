"""An exact three-sphere code for already trained signed six-bit triples.

Each corner gets an interval subdivided into the exact triples nearest to it.
Reordering the intervals leaves the probability of each original triple unchanged.
"""
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import struct
import time

import numpy as np

from layers import book
from restore import START, END, gains, expand
from compact import pack
from hashlib import sha256

OUT = Path(__file__).resolve().parent / "results"


def sha(data):
    return sha256(data).hexdigest()


AT=START+14336
N=64**3
L=1<<40
TOTAL=1<<30
HEADER=struct.Struct("<4sB64H")


def geometry():
    index=np.arange(N,dtype=np.int32)
    vectors=((index[:,None]>>np.array([12,6,0],np.int32))&63)-32
    mag=np.frombuffer(book(5),np.uint8).reshape(32,3).astype(np.int32)
    score=2*np.abs(vectors)@mag.T-(mag**2).sum(1)
    labels=((score.argmax(1)<<3) | ((vectors<0)@[4,2,1])).astype(np.uint8)
    order=np.argsort(labels,kind="stable").astype(np.uint32)
    counts=np.bincount(labels,minlength=256)
    offsets=np.r_[0,np.cumsum(counts)].astype(np.uint32)
    assert counts.min()>0 and offsets[-1]==N
    within=np.empty(N,np.int32)
    within[order]=index
    within-=offsets[labels].astype(np.int32)
    assert np.array_equal(order[offsets[labels]+within],index)
    return order,offsets


def frequencies(q):
    # Positive counts preserve all 64 possible values, including ones absent in this model.
    counts=Counter(q)
    target=[counts[i]*1024/len(q) for i in range(64)]
    f=[max(1,int(v)) for v in target]
    while sum(f)<1024:
        f[min(range(64),key=lambda j:f[j]-target[j])]+=1
    while sum(f)>1024:
        f[max((j for j in range(64) if f[j]>1),key=lambda j:f[j]-target[j])]-=1
    return f


def partitions(f,geometry):
    # The direct order uses exactly the same probabilities as the cuboid order.
    order,offsets=geometry
    marginal=np.asarray(f,np.uint32)
    counts=marginal[order>>12]*marginal[(order>>6)&63]*marginal[order&63]
    cdf=np.empty(N+1,np.uint32)
    cdf[0]=0
    np.cumsum(counts,dtype=np.uint32,out=cdf[1:])
    assert cdf[-1]==TOTAL and np.all(cdf[1:]>cdf[:-1])
    return cdf,cdf[offsets]


def encode(data,mode,geometry):
    q=bytes(x+32 for x in gains(data[AT:END],6,1))
    f=frequencies(q)
    order,_=geometry
    cdf,_=partitions(f,geometry)
    ranks=np.empty(N,np.uint32)
    ranks[order]=np.arange(N,dtype=np.uint32)
    state=L
    tail=bytearray()
    for i in range(len(q)-3,-1,-3):
        triple=(q[i]<<12)|(q[i+1]<<6)|q[i+2]
        rank=int(ranks[triple])
        a=int(cdf[rank])
        width=int(cdf[rank+1])-a
        while state>=(L//TOTAL)*256*width:
            tail.append(state&255)
            state>>=8
        state=(state//width)*TOTAL+state%width+a
    return (HEADER.pack(b"TCL1",mode,*f)+data[:AT]+struct.pack("<Q",state)
            +bytes(reversed(tail))+data[END:])


def decode(blob,layouts):
    magic,mode,*f=HEADER.unpack_from(blob)
    if magic!=b"TCL1" or mode not in (0,1) or sum(f)!=1024 or min(f)<1:
        raise ValueError("Invalid cell packet")
    order,offsets=layouts[mode]
    cdf,cells=partitions(f,layouts[mode])
    at=HEADER.size+AT
    state=struct.unpack_from("<Q",blob,at)[0]
    pos=at+8
    stop=len(blob)-8706
    q=bytearray()
    lookup=memoryview(cdf)
    boundaries=cells.tolist()
    for _ in range(8192):
        residue=state%TOTAL
        cell=bisect_right(boundaries,residue)-1
        lo,hi=int(offsets[cell]),int(offsets[cell+1])
        rank=bisect_right(lookup,residue,lo,hi)-1
        triple=int(order[rank])
        q.extend((triple>>12,(triple>>6)&63,triple&63))
        state=(state//TOTAL)*(lookup[rank+1]-lookup[rank])+residue-lookup[rank]
        while state<L:
            if pos>=stop:
                raise ValueError("Truncated cell code")
            state=state*256+blob[pos]
            pos+=1
    if state!=L or pos!=stop:
        raise ValueError("Cell stream ending mismatch")
    return blob[HEADER.size:at]+pack(q,6)+blob[stop:]


def main():
    start=time.perf_counter()
    sphere=geometry()
    elapsed=time.perf_counter()-start
    direct=(np.arange(N,dtype=np.uint32),np.arange(0,N+1,1024,dtype=np.uint32))
    layouts=(direct,sphere)
    sizes=np.diff(sphere[1])
    result=dict(exhaustive=N,corner_count=len(sizes),smallest=int(sizes.min()),largest=int(sizes.max()),
                mean=float(sizes.mean()),max_rank_bits=(int(sizes.max())-1).bit_length(),
                geometry_seconds=elapsed,shared_lookup_bytes=sum(a.nbytes for a in sphere),
                model_cdf_bytes=4*(N+1+257),per_file_overhead=HEADER.size+8,examples=[])
    for seed in [801,802,803,1401,1402,1403,1404,1405]:
        folder=OUT if seed<1000 else OUT/"replication"
        data=(folder/f"mix-recent4-{seed}.bin").read_bytes()
        row=dict(seed=seed,original=len(data),sha256=sha(data))
        for mode,layout in enumerate(layouts):
            packet=encode(data,mode,layout)
            if mode and seed==801:
                path=OUT/"posttrained-cells-801.tcl"
                path.write_bytes(packet)
                packet=path.read_bytes()
            start=time.perf_counter()
            restored=decode(packet,layouts)
            duration=time.perf_counter()-start
            assert restored==data and expand(restored)==expand(data)
            row["spherical" if mode else "direct"]=dict(bytes=len(packet),decode_seconds=duration)
        result["examples"].append(row)
    (OUT/"cells.json").write_text(json.dumps(result,indent=2)+"\n")
    print({k:v for k,v in result.items() if k!="examples"})
    print([(r["seed"],r["direct"]["bytes"],r["spherical"]["bytes"]) for r in result["examples"]])


if __name__=="__main__":
    main()
