"""Count and time smaller exact lookup tables for frozen three- and six-sphere encodings."""
import ctypes as ct
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import tempfile
import time

import numpy as np

import cells
from layers import FIXED
from restore_cell import make_index,restore
from scale_code import shapes, NAMES

ROOT=Path(__file__).resolve().parent
OUT=cells.OUT
DEST=OUT/"outward"
SCHEMES={0:"direct",1:"radial3",**{i:NAMES[i] for i in (9,12,13)}}


def geometry(mode):
    """Build the table offline. The decoder only receives rows, group starts and 65 counts."""
    ids=np.arange(cells.N,dtype=np.uint32)
    if mode==0:
        return (ids,np.arange(0,cells.N+1,1024,dtype=np.uint32)),ids[:0],b"",b""
    mag=np.array(FIXED[5] if mode==1 else shapes(mode,0),dtype=np.int32)
    if mode==1:
        mag*=4
    # The frozen model has coordinates -32..31 in units of four.
    grid=np.indices((33,33,33),dtype=np.int32).reshape(3,-1).T
    nearest=(8*grid@mag.T-(mag**2).sum(1)).argmax(1).reshape(33,33,33)
    points=((ids[:,None]>>np.array([12,6,0],np.uint32))&63).astype(np.int32)-32
    labels=((nearest[tuple(np.abs(points).T)]<<3)|((points<0)@[4,2,1])).astype(np.uint8)
    order=np.argsort(labels,kind="stable").astype(np.uint32)
    offsets=np.r_[0,np.cumsum(np.bincount(labels,minlength=256))].astype(np.uint32)
    if mode==1:
        for x,y in zip((order,offsets),cells.geometry()):
            assert np.array_equal(x,y)
    # Along a fixed row the nearest-shape test is an intersection of linear
    # inequalities. Check that the selected z coordinates really are contiguous.
    rows=bytearray()
    slices={}
    for shape in range(32):
        for x in range(33):
            y,z=np.where(nearest[x]==shape)
            if not len(y):
                continue
            start=len(rows)//3
            for v in np.unique(y):
                line=z[y==v]
                assert len(line)==line[-1]-line[0]+1
                rows.extend((v,line[0],line[-1]))
            slices[shape,x]=start,len(rows)//3-start
    # One descriptor per non-empty signed x group. Y and Z reuse mirrored rows.
    key=labels[order].astype(np.uint32)*64+(order>>12)
    where=np.r_[0,1+np.flatnonzero(np.diff(key))]
    stage=[]
    for group in key[where].tolist():
        label,x=divmod(group,64)
        offset,n=slices[label>>3,abs(x-32)]
        assert offset<65536 and 0<n<=33
        flags=x|((label&2)<<5)|((label&1)<<7)
        stage.append(offset|(n<<16)|(flags<<24))
    return (order,offsets),where,np.array(stage,dtype="<u4"),bytes(rows)


def build(folder):
    lib=Path(folder)/"rows.dylib"
    subprocess.run(["clang++","-std=c++17","-O3","-mcpu=native","-Wall","-Wextra","-Werror",
                    "-dynamiclib",str(ROOT/"cell_rows.cpp"),"-o",str(lib)],check=True)
    lib=ct.CDLL(str(lib))
    ptr,size=ct.c_void_p,ct.c_size_t
    common=[ptr,size,ptr,ptr]
    lib.audit_rows.argtypes=common+[ptr,ptr]
    lib.audit_rows.restype=ct.c_int
    lib.restore_rows.argtypes=common+[ptr,size,ptr]
    lib.restore_rows.restype=ct.c_bool
    return lib


def prepare(lib,source,mode,lookup,seed):
    layout,where,descriptors,rows=lookup
    packet=cells.encode(source,mode,layout)
    magic,scheme,*frequency=cells.HEADER.unpack_from(packet)
    assert magic==b"TCL1" and scheme==mode and min(frequency)>0 and sum(frequency)==1024
    marginal=np.r_[0,np.cumsum(frequency)].astype("<u2").tobytes()
    cdf,_=cells.partitions(frequency,layout)
    groups=np.column_stack((cdf[where],descriptors)).astype("<u4").tobytes() if mode else b""
    if seed==801 and mode:
        if mode==1:
            path=OUT/"posttrained-cells-801.tcl"
        else:
            path=DEST/f"posttrained-{SCHEMES[mode]}-801.tcl"
            path.write_bytes(packet)
        assert path.read_bytes()==packet
        index=path.with_suffix(".tcr")
        index.write_bytes(make_index(packet,groups,rows,source))
        assert restore(path.read_bytes(),index.read_bytes())==source
        try:
            restore(packet[:-1],index.read_bytes())
        except ValueError:
            pass
        else:
            raise AssertionError("Truncated packet accepted")
    # Check every cumulative range, even if a particular model never used it.
    args=(groups,len(where),rows,marginal)
    error=lib.audit_rows(*args,cdf.ctypes.data,layout[0].ctypes.data)
    assert error==-1,(seed,mode,error)
    start=cells.HEADER.size+cells.AT
    payload=packet[start:-8706]
    out=ct.create_string_buffer(18432)
    def decode():
        return lib.restore_rows(*args,payload,len(payload),out)
    assert decode()
    restored=packet[cells.HEADER.size:start]+out.raw+packet[-8706:]
    assert restored==source
    result=dict(name=SCHEMES[mode],seed=seed,packet_bytes=len(packet),row_bytes=len(rows),
                group_bytes=len(groups),marginal_bytes=len(marginal),lookup_bytes=len(rows)+len(groups)+len(marginal),
                packet_sha256=cells.sha(packet),restored_sha256=cells.sha(restored),triple_intervals=cells.N)
    if mode:
        size=np.diff(layout[1])
        result.update(nonempty_cells=int((size>0).sum()),largest_cell=int(size.max()),
                      min_active_cell=int(size[size>0].min()),groups=len(where))
        if seed==801:
            result.update(index_bytes=index.stat().st_size,index_sha256=cells.sha(index.read_bytes()))
    return decode,result


def main():
    DEST.mkdir(exist_ok=True)
    rng=random.Random(75)
    layouts={i:geometry(i) for i in SCHEMES}
    results=[]
    with tempfile.TemporaryDirectory() as work:
        lib=build(work)
        for seed in [801,802,803,1401,1402,1403,1404,1405]:
            folder=OUT if seed<1000 else OUT/"replication"
            source=(folder/f"mix-recent4-{seed}.bin").read_bytes()
            jobs=[prepare(lib,source,m,layouts[m],seed) for m in SCHEMES]
            for _,row in jobs:
                row["samples_ns"]=[]
            for _ in range(21):
                rng.shuffle(jobs)
                for decode,row in jobs:
                    t=time.perf_counter_ns()
                    ok=decode()
                    elapsed=time.perf_counter_ns()-t
                    assert ok
                    row["samples_ns"].append(elapsed)
            for _,row in jobs:
                row["median_ms"]=median(row["samples_ns"])/1e6
                row["delta_bytes"]=row["packet_bytes"]-len(source)
                results.append(row)
    report=dict(corpus="Frozen mix-recent4 models",modes=SCHEMES,results=results)
    (OUT/"cell-rows.json").write_text(json.dumps(report,indent=2)+"\n")
    for name in SCHEMES.values():
        rows=[r for r in results if r["name"]==name]
        print(name,rows[0]["lookup_bytes"],round(median(r["median_ms"] for r in rows),4),
              rows[0].get("nonempty_cells"),[r["packet_bytes"] for r in rows])


if __name__=="__main__":
    main()
