"""An SSD-backed version of the exact 262144-entry correction decoder for model 801."""
import ctypes as ct
import fcntl
import json
import mmap
import os
from pathlib import Path
import plistlib
import statistics
import subprocess
import tempfile
import time

import numpy as np
from cells import AT, HEADER, N, OUT, geometry, partitions, sha
from restore import expand

PAGE=16384
TOTAL_BYTES=N*8
PAGES=TOTAL_BYTES//PAGE
ROOT=Path(__file__).resolve().parent
TABLE=OUT/"posttrained-cells-801.lookup"
INDEX=TABLE.with_suffix(".pages")
PACKET=OUT/"posttrained-cells-801.tcl"


def store_table(path,data):
    with path.open("wb",buffering=0) as stream,mmap.mmap(-1,TOTAL_BYTES) as aligned:
        aligned[:]=data
        fcntl.fcntl(stream,getattr(fcntl,"F_NOCACHE",48),1)
        if stream.write(aligned)!=TOTAL_BYTES:
            raise OSError("Short table write")
        os.fsync(stream.fileno())


def prepare(packet):
    magic,mode,*f=HEADER.unpack_from(packet)
    if magic!=b"TCL1" or mode!=1:
        raise ValueError("This lookup is specific to the three-sphere cell code")
    sphere=geometry()
    cdf,_=partitions(f,sphere)
    entries=np.column_stack((cdf[:-1],sphere[0])).astype("<u4")
    # A normal buffered write leaves all 128 pages resident on the test Mac.
    # Use aligned, uncached writes for this file only and measure residency below.
    store_table(TABLE,entries.tobytes())
    INDEX.write_bytes(cdf[::PAGE//8].astype("<u4").tobytes())
    assert TABLE.stat().st_size==TOTAL_BYTES and INDEX.stat().st_size==(PAGES+1)*4
    return entries.tobytes()


def compile_reader(path):
    subprocess.run(["clang++","-std=c++17","-O3","-mcpu=native","-Wall","-Wextra","-Werror",
                    "-dynamiclib",str(ROOT/"lookup.cpp"),"-o",str(path)],check=True)
    lib=ct.CDLL(str(path))
    ptr=ct.c_void_p
    lib.decode_cells.argtypes=[ct.c_char_p,ct.c_size_t,ct.c_char_p,ptr,ct.c_int,ptr,ptr]
    lib.decode_cells.restype=ct.c_int
    lib.resident.argtypes=[ptr]
    lib.resident.restype=ct.c_int
    return lib


def experiment(lib,packet,raw):
    original=(OUT/"mix-recent4-801.bin").read_bytes()
    assert len(original)==44667 and len(packet)==44150
    start=HEADER.size+AT
    payload=packet[start:-8706]
    index=INDEX.read_bytes()
    out=ct.create_string_buffer(18432)
    hits=(ct.c_uint32*PAGES)()
    timings={}
    result=dict(page_bytes=PAGE,lookup_bytes=TOTAL_BYTES,directory_bytes=len(index),
                payload_bytes=len(packet),input_sha256=sha(original),results=timings)
    def resident(file):
        with mmap.mmap(file.fileno(),0,access=mmap.ACCESS_COPY) as mapping:
            return lib.resident(ct.addressof(ct.c_char.from_buffer(mapping)))
    def trial(name,buf=None,fd=-1):
        for i in range(PAGES):
            hits[i]=0
        t=time.perf_counter_ns()
        reads=lib.decode_cells(payload,len(payload),index,buf,fd,out,hits)
        elapsed=time.perf_counter_ns()-t
        if reads<0:
            raise OSError(f"{name} decoder failed, code {reads}")
        restored=packet[HEADER.size:start]+out.raw+packet[-8706:]
        assert restored==original and sum(hits)==8192
        record=timings.setdefault(name,dict(used_pages=sum(x>0 for x in hits),
                  triple_lookups=8192,block_reads=reads,samples_ns=[]))
        record["samples_ns"].append(elapsed)
        return restored
    # Give each timed path a fresh file. Earlier reads can leave pages resident
    # even with F_NOCACHE. Never evict unrelated files or flush system caches.
    reads=[]
    result["page_checks"]=[]
    with tempfile.TemporaryDirectory(dir=OUT) as scratch:
        for i in range(5):
            for name in ("one_block_nocache","sequential_then_ram","first_mapping"):
                path=Path(scratch)/f"{name}-{i}"
                store_table(path,raw)
                with path.open("rb") as file:
                    before=resident(file)
                    if name=="first_mapping":
                        with mmap.mmap(file.fileno(),0,access=mmap.ACCESS_COPY) as mapping:
                            ptr=ct.addressof(ct.c_char.from_buffer(mapping))
                            trial(name,ptr)
                    else:
                        fcntl.fcntl(file,getattr(fcntl,"F_RDAHEAD",45),0)
                        fcntl.fcntl(file,getattr(fcntl,"F_NOCACHE",48),1)
                        if name=="one_block_nocache":
                            trial(name,fd=file.fileno())
                        else:
                            t=time.perf_counter_ns()
                            data=os.pread(file.fileno(),TOTAL_BYTES,0)
                            reads.append(time.perf_counter_ns()-t)
                            assert data==raw
                            trial(name,ct.c_char_p(data))
                    result["page_checks"].append([name,before,resident(file)])
    result["sequential_read_ns"]=reads
    result["sequential_plus_decode_ns"]=[a+b for a,b in zip(reads,timings["sequential_then_ram"]["samples_ns"])]
    with TABLE.open("rb") as file:
        t=time.perf_counter_ns()
        with mmap.mmap(file.fileno(),0,access=mmap.ACCESS_COPY) as mapping:
            ptr=ct.addressof(ct.c_char.from_buffer(mapping))
            result["map_creation_ns"]=time.perf_counter_ns()-t
            result["pages_before"]=lib.resident(ptr)
            trial("initial_persisted_mapping",ptr)
            result["pages_after"]=lib.resident(ptr)
            ram=ct.c_char_p(data)
            for i in range(21):
                order=[("mapped",ptr),("ram",ram)]
                for name,buf in (order if i%2 else reversed(order)):
                    recovered=trial(name,buf)
    result["expanded_sha256"]=sha(expand(recovered))
    for record in timings.values():
        record["median_ms"]=statistics.median(record["samples_ns"])/1e6
    return result


if __name__=="__main__":
    if os.uname().sysname!="Darwin" or mmap.PAGESIZE!=PAGE:
        raise RuntimeError("The uncached file test uses the local 16 KiB macOS page size")
    packet=PACKET.read_bytes()
    raw=prepare(packet)
    with tempfile.TemporaryDirectory() as work:
        lib=compile_reader(Path(work)/"lookup.dylib")
        details=experiment(lib,packet,raw)
    disk=plistlib.loads(subprocess.check_output(["diskutil","info","-plist","/System/Volumes/Data"]))
    details["volume"]={key:disk.get(key) for key in ("FilesystemName","Internal","SolidState")}
    details["table_sha256"]=sha(TABLE.read_bytes())
    (OUT/"ssd.json").write_text(json.dumps(details,indent=2)+"\n")
    for mode,row in details["results"].items():
        print(mode,round(row["median_ms"],3),row["used_pages"],row["block_reads"])
    print("mapped pages before and after",details["pages_before"],details["pages_after"])
    print("read and decode",round(statistics.median(details["sequential_plus_decode_ns"])/1e6,3))
    print("pages per run",[(a,b) for _,a,b in details["page_checks"]])
