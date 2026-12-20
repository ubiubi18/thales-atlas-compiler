"""Compile immutable model plans, check every held-out logit, and time greedy generation."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import random
import subprocess
import tempfile
import time

import numpy as np
import language
import mixed
import sphere_model as net
from language import C,H,V,RUNS,OUT,SOURCE,corpus,digest
from measure import cc,interleave
from pretrain import ROOT

PROMPTS=16
STEPS=128
TRIALS=12
LAYOUTS=(0,4,8)


def build(path):
    subprocess.run([*cc,str(ROOT/"generate.cpp"),"-o",str(path)],check=True)
    lib=ct.CDLL(str(path))
    ptr,num=ct.c_void_p,ct.c_int
    lib.scores.argtypes=[ptr,ct.c_char_p,num,ptr,num,ptr]
    lib.generate.argtypes=[ptr,ct.c_char_p,num,ptr,num,num,ptr]
    lib.scores.restype=lib.generate.restype=ct.c_int
    return lib


def tile(w,groups):
    if not groups:
        return w
    rows,cols=w.shape
    return w.reshape(rows//(groups*4),groups,4,cols//4,4).transpose(0,3,1,2,4).copy()


def cache(e,w,b,hot=None):
    # Every first-layer contribution is a function of one position and one character.
    tokens=e if hot is None else e[hot]
    table=np.einsum("vd,hcd->cvh",tokens.astype("i4"),w.reshape(H,-1,e.shape[1]).astype("i4"))
    centre=(table.max(1)+table.min(1)+1)//2 if hot is None else np.zeros((len(table),H),np.int32)
    reduced=table-centre[:,None,:]
    packed=np.ascontiguousarray(reduced,dtype="<i2")
    high=(reduced-packed.astype("i4"))//65536
    fixes=None
    if np.any(high):
        indexes=np.argwhere(high!=0)
        assert np.max(np.abs(high))<=127 and max(high.shape)<=128
        fixes=np.zeros((len(indexes)+1,4),np.int8)
        fixes[:-1,:3]=indexes
        fixes[:-1,3]=high[tuple(indexes.T)]
        if hot is not None:
            fixes[:-1,1]=hot[indexes[:,1]]
    assert np.array_equal(table,packed+high*65536+centre[:,None,:])
    if hot is not None:
        packed=packed.transpose(1,0,2).copy()
    return packed,b+centre.sum(0,dtype=np.int32),fixes


class Plan:
    def __init__(self,lib,data,kind,groups,hot=None):
        self.lib=lib
        self.kind=kind
        self.groups=groups
        self.hot=hot
        self.compile(data)

    def compile(self,data):
        t0=time.perf_counter_ns()
        is3=data[:4]==b"T3D1"
        module={b"T3D1":net,b"TMX1":mixed,b"TLM1":language}[data[:4]]
        chars,params,mode=module.decode(data)
        e,w,b,v,c=params
        self.variant=b"dense48_shift10" if is3 else f"dense{e.shape[1]}".encode()
        magnitudes=hot_index=table=fixes=None
        if module==mixed and self.kind in ("shared","recent"):
            n=mixed.cut(mode)
            banks=language.embeddings(e,mixed.frame(mode)).ravel()
            if self.kind=="recent":
                self.variant=f"cache{C-n}".encode()
                table,b,fixes=cache(e,w[:,n*16:],b)
                w=w[:,:n*16].copy()
                e=banks
            else:
                self.variant=f"recent{C-n}".encode()
                e=np.r_[banks,e.ravel()]
        elif self.kind in ("shared","partial"):
            if not mode:
                raise ValueError("No tied directions in this checkpoint")
            if is3:
                # Direct 3D codes. No expanded weight array retained in this plan.
                self.variant=b"grid" if mode==2 else b"sphere"
                if self.kind=="partial":
                    assert self.hot is not None and mode!=2
                    self.variant=b"partial"
                    hot_index=np.full(V,-1,np.int8)
                    hot_index[self.hot]=np.arange(len(self.hot))
                    table,b,fixes=cache(e,w,b,self.hot)
                w=np.frombuffer(data,"i1",H*C*16,net.PREFIX+e.size).copy()
                if self.kind=="partial":
                    w=w.reshape(H,C,16).transpose(1,0,2).copy()
                if mode!=2:
                    magnitudes=net.BOOKS[mode][::8].T.copy()
            else:
                # The packet already contains both projected embedding banks.
                self.variant=b"triples48" if mode>=4 else f"paired{e.shape[1]}".encode()
                e=np.frombuffer(data,"i1",e.size,8+V).copy()
        elif mode and not is3:
            e,w,b,v,c=module.expanded(params,mode)
        if self.kind=="table":
            self.variant=b"table10" if is3 else b"table8"
            table,b,fixes=cache(e,w,b)
            e=w=None
        else:
            w=tile(w,self.groups)
        head=np.r_[tile(v[:64],8).ravel(),v[64]]
        self.arrays=[None if a is None else a.copy() for a in
                     (e,w,b.astype("<i4"),head,c.astype("<i4"),table,magnitudes,fixes,hot_index)]
        self.pointers=(ct.c_void_p*9)(*[None if t is None else t.ctypes.data for t in self.arrays])
        self.resident=sum(t.nbytes for t in self.arrays if t is not None)+ct.sizeof(self.pointers)+len(chars)
        return time.perf_counter_ns()-t0

    def check(self,test,sha):
        out=np.empty((len(test)-C,V),np.int32)
        assert test.dtype==np.uint8 and test.flags.c_contiguous and test.max()<V
        if self.lib.scores(self.pointers,self.variant,self.groups,test.ctypes.data,len(out),out.ctypes.data):
            raise ValueError(self.variant)
        if digest(out.tobytes())!=sha:
            raise ValueError(f"{self.kind} {self.groups} differs from training logits")
        return int(out.size)

    def time(self,prompts,out):
        assert prompts.ndim==2 and prompts.shape[1]==C and prompts.flags.c_contiguous
        assert prompts.dtype==out.dtype==np.uint8 and out.flags.c_contiguous
        assert prompts.max()<V and len(prompts)==len(out)
        args=self.pointers,self.variant,self.groups,prompts.ctypes.data,len(prompts),out.shape[1],out.ctypes.data
        start=time.perf_counter_ns()
        if self.lib.generate(*args):
            raise ValueError(self.variant)
        return (time.perf_counter_ns()-start)/out.size

    def replay(self,tokens,z):
        args=self.pointers,self.variant,self.groups,tokens.ctypes.data,len(z),z.ctypes.data
        start=time.perf_counter_ns()
        if self.lib.scores(*args):
            raise ValueError(self.variant)
        return (time.perf_counter_ns()-start)/len(z)


def prompts(tokens,n):
    starts=np.linspace(0,len(tokens)-C,n,dtype=int)
    return np.stack([tokens[i:i+C] for i in starts])


def compare(lib,row,tag,train,test,rng,folder=OUT):
    data=(folder/f"{tag}-{row['name']}-{row['seed']}.bin").read_bytes()
    assert digest(data)==row["sha256"]
    mod={"3d":net,"mix":mixed,"frame":language,"lm":language}[tag]
    chars,params,mode=mod.decode(data)
    expanded=params if tag=="3d" else mod.expanded(params,mode)
    full=(net if tag=="3d" else language).encode(chars,expanded,0)
    assert digest(full)==row["dense_sha256"]
    # Select a dense layout on training prompts before scoring.
    warm=prompts(train,8)
    scratch=np.empty((len(warm),64),np.uint8)
    dense=[Plan(lib,full,"dense",g) for g in LAYOUTS]
    for m in dense:
        m.time(warm,scratch)
    sweep=interleave(dense,lambda m:m.time(warm,scratch),5,rng)
    chosen=dense[int(np.argmin(np.median(sweep,axis=0)))]
    models=[chosen,Plan(lib,data,"table",0)]
    if mode:
        options=[Plan(lib,data,"shared",g) for g in (LAYOUTS if tag!="3d" else (0,))]
        if len(options)>1:
            timings=interleave(options,lambda m:m.time(warm,scratch),5,rng)
            models.append(options[int(np.argmin(np.median(timings,axis=0)))])
        else:
            models.append(options[0])
        if tag=="3d" and mode!=2:
            order=np.argsort(-np.bincount(train,minlength=V),kind="stable")
            models.append(Plan(lib,data,"partial",0,order[:15]))
            assert models[-1].resident<=chosen.resident
        if tag=="mix":
            cached=[Plan(lib,data,"recent",g) for g in LAYOUTS]
            calibration=interleave(cached,lambda m:m.time(warm,scratch),5,rng)
            models.append(cached[int(np.argmin(np.median(calibration,axis=0)))])
            assert models[-1].resident<=chosen.resident
    hold=prompts(test,PROMPTS)
    out=np.empty((len(hold),STEPS),np.uint8)
    reference=None
    for m in models:
        m.check(test,row["logits_sha256"])
        m.time(hold,out)
        if reference is None:
            reference=out.copy()
        else:
            np.testing.assert_array_equal(out,reference)
    prep=interleave(models,lambda m:m.compile(full if m.kind=="dense" else data),9,rng)
    timing=interleave(models,lambda m:m.time(hold,out),TRIALS,rng)
    work=np.empty((4096,V),dtype=np.int32)
    replay=interleave(models,lambda m:m.replay(test,work),TRIALS,rng)
    for m in models:
        m.time(hold,out)
        np.testing.assert_array_equal(out,reference)
    entries=[]
    for j,m in enumerate(models):
        ratio=timing[:,0]/timing[:,j]
        delta=timing[:,0]-timing[:,j]
        faster=float(np.median(delta))
        setup=float(np.median(prep[:,j]-prep[:,0]))
        entries.append(dict(path=m.kind,variant=m.variant.decode(),groups=m.groups,ns_per_character=float(np.median(timing[:,j])),
            replay_speedup=float(np.median(replay[:,0]/replay[:,j])),
            plan_bytes=m.resident,compile_ns=float(np.median(prep[:,j])),
            speedup=float(np.median(ratio)),wins=int(np.sum(ratio>1)),setup_delta_ns=setup,
            saved_per_character_ns=faster,break_even_chars=int(np.ceil(max(0,setup)/faster)) if faster>0 else None))
    print(tag,row["name"],row["seed"],[(e["path"],round(e["ns_per_character"],1),
                           round(e["speedup"],3),e["plan_bytes"]) for e in entries],flush=True)
    return dict(tag=tag,name=row["name"],seed=row["seed"],source_sha256=digest(data),
                checked_logits=row["checked"],generated_sha256=digest(reference.tobytes()),
                generated=int(out.size),paths=entries,ns=timing.tolist(),compile_ns=prep.tolist(),
                replay_ns=replay.tolist(),
                dense_calibration=sweep.tolist())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--corpus",type=Path,default=SOURCE)
    opts=parser.parse_args()
    _,train,test=corpus(opts.corpus)
    rng=random.Random(2437)
    spec=[("frame","frames.json"),("3d","net3d.json"),("3d","shells.json"),("mix","mixed.json")]
    todo=[]
    for tag,report in spec:
        records=json.loads((OUT/report).read_bytes())["models"]
        assert len(records)==len(RUNS)*{"frames.json":4,"net3d.json":3,"shells.json":1,"mixed.json":3}[report]
        for r in records:
            todo.append((tag,r))
    rng.shuffle(todo)
    result=dict(cpu=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
                version=subprocess.check_output(["clang++","--version"],text=True).splitlines()[0],
                flags=cc,steps=STEPS,prompts=PROMPTS,reps=TRIALS,
                kernel_sha256=digest((ROOT/"generate.cpp").read_bytes()),runs=[])
    with tempfile.TemporaryDirectory() as tmp:
        lib=build(Path(tmp)/"generation.dylib")
        for tag,r in todo:
            result["runs"].append(compare(lib,r,tag,train,test,rng))
    (OUT/"inference.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
