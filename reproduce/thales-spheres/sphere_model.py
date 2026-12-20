"""Learn one byte per three coefficients, with no post-training weight rounding."""
import argparse
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F

import sphere
from language import V,C,H,EPOCHS,RUNS,OUT,SOURCE,SHA,URL,corpus,digest
from pretrain import discrete

D=48
NAMES=("dense","sphere","grid","shells")
PREFIX=8+V
SCALES=(16,1024,16384,128,2048)
CAPS=(16,127,32767,127,32767)
BOOK=np.array(sphere.CODEBOOK,dtype=np.int8)
GRID=np.array([[(i>>5)*32-112, ((i>>2)&7)*32-112, (i&3)*64-96] for i in range(256)],dtype=np.int8)
SHELLS=np.concatenate([np.array(sphere.alphabet(31),np.int8)*i for i in range(1,5)])
assert np.unique(SHELLS,axis=0).shape==(256,3)
BOOKS=(None,BOOK,GRID,SHELLS)
TABLES=tuple(torch.tensor(t,dtype=torch.float32) if t is not None else None for t in BOOKS)
SHELL_COST=TABLES[3][::8].square().sum(1)/2048


@torch.no_grad()
def choose(w,mode):
    q=w.reshape(-1,3)
    if mode in (1,3):
        # The signs align independently. Only variable radii need the norm term.
        score=q.abs() @ TABLES[mode][::8].T
        if mode==3:
            score-=SHELL_COST
        box=score.argmax(1)
        neg=(q<0).long()
        return (box<<3) | (neg[:,0]<<2) | (neg[:,1]<<1) | neg[:,2]
    first=(q[:,:2]*(1024/32)+3.5).round().clamp(0,7).long()
    third=(q[:,2]*(1024/64)+1.5).round().clamp(0,3).long()
    return (first[:,0]<<5) | (first[:,1]<<2) | third


def quantize(params,mode):
    e,w,b,v,c=[discrete(t,s,m) for t,s,m in zip(params,SCALES,CAPS)]
    if mode:
        codes=choose(params[1],mode)
        w=TABLES[mode].index_select(0,codes).reshape(H,C*D)/1024 + (params[1]-params[1].detach())
    return e,w,b,v,c


def forward(q,idx):
    e,w,b,v,c=q
    h=F.linear(F.embedding(idx,e).flatten(1),w,b).clamp(0,6)
    z=(h-h.detach())+torch.floor(h.detach()*16+.5)/16
    return F.linear(z,v,c)


def fit(tokens,seed,mode):
    torch.manual_seed(seed)
    windows=torch.tensor(tokens,dtype=torch.long).unfold(0,C+1,1)
    rng=np.random.default_rng(seed)
    params=[torch.nn.Parameter(x) for x in (
        torch.randn(V,D)*.32, torch.randn(H,C*D)/math.sqrt(C*D), torch.zeros(H),
        torch.randn(V,H)/math.sqrt(H), torch.zeros(V))]
    opt=torch.optim.Adam([{"params":[params[0]],"lr":.01},{"params":[params[1]],"lr":.002},
                          {"params":params[2:],"lr":.004}])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS)
    history=[]
    for epoch in range(EPOCHS):
        total=0.
        order=rng.permutation(len(windows))
        for i in range(0,len(order),1024):
            chunk=windows[order[i:i+1024]]
            opt.zero_grad(set_to_none=True)
            logits=forward(quantize(params,mode),chunk[:,:C])
            loss=F.cross_entropy(logits,chunk[:,C])
            loss.backward()
            opt.step()
            total+=float(loss.detach())*len(chunk)
        history.append(total/len(windows)/math.log(2))
        schedule.step()
        print(seed,NAMES[mode],epoch+1,round(history[-1],4),flush=True)
    return tuple((t.detach().numpy()*s).astype(dt) for t,s,dt in
                 zip(quantize(params,mode),SCALES,("i1","i1","<i2","i1","<i2"))),history


def encode(chars,q,mode):
    e,w,b,v,c=q
    prefix=struct.pack("<4s4B",b"T3D1",mode,V,C,D)+chars
    if mode==1:
        weights=sphere.encode(w.reshape(-1,3).tolist())
    elif mode==3:
        reverse={tuple(p):i for i,p in enumerate(SHELLS.tolist())}
        weights=bytes(reverse[tuple(v)] for v in w.reshape(-1,3).tolist())
    elif mode==2:
        t=w.reshape(-1,3).astype(np.int16)
        index=(((t[:,0]+112)//32)*32+((t[:,1]+112)//32)*4+(t[:,2]+96)//64).astype(np.uint8)
        if not np.array_equal(GRID[index],t):
            raise ValueError("Lossy conversion refused")
        weights=index.tobytes()
    else:
        weights=w.tobytes()
    return prefix+e.tobytes()+weights+b.tobytes()+v.tobytes()+c.tobytes()


def decode(blob):
    magic,mode,n,ctx,width=struct.unpack_from("<4s4B",blob)
    if (magic,n,ctx,width)!=(b"T3D1",V,C,D) or mode>=len(NAMES):
        raise ValueError("Bad network header")
    at=PREFIX
    def take(dtype,*shape):
        nonlocal at
        a=np.frombuffer(blob,dtype,int(np.prod(shape)),at).reshape(shape)
        at+=a.nbytes
        return a
    e=take("i1",V,D)
    if mode:
        index=take("u1",H,C*D//3)
        w=BOOKS[mode][index].reshape(H,C*D)
    else:
        w=take("i1",H,C*D)
    q=e,w,take("<i2",H),take("i1",V,H),take("<i2",V)
    if at!=len(blob) or np.any(np.abs(e.astype(int))>16):
        raise ValueError("Invalid packet")
    return blob[8:PREFIX],q,mode


@torch.no_grad()
def score(test,q):
    chunks=torch.tensor(test,dtype=torch.long).unfold(0,C+1,1)
    weights=[torch.tensor(p,dtype=torch.float32)/s for p,s in zip(q,SCALES)]
    loss,correct,trace=0.,0,[]
    for chunk in chunks.split(2048):
        z=forward(weights,chunk[:,:C])
        assert torch.equal((z*2048).round(),z*2048)
        correct+=int((z.argmax(1)==chunk[:,C]).sum())
        loss+=float(F.cross_entropy(z.double(),chunk[:,C],reduction="sum"))
        trace.append((z*2048).int().numpy().tobytes())
    return dict(correct=correct,total=len(chunks),bpc=loss/len(chunks)/math.log(2),
                logits_sha256=digest(b"".join(trace)),checked=len(chunks)*V)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--corpus",type=Path,default=SOURCE)
    parser.add_argument("--shells",action="store_true",help="Run the independent four-radius follow-up")
    opts=parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    alphabet,train,test=corpus(opts.corpus)
    result=dict(source=URL,sha256=SHA,seeds=RUNS,epochs=EPOCHS,train=len(train),test=len(test),
                alphabet=alphabet.decode(),torch=torch.__version__,numpy=np.__version__,models=[])
    report=OUT/("shells.json" if opts.shells else "net3d.json")
    for run,seed in enumerate(RUNS):
        for mode in ([3] if opts.shells else [(i+1+run)%3 for i in range(3)]):
            name=NAMES[mode]
            start=time.perf_counter()
            q,history=fit(train,seed,mode)
            elapsed=time.perf_counter()-start
            src=encode(alphabet,q,0)
            code=encode(alphabet,q,mode)
            path=OUT/f"3d-{name}-{seed}.bin"
            path.write_bytes(code)
            chars,recovered,m=decode(path.read_bytes())
            assert mode==m and chars==alphabet
            assert encode(chars,recovered,0)==src
            assert all(a.tobytes()==b.tobytes() for a,b in zip(q,recovered))
            scores=score(test,q)
            hits=sum(tuple(x) in sphere.REVERSE for x in q[1].reshape(-1,3).tolist())
            result["models"].append(dict(name=name,seed=seed,bytes=len(code),dense_bytes=len(src),
                  training_seconds=elapsed,training_bpc=history,sha256=digest(code),
                  dense_sha256=digest(src),exact_sphere_triples=hits,**scores))
            print(name,seed,len(code),len(src),round(elapsed,2),round(scores["bpc"],4),flush=True)
            report.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
