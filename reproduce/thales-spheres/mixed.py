"""Use full channels for recent characters and shared 3D projections for older ones."""
import argparse
import json
import math
from pathlib import Path
import struct
import time
import numpy as np
import torch
import torch.nn.functional as F

import language as lm
from language import H, C, V, OUT, RUNS, EPOCHS, SOURCE, corpus, digest
from pretrain import discrete, pack

D=48
NAMES=("unused","recent2","recent4","axis4")
# Each segment specifies positions, signed bits and a shared power-of-two scale.
# The last segment has 48 channels. The others have 16 triple gains.
SPEC={
    1: ((12,6,2),(2,7,1),(2,7,2)),
    2: ((4,4,8),(8,5,4),(4,6,4)),
    3: ((4,4,8),(8,5,4),(4,6,4)),
}


def segments(mode):
    p=0
    for i,(positions,bits,step) in enumerate(SPEC[mode]):
        length=positions*(D if i==2 else D//3)
        yield slice(p,p+length), bits, step
        p+=length


def cut(mode):
    return C-SPEC[mode][-1][0]


def frame(mode):
    return 5 if mode==3 else 4


def expanded(q,mode):
    e,w,b,v,c=q
    n=cut(mode)
    rows=lm.basis(frame(mode))[np.arange(n)%3]
    partial=w[:,:n*16].astype(np.int16).reshape(H,n,16,1)*rows[None,:,None,:]
    assert partial.max()<=127 and partial.min()>=-128
    return e,np.c_[partial.reshape(H,-1).astype("i1"),w[:,n*16:]],b,v,c


def encode(alphabet,q,mode):
    e,w,b,v,c=q
    blob=struct.pack("<4s4B",b"TMX1",mode,V,C,D)+alphabet+e.tobytes()
    for s,bits,step in segments(mode):
        assert np.all(w[:,s]%step==0)
        blob+=pack(w[:,s].astype(np.int16)//step+(1<<(bits-1)),bits)
    return blob+b.tobytes()+v.tobytes()+c.tobytes()


def decode(blob):
    magic,mode,n,ctx,width=struct.unpack_from("<4s4B",blob)
    if (magic,n,ctx,width)!=(b"TMX1",V,C,D) or mode not in SPEC:
        raise ValueError("Invalid mixed model packet")
    offset=8+V
    def take(dtype,*shape):
        nonlocal offset
        a=np.frombuffer(blob,dtype,int(np.prod(shape)),offset).reshape(shape)
        offset+=a.nbytes
        return a
    e=take("i1",V,D)
    chunks=[]
    for s,bits,step in segments(mode):
        raw=take("u1",H*(s.stop-s.start)*bits//8)
        x=np.unpackbits(raw,bitorder="little").reshape(-1,bits) @ (1<<np.arange(bits))
        chunks.append(((x-(1<<(bits-1)))*step).astype("i1").reshape(H,-1))
    w=np.concatenate(chunks,axis=1)
    q=e,w,take("<i2",H),take("i1",V,H),take("<i2",V)
    if offset!=len(blob) or np.any(np.abs(e.astype(int))>16):
        raise ValueError("Invalid mixed model length or embedding")
    return blob[8:8+V],q,mode


def forward(q,idx,mode):
    e,w,b,v,c=q
    n=cut(mode)
    proj=lm.feature_table(e,frame(mode))
    old=F.embedding(idx[:,:n]+(torch.arange(n)%3)*V,proj).flatten(1)
    recent=F.embedding(idx[:,n:],e).flatten(1)
    h=F.linear(torch.cat([old,recent],dim=1),w,b).clamp(0,6)
    return F.linear((h-h.detach())+torch.floor(h.detach()*16+.5)/16,v,c)


def fit(tokens,seed,mode,palette=None):
    if palette is not None and mode != 2:
        raise ValueError("The four position-specific cuboid books need the 3D recent-four layout")
    torch.manual_seed(seed)
    windows=torch.tensor(tokens,dtype=torch.long).unfold(0,C+1,1)
    e=torch.randn(V,D)*.32
    w=torch.randn(H,C*D)/math.sqrt(C*D)
    n=cut(mode)
    r=torch.tensor(lm.basis(frame(mode)),dtype=torch.float32)
    length=float(r[0].norm())
    old=(w[:,:n*D].reshape(H,n,D//3,3)*r[torch.arange(n)%3][None,:,None,:])
    g=old.sum(3).reshape(H,-1)/(length**2)
    v=torch.randn(V,H)/math.sqrt(H)
    e,g,u,b,v,c=[torch.nn.Parameter(t) for t in (e,g,w[:,n*D:].clone(),torch.zeros(H),v,torch.zeros(V))]
    opt=torch.optim.Adam([{"params":[e],"lr":.01},{"params":[g],"lr":.004/length},
                          {"params":[u,b,v,c],"lr":.004}])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS)
    rng=np.random.default_rng(seed)
    def params():
        weights=torch.cat([g,u],dim=1)
        rounded=torch.empty_like(weights)
        for s,bits,step in segments(mode):
            if palette is not None and s.stop==weights.shape[1]:
                rounded[:,s]=palette.project(u.detach())
                continue
            limit=1<<(bits-1)
            rounded[:,s]=torch.round(weights[:,s].detach()*(256//step)).clamp(-limit,limit-1)*(step/256)
        return (discrete(e,16,16),rounded+(weights-weights.detach()),discrete(b,4096,32767),
                discrete(v,128,127),discrete(c,2048,32767))
    history=[]
    for epoch in range(EPOCHS):
        if palette is not None and epoch < EPOCHS-1:
            palette.calibrate(u.detach().numpy())
        total=0.
        order=rng.permutation(len(windows))
        for i in range(0,len(order),1024):
            chunk=windows[order[i:i+1024]]
            opt.zero_grad(set_to_none=True)
            z=forward(params(),chunk[:,:C],mode)
            loss=F.cross_entropy(z,chunk[:,C])
            loss.backward()
            opt.step()
            total+=float(loss.detach())*len(chunk)
        history.append(total/len(windows)/math.log(2))
        schedule.step()
        print(seed,palette.name if palette is not None else NAMES[mode],epoch+1,round(history[-1],4),flush=True)
    return tuple((t.detach().numpy()*s).astype(dt) for t,(s,_,dt) in zip(params(),lm.LAYERS)),history


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--corpus",type=Path,default=SOURCE)
    opts=parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    alphabet,train,test=corpus(opts.corpus)
    result=dict(source=lm.URL,sha256=lm.SHA,seeds=RUNS,epochs=EPOCHS,models=[])
    for run,seed in enumerate(RUNS):
        for i in range(3):
            mode=(run+i)%3+1
            name=NAMES[mode]
            start=time.perf_counter()
            q,history=fit(train,seed,mode)
            elapsed=time.perf_counter()-start
            src=lm.encode(alphabet,expanded(q,mode),0)
            code=encode(alphabet,q,mode)
            path=OUT/f"mix-{name}-{seed}.bin"
            path.write_bytes(code)
            chars,recovered,m=decode(path.read_bytes())
            assert mode==m and chars==alphabet and len(code)==44667
            assert lm.encode(chars,expanded(recovered,m),0)==src
            assert all(a.tobytes()==b.tobytes() for a,b in zip(q,recovered))
            scores=lm.score(test,expanded(q,mode),0)
            result["models"].append(dict(name=name,seed=seed,bytes=len(code),dense_bytes=len(src),
                  training_seconds=elapsed,training_bpc=history,sha256=digest(code),
                  dense_sha256=digest(src),**scores))
            print(name,seed,len(code),len(src),round(elapsed,2),round(scores["bpc"],4),flush=True)
            (OUT/"mixed.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
