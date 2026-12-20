"""Small 16-character causal MLP. Precompute reversible embedding projections."""
import argparse
import json
import math
from pathlib import Path
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F

from pretrain import THALES, OUT, digest, pack

SOURCE = Path(__file__).resolve().parent / "data" / "shakespeare.txt"
SHA = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
URL = "https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt"
V, C, D, H = 65, 16, 32, 128
RUNS = (801,802,803)
EPOCHS = 5
NAMES = ("dense","thales","cartesian","other","triples","axes3")
# M.T M = 9 I. Its -1 diagonal permits the full signed 7-bit gain range.
FRAME = np.full((3,3),2,np.int16)-3*np.eye(3,dtype=np.int16)
BASES = (None, tuple(int(v) for v in THALES[0]), (4,0), (2,4), FRAME, 2*np.eye(3,dtype=np.int16))
LAYERS = ((16,16,"i1"),(256,127,"i1"),(4096,32767,"<i2"),(128,127,"i1"),(2048,32767,"<i2"))


def corpus(path=SOURCE):
    raw=Path(path).read_bytes()
    if digest(raw)!=SHA:
        raise ValueError(f"Expected {URL} with SHA256 {SHA}")
    cut=int(.9*len(raw))
    alphabet=bytes(sorted(set(raw[:cut])))
    assert len(alphabet)==V
    tokens=np.frombuffer(raw.translate(bytes.maketrans(alphabet,bytes(range(V)))),np.uint8)
    assert tokens.max()<V
    return alphabet,tokens[:cut],tokens[cut:]


def basis(mode):
    if mode>=4:
        return BASES[mode]
    a,b=BASES[mode]
    return np.array([[a,b],[b,-a]],np.int16)


def embeddings(e,mode):
    """Reversible banks, chosen once at training time."""
    k=len(basis(mode))
    z=e.astype(np.int16).reshape(V,-1,k) @ basis(mode)
    assert np.abs(z).max()<=112
    return z.transpose(2,0,1).astype("i1").copy()


def unproject(z,mode):
    r=basis(mode)
    denom=int(r[0]@r[0])
    numerator=z.transpose(1,2,0).astype(np.int16) @ r
    if np.any(numerator%denom) or np.any(np.abs(numerator)>16*denom):
        raise ValueError("Invalid projected embedding")
    return (numerator//denom).reshape(V,-1).astype("i1")


def expanded(q,mode):
    if mode==0:
        return q
    e,w,b,v,c=q
    axes=basis(mode)[np.arange(C)%len(basis(mode))]
    full=w.astype(np.int16).reshape(H,C,-1,1)*axes[None,:,None,:]
    assert full.min()>=-128 and full.max()<=127
    return e,full.reshape(H,-1).astype("i1"),b,v,c


def encode(alphabet,q,mode):
    e,w,b,v,c=q
    prefix=struct.pack("<4s4B",b"TLM1",mode,V,C,e.shape[1])+alphabet
    if mode:
        emb=embeddings(e,mode).tobytes()
        body=pack(w+64,7) if mode>=4 else pack(w+31,6)
    else:
        emb=e.tobytes()
        body=w.tobytes()
    return prefix+emb+body+b.tobytes()+v.tobytes()+c.tobytes()


def decode(blob):
    magic,mode,n,ctx,width=struct.unpack_from("<4s4B",blob)
    if ((magic,n,ctx)!=(b"TLM1",V,C) or mode>=len(BASES) or width not in (32,48)
            or (mode>=4 and width!=48)):
        raise ValueError("Invalid language model header")
    alphabet=blob[8:8+V]
    offset=8+V

    def take(dtype,*shape):
        nonlocal offset
        a=np.frombuffer(blob,dtype,int(np.prod(shape)),offset).reshape(shape)
        offset+=a.nbytes
        return a

    if mode:
        k=len(basis(mode))
        bits_per,offset_code=(7,64) if k==3 else (6,31)
        e=unproject(take("i1",k,V,width//k),mode)
        compact=take("u1",H*C*(width//k)*bits_per//8)
        bits=np.unpackbits(compact,bitorder="little").reshape(-1,bits_per)
        g=(bits@(1<<np.arange(bits_per)))-offset_code
        if k==2 and g.max()>31:
            raise ValueError("Reserved gain code")
        w=g.astype("i1").reshape(H,C*width//k)
    else:
        e=take("i1",V,width)
        w=take("i1",H,C*width)
    q=e,w,take("<i2",H),take("i1",V,H),take("<i2",V)
    if offset!=len(blob) or np.any(np.abs(e.astype(int))>16):
        raise ValueError("Invalid packet")
    return alphabet,q,mode


def feature_table(e,mode):
    if mode==0:
        return e
    r=torch.tensor(basis(mode),dtype=torch.float32)
    k=len(r)
    return (e.reshape(V,-1,k) @ r).permute(2,0,1).reshape(k*V,-1)


def forward(q,idx,mode):
    e,w,b,v,c=q
    t=feature_table(e,mode)
    a=F.embedding(idx,t).flatten(1)
    h=F.linear(a,w,b).clamp(0,6)
    hidden=(h-h.detach())+torch.floor(h.detach()*16+.5)/16
    return F.linear(hidden,v,c)


def fit(tokens,seed,mode,width):
    torch.manual_seed(seed)
    windows=torch.tensor(tokens,dtype=torch.long).unfold(0,C+1,1)
    k=len(basis(mode)) if mode else 1
    offsets=(torch.arange(C)%k)*V if mode else 0
    e=torch.randn(V,width)*.32
    w=torch.randn(H,C*width)/math.sqrt(C*width)
    length=1
    if mode:
        r=torch.tensor(basis(mode),dtype=torch.float32)
        length=float(r[0].norm())
        axes=r[torch.arange(C)%k]
        w=(w.reshape(H,C,width//k,k)*axes[None,:,None,:]).sum(3).reshape(H,-1)/(length**2)
    v=torch.randn(V,H)/math.sqrt(H)
    params=[torch.nn.Parameter(t) for t in (e,w,torch.zeros(H),v,torch.zeros(V))]
    opt=torch.optim.Adam([{"params":[params[0]],"lr":.01},
                          {"params":[params[1]],"lr":.004/length},
                          {"params":params[2:],"lr":.004}])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS)
    rng=np.random.default_rng(seed)
    limits=[(scale,-cap,cap,dt) for scale,cap,dt in LAYERS]
    if mode:
        limits[1]=(256,-64,63,"i1") if k==3 else (256,-31,31,"i1")
    history=[]
    for epoch in range(EPOCHS):
        total=0.
        order=rng.permutation(len(windows))
        for i in range(0,len(order),1024):
            chunk=windows[order[i:i+1024]]
            opt.zero_grad(set_to_none=True)
            quantized=[(t-t.detach())+torch.round(t.detach()*s).clamp(low,high)/s
                       for t,(s,low,high,_) in zip(params,limits)]
            logits=forward(quantized,chunk[:,:C]+offsets,mode)
            loss=F.cross_entropy(logits,chunk[:,C])
            loss.backward()
            opt.step()
            total+=float(loss.detach())*len(chunk)
        history.append(total/len(windows)/math.log(2))
        schedule.step()
        print(seed,NAMES[mode],epoch+1,round(history[-1],4),flush=True)
    q=tuple(torch.round(t.detach()*s).clamp(low,high).numpy().astype(dt)
            for t,(s,low,high,dt) in zip(params,limits))
    return q,history


@torch.no_grad()
def score(test,q,mode):
    windows=torch.tensor(test,dtype=torch.long).unfold(0,C+1,1)
    def floats(params):
        return [torch.tensor(t,dtype=torch.float32)/s for t,(s,_,_) in zip(params,LAYERS)]
    shared=floats(q)
    ordinary=floats(expanded(q,mode))
    offsets=(torch.arange(C)%len(basis(mode)))*V if mode else 0
    count,loss=0,0.
    trace=[]
    for batch in windows.split(2048):
        logits=forward(shared,batch[:,:C]+offsets,mode)
        ref=forward(ordinary,batch[:,:C],0)
        assert logits.numpy().tobytes()==ref.numpy().tobytes()
        assert torch.equal((logits*2048).round(),logits*2048)
        count+=int((logits.argmax(1)==batch[:,C]).sum())
        loss+=float(F.cross_entropy(logits.double(),batch[:,C],reduction="sum"))
        trace.append((logits*2048).int().numpy().tobytes())
    return dict(correct=count,total=len(windows),bpc=loss/len(windows)/math.log(2),
                logits_sha256=digest(b"".join(trace)),checked=len(windows)*V)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--corpus",type=Path,default=SOURCE)
    parser.add_argument("--triples",action="store_true",help="Run matched 48-channel networks")
    opts=parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True)
    alphabet,train,test=corpus(opts.corpus)
    result=dict(source=URL,sha256=SHA,seeds=RUNS,epochs=EPOCHS,train=len(train),test=len(test),
                alphabet=alphabet.decode(),torch=torch.__version__,numpy=np.__version__,models=[])
    width,tag,modes,report=(48,"frame",(0,1,4,5),"frames") if opts.triples else (32,"lm",(0,1,2,3),"language")
    for run,seed in enumerate(RUNS):
        for i in range(len(modes)):
            mode=modes[(i+1+run)%len(modes)]
            name=NAMES[mode]
            start=time.perf_counter()
            q,history=fit(train,seed,mode,width)
            elapsed=time.perf_counter()-start
            src=encode(alphabet,expanded(q,mode),0)
            code=encode(alphabet,q,mode)
            path=OUT/f"{tag}-{name}-{seed}.bin"
            path.write_bytes(code)
            chars,recovered,m=decode(path.read_bytes())
            assert mode==m and chars==alphabet
            assert encode(chars,expanded(recovered,m),0)==src
            assert all(a.tobytes()==b.tobytes() for a,b in zip(q,recovered))
            scores=score(test,recovered,mode)
            result["models"].append(dict(name=name,seed=seed,bytes=len(code),dense_bytes=len(src),
                  training_seconds=elapsed,training_bpc=history,sha256=digest(code),
                  dense_sha256=digest(src),**scores))
            print(name,seed,len(code),len(src),round(elapsed,2),round(scores["bpc"],4),flush=True)
            (OUT/f"{report}.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
