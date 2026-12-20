"""Train six-shell models. The 32x pair differs only in the spacing of its shells."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import language as lm
import mixed
import scale_code as sc
from cuboids import Palette

DEST=lm.OUT/"outward"


class Six(Palette):
    def __init__(self,mode):
        self.mode=mode
        self.name=sc.NAMES[mode]
        self.book=np.asarray([sc.shapes(mode,i) for i in range(4)],"u1")
        self.centres=torch.tensor(self.book,dtype=torch.float32)
        self.cost=.5*self.centres.square().sum(2)[:,None,:]

    def calibrate(self,w):
        pass

    def project(self,w):
        # The superclass works in units of 1/64. Here one integer is 1/256.
        return super().project(w*4)/4

    def encode(self,alphabet,q):
        e,w,b,v,c=q
        base=w.copy()
        base[:,192:]=0
        body=mixed.encode(alphabet,(e,base,b,v,c),2)
        labels=np.zeros((lm.H,4,16),np.uint8)
        xyz=w[:,192:].reshape(lm.H,4,16,3)
        for j in range(4):
            lookup={v:i for i,v in enumerate(sc.words(self.mode,j))}
            labels[:,j]=np.array([lookup[tuple(t)] for t in xyz[:,j].reshape(-1,3).tolist()]).reshape(lm.H,16)
        packet=b"TLY1"+bytes([self.mode])+body[5:17529]+labels.tobytes()+body[35961:]
        assert len(packet)==34427
        return packet


def params(packet):
    chars,q,_=mixed.decode(sc.normalized(packet))
    e,w,b,v,c=q
    ids=np.frombuffer(packet,"u1",8192,17529).reshape(lm.H,4,16)
    for j in range(4):
        book=np.array(sc.words(packet[4],j),np.int8)
        w[:,192+48*j:240+48*j]=book[ids[:,j]].reshape(lm.H,48)
    return chars,(e,w,b,v,c),2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus",type=Path,default=lm.SOURCE)
    parser.add_argument("--rebalanced",action="store_true",help="Use more shapes on the outer spheres")
    opts=parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    alphabet,train,test=lm.corpus(opts.corpus)
    all_tokens=np.concatenate((train,test))
    n=len(all_tokens)//10
    DEST.mkdir(exist_ok=True)
    order=[13] if opts.rebalanced else [9,12,11,10]
    report=DEST/("rebalanced.json" if opts.rebalanced else "six.json")
    result=dict(corpus=lm.SHA,geometry={sc.NAMES[m]:sc.check(m) for m in order},
                epochs=lm.EPOCHS,models=[])
    for split,seeds,training,held in (("suffix",lm.RUNS,train,test),
                                     ("prefix",range(1401,1406),all_tokens[n:],all_tokens[:n])):
        for j,seed in enumerate(seeds):
            for i in range(len(order)):
                mode=order[(i+j)%len(order)]
                palette=Six(mode)
                start=time.perf_counter()
                q,history=mixed.fit(training,seed,2,palette)
                elapsed=time.perf_counter()-start
                dense=mixed.expanded(q,2)
                full=lm.encode(alphabet,dense,0)
                data=palette.encode(alphabet,q)
                file=DEST/f"layer-{palette.name}-{seed}.bin"
                file.write_bytes(data)
                assert sc.expand_packet(file.read_bytes())==full
                original,decoded,_=params(data)
                assert original==alphabet and all(x.tobytes()==y.tobytes() for x,y in zip(q,decoded))
                scores=lm.score(held,dense,0)
                ids=np.frombuffer(data,"u1",8192,17529).reshape(lm.H,4,16)
                edges=np.cumsum((0,)+sc.allocation(mode))*8
                counts=[np.histogram(ids[:,k],bins=edges)[0].tolist() for k in range(4)]
                row=dict(name=palette.name,seed=seed,split=split,training_seconds=elapsed,training_bpc=history,
                         bytes=len(data),dense_bytes=len(full),sha256=lm.digest(data),dense_sha256=lm.digest(full),
                         layer_counts=counts,**scores)
                result["models"].append(row)
                report.write_text(json.dumps(result,indent=2)+"\n")
                print(seed,palette.name,round(scores["bpc"],5),counts[-1],flush=True)


if __name__=="__main__":
    main()
