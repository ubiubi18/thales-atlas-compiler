"""Controlled follow-up. Enlarge the last two positions by 5/4 with the same three rays and bits."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import cuboids
import language as lm
import mixed
from restore import START, expand

DEST = lm.OUT/"outward"
NEAR = slice(-96,None)


class Outward(cuboids.Layered):
    def __init__(self):
        super().__init__(5)
        self.name = "outward"
        self.scale = torch.ones(1,192)
        self.scale[:,NEAR] = 1.25

    def project(self,w):
        return super().project(w/self.scale)*self.scale

    def encode(self,alphabet,q):
        e,w,b,v,c=q
        base=w.copy()
        assert np.all(w[:,NEAR]%5==0)
        base[:,NEAR]=(w[:,NEAR]//5)*4
        packet,radii,active=super().encode(alphabet,(e,base,b,v,c))
        return packet[:4]+bytes([8])+packet[5:],radii,active


def restore_base(packet):
    if packet[:5]!=b"TLY1\x08":
        raise ValueError("Expected outward packet")
    return packet[:4]+bytes([5])+packet[5:]


def independent_expansion(packet):
    # This first implementation leaves the previous codec and its evidence untouched.
    dense=bytearray(expand(restore_base(packet)))
    w=np.frombuffer(dense,"i1",lm.H*lm.C*48,START).reshape(lm.H,-1)
    w[:,NEAR]=(w[:,NEAR]//4)*5
    return bytes(dense)


def occupied(data):
    ids=np.frombuffer(data,"u1",8192,START+14336).reshape(128,4,16)
    return [[int(np.count_nonzero(ids[:,j]//80==k)) for k in (0,1)] +
            [int(np.count_nonzero(ids[:,j]>=160))] for j in range(4)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus",type=Path,default=lm.SOURCE)
    opts=parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    alphabet,train,test=lm.corpus(opts.corpus)
    all_tokens=np.concatenate((train,test))
    n=len(all_tokens)//10
    DEST.mkdir(exist_ok=True)
    results=dict(corpus=lm.SHA,step=[4,4,5,5],epochs=lm.EPOCHS,models=[])
    for split,folder,training,held in (("suffix",lm.OUT,train,test),
            ("prefix",lm.OUT/"replication",all_tokens[n:],all_tokens[:n])):
        previous=json.loads((folder/"layered.json").read_bytes())["models"]
        for ref in sorted((r for r in previous if r["name"]=="radial3"),key=lambda r:r["seed"]):
            seed=ref["seed"]
            baseline=(folder/f"layer-radial3-{seed}.bin").read_bytes()
            assert lm.digest(baseline)==ref["sha256"]
            book=Outward()
            begin=time.perf_counter()
            q,history=mixed.fit(training,seed,2,book)
            elapsed=time.perf_counter()-begin
            full=mixed.expanded(q,2)
            dense=lm.encode(alphabet,full,0)
            packet,radii,active=book.encode(alphabet,q)
            file=DEST/f"layer-outward-{seed}.bin"
            file.write_bytes(packet)
            assert len(packet)==len(baseline) and independent_expansion(file.read_bytes())==dense
            scores=lm.score(held,full,0)
            result=dict(name="outward",seed=seed,split=split,training_seconds=elapsed,training_bpc=history,
                        bytes=len(packet),dense_bytes=len(dense),sha256=lm.digest(packet),
                        dense_sha256=lm.digest(dense),baseline_bpc=ref["bpc"],active_codes=active,
                        original_layer_counts=occupied(baseline),layer_counts=occupied(packet),**scores)
            results["models"].append(result)
            (DEST/"training.json").write_text(json.dumps(results,indent=2)+"\n")
            print("paired",seed,round(ref["bpc"],5),round(scores["bpc"],5),flush=True)


if __name__=="__main__":
    main()
