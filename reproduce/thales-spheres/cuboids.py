"""One genuine eight-corner cuboid code for every recent triple. Learn shapes on training data."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

import language as lm
import layers
import mixed
from restore import START, expand, unbox

NAMES = ("", "fixed", "integer", "free")
ALL = (np.indices((31,31,31)).reshape(3,-1).T+1).astype(np.int32)
SQUARED = (ALL**2).sum(1)
POOLS = (None, ALL[SQUARED==27**2], ALL[np.rint(np.sqrt(SQUARED))**2==SQUARED], ALL)
assert len(POOLS[1])==39 and len(POOLS[2])==435


def shape_book(samples, pool):
    """Fit 32 centroids, then match the busiest first to distinct allowed shapes."""
    rng = np.random.default_rng(127)
    x = np.ascontiguousarray(samples,dtype=np.float64)
    centres = [x.mean(0)]
    dist = np.full(len(x),np.inf)
    for _ in range(31):
        dist = np.minimum(dist,((x-centres[-1])**2).sum(1))
        centres.append(x[rng.choice(len(x),p=dist/dist.sum())])
    centres = np.stack(centres)
    for _ in range(10):
        labels = (x@centres.T - .5*(centres**2).sum(1)).argmax(1)
        size = np.bincount(labels,minlength=32)
        for k in range(3):
            np.divide(np.bincount(labels,weights=x[:,k],minlength=32),size,
                      out=centres[:,k],where=size>0)
    score = 2*centres@pool.T - (pool**2).sum(1)
    result = np.empty((32,3),np.uint8)
    for i in np.argsort(-size,kind="stable"):
        best = score[i].argmax()
        result[i] = pool[best]
        score[:,best] = -np.inf
    return result


class Palette:
    def __init__(self, mode):
        self.mode = mode
        self.name = NAMES[mode]

    def calibrate(self, w):
        raw = np.abs(w.reshape(lm.H,4,16,3)*64).clip(0,31)
        self.book = np.stack([shape_book(raw[:,j].reshape(-1,3),POOLS[self.mode]) for j in range(4)])
        self.centres = torch.tensor(self.book,dtype=torch.float32)
        self.cost = .5*self.centres.square().sum(2)[:,None,:]

    def project(self,w):
        t = w.reshape(lm.H,4,16,3).transpose(0,1).reshape(4,-1,3)
        score = torch.bmm(t.abs()*64,self.centres.transpose(1,2))
        nearest = (score-self.cost).argmax(2)
        mag = torch.gather(self.centres,1,nearest[:,:,None].expand(-1,-1,3))
        signed = torch.where(t<0,-mag,mag)
        return signed.reshape(4,lm.H,16,3).transpose(0,1).reshape_as(w)/64

    def encode(self,alphabet,q):
        original = mixed.encode(alphabet,q,2)
        recent = q[1][:,192:].reshape(lm.H,4,16,3)
        codes = np.empty((lm.H,4,16),np.uint8)
        for j,book in enumerate(self.book):
            lookup = {tuple(x):i for i,x in enumerate(book.tolist())}
            v = recent[:,j].astype(np.int16)
            shape = np.array([lookup[tuple(x)] for x in (np.abs(v)//4).reshape(-1,3).tolist()])
            codes[:,j] = (shape.reshape(lm.H,16)<<3) | ((v<0)@[4,2,1])
        prefix = self.header()+original[5:START+14336]
        code = prefix+self.stored_shapes()+codes.tobytes()+original[START+32768:]
        assert len(code)==34427+len(self.stored_shapes()) and unbox(code)==original
        radii = [len(set((a.astype(int)**2).sum(1))) for a in self.book]
        return code, radii, [len(np.unique(codes[:,j])) for j in range(4)]

    def header(self):
        return b"TCB1"+bytes([self.mode])

    def stored_shapes(self):
        return self.book.tobytes()


class Layered(Palette):
    """Keep the geometry and bit layout frozen from the first optimization step."""
    def __init__(self, mode):
        super().__init__(3)
        self.layer = mode
        self.name = layers.NAMES[mode]
        self.book = np.frombuffer(layers.book(mode)*4,"u1").reshape(4,-1,3)
        self.centres = torch.tensor(self.book,dtype=torch.float32)
        self.cost = .5*self.centres.square().sum(2)[:,None,:]

    def calibrate(self, w):
        pass

    def header(self):
        return b"TLY1"+bytes([self.layer])

    def stored_shapes(self):
        return b""


def study(folder,seeds,alphabet,train,test,layered,grid=False):
    tag,filename = ("layer","layered.json") if layered else ("cube","cuboids.json")
    report = dict(source=lm.URL,sha256=lm.SHA,seeds=list(seeds),epochs=lm.EPOCHS,
                  train=len(train),test=len(test),models=[])
    order = [5,1,6,2,4,3] if layered else [2,3,1]
    if grid:
        tag,filename,order = "control","grid332.json",[7]
    for run,seed in enumerate(seeds):
        for i in range(len(order)):
            mode = order[(run+i)%len(order)]
            palette = Layered(mode) if layered or grid else Palette(mode)
            start = time.perf_counter()
            q,history = mixed.fit(train,seed,2,palette)
            elapsed = time.perf_counter()-start
            dense = mixed.expanded(q,2)
            full = lm.encode(alphabet,dense,0)
            code,radii,active = palette.encode(alphabet,q)
            file = folder/f"{tag}-{palette.name}-{seed}.bin"
            file.write_bytes(code)
            assert expand(file.read_bytes())==full
            name = palette.name
            scores = lm.score(test,dense,0)
            row = dict(name=name,seed=seed,training_seconds=elapsed,training_bpc=history,
                       sha256=lm.digest(code),dense_sha256=lm.digest(full),radii=radii,
                       active_codes=active,bytes=len(code),dense_bytes=len(full),**scores)
            report["models"].append(row)
            print(name,seed,round(row["bpc"],5),radii,active,flush=True)
            (folder/filename).write_text(json.dumps(report,indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus",type=Path,default=lm.SOURCE)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--layers",action="store_true",help="Fixed nested cuboids instead of learned books")
    group.add_argument("--grid",action="store_true",help="Ordinary 3/3/2-bit Cartesian control")
    opts = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    alphabet,train,test = lm.corpus(opts.corpus)
    lm.OUT.mkdir(exist_ok=True)
    study(lm.OUT,lm.RUNS,alphabet,train,test,opts.layers,opts.grid)
    data = np.frombuffer(opts.corpus.read_bytes().translate(
        bytes.maketrans(alphabet,bytes(range(lm.V)))),np.uint8)
    n = len(data)//10
    assert len(set(data[n:]))==lm.V
    folder = lm.OUT/"replication"
    folder.mkdir(exist_ok=True)
    study(folder,range(1401,1406),alphabet,data[n:],data[:n],opts.layers,opts.grid)


if __name__=="__main__":
    main()
