"""Fresh initializations with frozen choices. Train on the suffix and evaluate the prefix."""
import argparse
import json
from pathlib import Path
import random
import tempfile
import time

import torch

import generate
import language as lm
import mixed

SEEDS=range(1401,1406)
ARMS=(("frame",0),("frame",4),("mix",2),("mix",3))
DEST=lm.OUT/"replication"


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--corpus",type=Path,default=lm.SOURCE)
    opts=parser.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    raw=opts.corpus.read_bytes()
    assert lm.digest(raw)==lm.SHA
    n=len(raw)//10
    train_bytes,test_bytes=raw[n:],raw[:n]
    alphabet=bytes(sorted(set(train_bytes)))
    assert len(alphabet)==lm.V and set(test_bytes)<=set(alphabet)
    import numpy as np
    codes=bytes.maketrans(alphabet,bytes(range(lm.V)))
    train=np.frombuffer(train_bytes.translate(codes),np.uint8)
    test=np.frombuffer(test_bytes.translate(codes),np.uint8)
    result=dict(source=lm.URL,sha256=lm.SHA,split="prefix test",seeds=list(SEEDS),
                epochs=lm.EPOCHS,train=len(train),test=len(test),models=[])
    for run,seed in enumerate(SEEDS):
        for i in range(len(ARMS)):
            tag,mode=ARMS[(i+run)%len(ARMS)]
            mod=mixed if tag=="mix" else lm
            name=mod.NAMES[mode]
            start=time.perf_counter()
            q,history=mod.fit(train,seed,mode) if mod==mixed else lm.fit(train,seed,mode,48)
            elapsed=time.perf_counter()-start
            dense=mod.expanded(q,mode)
            full=lm.encode(alphabet,dense,0)
            code=mod.encode(alphabet,q,mode)
            file=DEST/f"{tag}-{name}-{seed}.bin"
            file.write_bytes(code)
            chars,p,m=mod.decode(file.read_bytes())
            assert m==mode and chars==alphabet and lm.encode(chars,mod.expanded(p,m),0)==full
            assert all(a.tobytes()==b.tobytes() for a,b in zip(q,p))
            scores=lm.score(test,dense,0)
            row=dict(name=name,seed=seed,tag=tag,training_bpc=history,training_seconds=elapsed,
                     bytes=len(code),dense_bytes=len(full),sha256=lm.digest(code),dense_sha256=lm.digest(full),**scores)
            result["models"].append(row)
            print("held out",name,seed,round(row["bpc"],4),flush=True)
            (DEST/"training.json").write_text(json.dumps(result,indent=2)+"\n")
    rng=random.Random(1449)
    order=result["models"].copy()
    rng.shuffle(order)
    with tempfile.TemporaryDirectory() as tmp:
        lib=generate.build(Path(tmp)/"replicate.dylib")
        runs=[generate.compare(lib,row,row["tag"],train,test,rng,DEST) for row in order]
    benchmark=dict(runs=runs,kernel_sha256=lm.digest((generate.ROOT/"generate.cpp").read_bytes()),
                   steps=generate.STEPS,prompts=generate.PROMPTS,reps=generate.TRIALS)
    (DEST/"inference.json").write_text(json.dumps(benchmark,indent=2)+"\n")


if __name__=="__main__":
    main()
