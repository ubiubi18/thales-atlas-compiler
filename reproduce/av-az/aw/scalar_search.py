"""Matched search-effort control. Keep every matrix scalar and vary only clipping."""
from pathlib import Path
import argparse, csv, hashlib
import numpy as np
from build import levels, encode
from model import L, MAGIC, HEADER, MATRICES, SHAPES, panel, forward, score, read_pack, read_original, write
from refine import improve

def build(work):
    model=read_original(work/'original.bin')
    cal=panel(work,'cal')
    table=levels()
    gram={}
    def capture(k,x):
        if k!='vocab':
            x=x.reshape(-1,x.shape[-1]).astype('f8')
            gram[k]=x.T@x/len(x)
    forward(model,cal,capture)
    with (work/'selection.csv').open() as f:
        scales={r['matrix']:float(r['multiplier']) for r in csv.DictReader(f) if r['method']=='scalar'}
    fitted=read_pack(work/'cd_scalar.aw')
    layers=['local','alternative_a','alternative_b']
    options={}
    stats=[]
    steps=[.75,.85,.925,1.,1.1]
    for k in MATRICES:
        if k=='vocab':continue
        pos=steps.index(scales[k])
        # Include the projection-optimal choice plus two neighboring scales.
        if pos==0: ix=[0,1,2]
        elif pos==4: ix=[4,2,3]
        else: ix=[pos,pos-1,pos+1]
        for j,name in enumerate(layers):
            scale=steps[ix[j]]
            src=model[k]
            blob=encode(src,0,scale,table)
            blob,weights,_,_=improve(src,gram[k],0,blob,table)
            if j==0:np.testing.assert_array_equal(weights,fitted[k])
            options[k,name]=(blob,weights)
    pick={}
    for i in range(L):
        keys=[k for k in MATRICES if k.endswith(str(i))]
        scores={}
        for name in layers:
            for k in keys:fitted[k]=options[k,name][1]
            scores[name]=score(fitted,cal)[:,:,0].mean()
        winner=min(scores,key=scores.get)
        for k in keys:
            pick[k],fitted[k]=options[k,winner]
        stats.append(dict(layer=i,**scores,winner=winner))
        print(stats[-1],flush=True)
    pick['vocab']=encode(model['vocab'],0,scales['vocab'],table)
    out=work/'search_scalar.aw'
    with out.open('wb') as f:
        f.write(MAGIC+HEADER+table.tobytes())
        for k in SHAPES:
            f.write(b'\x00'+pick[k] if k in pick else model[k].tobytes())
    check=read_pack(out)
    for k in SHAPES:np.testing.assert_array_equal(check[k],fitted[k])
    assert out.stat().st_size==(work/'cd_guided.aw').stat().st_size
    write(work/'scalar-search.csv',stats)
    write(work/'scalar-pack.csv',[dict(method='search_scalar',bytes=out.stat().st_size,polar=0,
          sha256=hashlib.sha256(out.read_bytes()).hexdigest())])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    build(p.parse_args().work)
