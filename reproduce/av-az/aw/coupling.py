"""Hold the assignment and scales fixed. Vary only the allowed channel correlations."""
from pathlib import Path
import argparse, csv, hashlib
import numpy as np
from build import encode, levels
from model import HEADER,MAGIC,SHAPES,forward,panel,read_original,read_pack,write
from refine import improve

def moments_for(work,src,name):
    moments={}
    def capture(k,arr):
        if k=='vocab':return
        x=arr.reshape(-1,arr.shape[-1]).astype('f8')
        moments[k]=(x.T@x)/len(x)
    forward(src,panel(work,name)[:64],capture)
    return moments

def block_diagonal(g,block=2):
    ix=np.arange(g.shape[0])//block
    return np.where(ix[:,None]==ix[None,:],g,0.)

def build(work):
    src=read_original(work/'original.bin')
    cal=moments_for(work,src,'cal')
    table=levels()
    with (work/'refined-grids.csv').open() as f:
        grids={r['matrix']:int(r['guided']) for r in csv.DictReader(f)}
    with (work/'selection.csv').open() as f:
        scales={(r['matrix'],r['method']):float(r['multiplier']) for r in csv.DictReader(f)}
    records=[]
    for label,block in [('fixed',0),('diagonal',1),('pair',2)]:
        path=work/(label+'.aw')
        with path.open('wb') as f:
            f.write(MAGIC+HEADER+table.tobytes())
            for k,shape in SHAPES.items():
                if k not in grids:
                    f.write(src[k].tobytes())
                    continue
                kind=grids[k]
                blob=encode(src[k],kind,scales[k,('scalar','polar')[kind]],table)
                if block and k!='vocab':
                    cov=block_diagonal(cal[k],block)
                    blob=improve(src[k],cov,kind,blob,table)[0]
                f.write(bytes([kind])+blob)
        if path.stat().st_size!=(work/'cd_guided.aw').stat().st_size:
            raise ValueError('size mismatch')
        records.append(dict(method=label,bytes=path.stat().st_size,polar=sum(grids.values()),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    write(work/'control-packs.csv',records)

def measure(work):
    src=read_original(work/'original.bin')
    out=[]
    for split in ('cal','confirm'):
        # The latter is a diagnostic after freezing all assignments.
        grams=moments_for(work,src,split)
        for label in ('fixed','diagonal','pair','cd_guided','cd_scalar','cd_mixed'):
            model=read_pack(work/(label+'.aw'))
            for k,g in grams.items():
                error=model[k].astype('f8')-src[k]
                weights=error.T@error
                energy=float((weights*g).sum())
                independent=float((weights*block_diagonal(g)).sum())
                reference=float((src[k].astype('f8')@g*src[k]).sum())
                out.append(dict(panel=split,method=label,matrix=k,
                                projection_energy=energy,pair_sum=independent,
                                cross_terms=energy-independent,cancellation_ratio=energy/independent,
                                relative_mse=energy/reference))
    write(work/'coupling.csv',out)
    rows=[]
    for split,label in dict.fromkeys((r['panel'],r['method']) for r in out):
        matrices=[r for r in out if r['panel']==split and r['method']==label]
        rows.append(dict(panel=split,method=label,count=len(matrices),
            below_one=sum(r['cancellation_ratio']<1 for r in matrices),
            median_ratio=float(np.median([r['cancellation_ratio'] for r in matrices])),
            mean_relative_mse=float(np.mean([r['relative_mse'] for r in matrices]))))
    write(work/'coupling-summary.csv',rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--measure',action='store_true')
    a=p.parse_args()
    (measure if a.measure else build)(a.work)
