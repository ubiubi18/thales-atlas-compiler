"""Create private numerical oracles, then summarize native CPU trials."""
import argparse, csv
from pathlib import Path
import numpy as np
from statistics import median, geometric_mean
from model import write

METHODS=('cd_scalar','cd_mixed','cd_guided')
def references(root,source):
    for name in METHODS:
        r=np.load(source/(name+'.npy'),allow_pickle=False)[:31]
        assert r.shape==(31,64,3)
        (root/(name+'.ref')).write_bytes(r[:,:,2].astype('<u2').tobytes()+r[:,:,0].astype('<f4').tobytes())

def summarize(inputs,output):
    rows=[]
    for path in inputs:
        with path.open() as f:raw=list(csv.DictReader(f))
        assert len(raw)==93
        groups={k:[] for k in METHODS}
        for i in range(31):
            group=raw[i*3:i*3+3]
            assert set(r['method'] for r in group)==set(METHODS)
            for j,r in enumerate(group):
                assert [int(r[k]) for k in ('story','order','decisions','file_bytes')]==[i,j,64,7895567]
                assert float(r['max_nll_error'])<.005 and float(r['compute_ms'])>0
                if i:groups[r['method']].append(r)
        for k,r in groups.items():
            assert all(sum(int(x['order'])==j for x in r)==10 for j in range(3))
            elapsed=[float(x['compute_ms']) for x in r]
            ratios=[float(x['compute_ms'])/v for x,v in zip(groups['cd_scalar'],elapsed,strict=True)]
            rows.append(dict(host=path.stem.split('-')[0],method=k,stories=len(r),decisions=64*len(r),
              correct=sum(int(x['correct']) for x in r),top1_differences=sum(int(x['different']) for x in r),
              max_nll_error=max(float(x['max_nll_error']) for x in r),
              tokens_per_second=median(64000/x for x in elapsed),
              paired_vs_scalar=geometric_mean(ratios),wins=sum(x>1 for x in ratios)))
    write(output,rows)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--references',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('inputs',type=Path,nargs='*')
    a=p.parse_args()
    if a.references:references(a.output,a.references)
    elif a.inputs:summarize(a.inputs,a.output)
    else:p.error('trial files required')
