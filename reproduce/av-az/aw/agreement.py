"""Compare decisions across hosts without distributing individual predictions."""
from pathlib import Path
import argparse, csv
import numpy as np
from model import write

def export(run,directory):
    directory.mkdir(exist_ok=True)
    with (run/'quality.csv').open() as f:
        for r in csv.DictReader(f):
            a=np.load(run/(r['method']+'.npy'),allow_pickle=False)
            if a.shape!=(512,64,3):raise ValueError('unexpected shape')
            a[:,:,2].astype('<u2').tofile(directory/(r['method']+'.u16'))

def compare(home,away,output):
    rows=[]
    for p in sorted(home.glob('*.u16')):
        x=np.fromfile(p,'<u2')
        y=np.fromfile(away/p.name,'<u2')
        if x.size!=32768 or y.size!=x.size or max(x.max(),y.max())>=32000:
            raise ValueError('unexpected panel')
        rows.append(dict(method=p.stem,decisions=x.size,disagreements=int(np.sum(x!=y))))
    if len(rows) not in (5,9):raise ValueError('expected initial or replication outputs')
    write(output,rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('first',type=Path)
    p.add_argument('second',type=Path)
    p.add_argument('--compare',type=Path)
    a=p.parse_args()
    if a.compare:compare(a.first,a.second,a.compare)
    else:export(a.first,a.second)
