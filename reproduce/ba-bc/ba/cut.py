"""Calibrate score cutoffs against the full Q8 winner, using only training queries."""
from data import D, R, states, head, write, sha, rank_order
from fit import quantize, project, systems
from pathlib import Path
import numpy as np
import struct

VARIANTS = ((4096,8165),(5120,8165),(6144,8172),(8192,8172))


def calibrate():
    w, s, ids, ix = head()
    fit = ix[np.fromfile('fit.best','<u2')]
    tune = ix[np.fromfile('tune.best','<u2')]
    order = rank_order(fit,ix,ids)
    x, scale = states('fit')
    g = systems(x.astype('f8')*scale[:,None], w.astype('f8')*s[:,None], fit)
    a, b = next((a,b) for name,a,b in g if name=='pca')
    q = states('tune')[0]
    sweep, frozen = [], []
    for rank in (32,48,64):
        key, values = quantize(a[:,:rank],b[:,:rank])
        query = project(q,key)
        for n,goal in VARIANTS:
            rows = order[:n]
            pos = np.full(R,-1)
            pos[rows] = np.arange(n)
            where = pos[tune]
            eligible = where >= 0
            z = (query.astype('f4') @ values[rows].astype('f4').T).astype('i4')
            score = z[np.arange(len(tune)),where]
            mu = z.mean(1)
            sd = np.sqrt(np.maximum(0,(z.astype('f8')**2).mean(1)-mu**2))
            if sd.min() <= 0 or eligible.sum() < goal:
                raise ValueError('ineligible target or degenerate query')
            ratio = (score-mu)/sd
            tau = int(np.floor(np.sort(ratio[eligible])[-goal]*10000))
            threshold = np.ceil(mu+sd*(tau/10000.)).astype('i4')
            counts = (z>=threshold[:,None]).sum(1)
            hits = int((eligible & (score>=threshold)).sum())
            if hits < goal or counts.min() < 1:
                raise ValueError('invalid calibration')
            record = dict(pool=n,rank=rank,target=goal,eligible=int(eligible.sum()),hits=hits,
                          positions=len(tune),cutoff_1e4=tau,mean_exact=round(counts.mean(),4))
            sweep.append(record)
            if rank != 64:
                continue
            path = f'cut{n}.ba'
            with open(path,'wb') as f:
                f.write(struct.pack('<8sIIiI',b'BACUT001',n,D,tau,rank))
                f.write(ids[rows].astype('<u2').tobytes())
                f.write(w[rows].tobytes())
                f.write(s[rows].astype('<f4').tobytes())
                f.write(key.tobytes())
                f.write(values[rows].tobytes())
            frozen.append(dict(model=path,**record,bytes=Path(path).stat().st_size,sha256=sha(path)))
    write('cut-search.csv',sweep)
    write('cut-models.csv',frozen)


if __name__ == '__main__':
    calibrate()
