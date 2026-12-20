"""Independent dense oracle and projection fitting for the BA shortlist trial."""
from pathlib import Path
import csv
import hashlib
import struct
import numpy as np

D, V, R, K = 288, 32000, 15063, 512
SIZES = dict(fit=40960, tune=8192, test=16384)
HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, records):
    with open(path, 'w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=records[0], lineterminator='\n')
        out.writeheader()
        out.writerows(records)


def states(split):
    h = np.fromfile(split+'.f32', '<f4').reshape(SIZES[split], D)
    s = np.maximum(1e-12, np.abs(h).max(axis=1)/np.float32(127))
    a = h/s[:, None]
    # Match the C++ nearest-integer rule, including half-integers.
    q = np.sign(a)*np.floor(np.abs(a).astype('f8') + .5)
    return q.astype('i1'), s


def head():
    for line in (HERE/'results'/'inputs.sha256').read_text().splitlines():
        digest, path = line.split()
        if sha(path) != digest:
            raise ValueError('input digest mismatch '+path)
    data = Path('shared.head').read_bytes()
    if struct.unpack_from('<8s4I',data) != (b'AYHEAD01',1,R,D,V):
        raise ValueError('header')
    w = np.frombuffer(data,'i1',R*D,24).reshape(R,D)
    s = np.frombuffer(data,'<f4',R,24+R*D)
    ix = np.frombuffer(data,'<u2',V,24+R*(D+4))
    ids = np.full(R,V,dtype='i4')
    np.minimum.at(ids, ix, np.arange(V))
    if (ids >= V).any():
        raise ValueError('unused row')
    return w, s, ids, ix


def reference(split, w, scales, ids):
    q, s = states(split)
    rows = np.argsort(ids)
    wt = w[rows].astype('f4').T
    # Products and sums of 288 signed 7-bit magnitudes are exact in FP32.
    if D*127*127 >= 2**24:
        raise ValueError('float exactness')
    targets = []
    for i in range(0,len(q),256):
        z = q[i:i+256].astype('f4') @ wt
        z *= s[i:i+256,None]*scales[rows]
        targets.append(rows[z.argmax(axis=1)])
    answer = np.concatenate(targets)
    ids[answer].astype('<u2').tofile(split+'.best')
    return answer


def fixed_rows(n, ix):
    data = Path(f'short{n}.head').read_bytes()
    if struct.unpack_from('<8s4I',data) != (b'AYHEAD01',2,n,D,n):
        raise ValueError('bad fixed control')
    return ix[np.frombuffer(data,'<u2',n,len(data)-2*n)]


def rank_order(winners, ix, ids):
    count = np.bincount(winners,minlength=R)
    prior = np.full(R,2)
    prior[fixed_rows(4096,ix)] = 1
    prior[fixed_rows(512,ix)] = 0
    return np.lexsort((ids,prior,-count))


if __name__ == '__main__':
    w,s,ids,ix = head()
    for split in ('fit','tune'):
        winners = reference(split,w,s,ids)
        print(split,len(winners),len(set(winners)),flush=True)
