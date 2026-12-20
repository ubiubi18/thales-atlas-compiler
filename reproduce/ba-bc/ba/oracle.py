"""Check both native choices against independent matrix operations, including ties."""
from data import D, K, R, SIZES, states, head, write, sha, fixed_rows
from pathlib import Path
import numpy as np
import csv
import struct
import sys


def load(row, w, s, ids, ix):
    path = row['model']
    if sha(path) != row['sha256']:
        raise ValueError('model changed')
    buf = Path(path).read_bytes()
    tag,keep,rank,n,d,pool,take = struct.unpack_from('<8s6I',buf)
    if tag != b'BAPROJ02' or d != D or n != keep+pool:
        raise ValueError('header')
    tokens = np.frombuffer(buf,'<u2',n,32)
    rows = ix[tokens].astype('i4')
    if not (np.array_equal(tokens,ids[rows]) and buf[32+2*n:32+294*n] ==
            w[rows].tobytes()+s[rows].tobytes()):
        raise ValueError('row mismatch')
    m = np.frombuffer(buf,'i1',offset=32+294*n)
    a = m[:rank*d].reshape(rank,d).astype('f4')
    b = m[rank*d:].reshape(pool,rank).astype('f4')
    return keep, take, rows, a, b


def check():
    w, s, ids, ix = head()
    q, scale = states('test')
    with open('models.csv') as f:
        models = [load(row,w,s,ids,ix) for row in csv.DictReader(f)]
    fixed = [fixed_rows(n, ix) for n in (512,4096)]
    order = np.argsort(ids)
    wt = w.astype('f4').T
    answer = []
    for lo in range(0,len(q),128):
        x = q[lo:lo+128].astype('f4')
        z = (x @ wt) * (scale[lo:lo+128,None]*s)
        top = ids[order[z[:,order].argmax(axis=1)]]
        predictions = [top] + [ids[r[z[:,r].argmax(axis=1)]] for r in fixed]
        for keep,take,rows,a,b in models:
            if take:
                y = (x @ a.T).astype('f8')
                peak = np.maximum(1,np.abs(y).max(axis=1,keepdims=True))
                scaled = np.copysign(np.floor(127*np.abs(y)/peak+.5),y)
                parts = (scaled.astype('f4') @ b.T).astype('i4')
                groups = (K-keep)//take
                width = len(b)//groups
                parts = parts.reshape(len(x),groups,width)
                pick = np.argsort(-parts,kind='stable',axis=2)[:,:,:take]
                loc = keep + np.arange(groups)[None,:,None]*width + pick
                chosen = np.column_stack((np.broadcast_to(rows[:keep],(len(x),keep)),
                                          rows[loc.reshape(len(x),-1)]))
            else:
                chosen = np.broadcast_to(rows,(len(x),keep))
            scores = np.take_along_axis(z,chosen,axis=1)
            best = scores == scores.max(axis=1,keepdims=True)
            predictions.append(np.where(best,ids[chosen],32000).min(axis=1))
        answer.append(np.column_stack(predictions))
    labels = np.vstack(answer).astype('<u2')
    if labels.shape != (SIZES['test'],15):
        raise ValueError('output dimensions')
    labels.tofile('reference.u16')


def compare(hosts):
    labels = np.fromfile('reference.u16','<u2').reshape(SIZES['test'],15)
    records = []
    for host in hosts:
        got = np.fromfile(host+'-chosen.u16','<u2').reshape(labels.shape)
        errors = int((got != labels).sum())
        print(host,labels.size,'choices',errors,'mismatches')
        if errors:
            print('by column', (got != labels).sum(axis=0))
            raise ValueError('independent oracle mismatch')
        records.append(dict(host=host,choices=labels.size,mismatches=errors,
                            sha256=sha(host+'-chosen.u16')))
    write('agreement.csv',records)


if __name__ == '__main__':
    check()
    compare(sys.argv[1:] or ['m1','pi4'])
