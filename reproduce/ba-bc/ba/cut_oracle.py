"""Independent check of adaptive row selection and all output tokens."""
import csv
import struct
from pathlib import Path
import numpy as np
from data import D, SIZES, states, head, write, sha, fixed_rows
from oracle import load


def check():
    SIZES['follow'] = 12288
    w, s, ids, ix = head()
    q, scale = states('follow')
    with open('models.csv') as f:
        base = {r['model']:r for r in csv.DictReader(f)}
    fixed = load(base['static4096.ba'],w,s,ids,ix)[2]
    _,take,wide,a,b = load(base['wide.ba'],w,s,ids,ix)
    prior = fixed_rows(4096,ix)
    cuts = {}
    with open('cut-models.csv') as f:
        for record in csv.DictReader(f):
            path = Path(record['model'])
            if sha(path) != record['sha256']:
                raise ValueError('digest')
            data = path.read_bytes()
            magic,n,d,cap,r = struct.unpack_from('<8sIIiI',data)
            assert magic == b'BACUT001' and d == D and r == 64
            rows = ix[np.frombuffer(data,'<u2',n,24)]
            axis = np.frombuffer(data,'i1',D*r,24+n*(D+6)).reshape(r,D)
            values = np.frombuffer(data,'i1',offset=24+n*(D+6)+D*r).reshape(n,r)
            assert np.array_equal(axis,a)
            cuts[path.stem] = (rows,values.astype('f4'),cap/10000.)
    answers = []
    counts = {k: [] for k in cuts}
    for lo in range(0,len(q),128):
        x = q[lo:lo+128].astype('f4')
        z = (x @ w.astype('f4').T) * (scale[lo:lo+128,None]*s)
        order = np.argsort(ids)
        c = [ids[rows[z[:,rows].argmax(axis=1)]] for rows in (order,prior)]
        def select(rows,score):
            high = score.max(axis=1,keepdims=True)
            return np.where(score==high,ids[rows],32000).min(axis=1)
        c.append(select(fixed,z[:,fixed]))
        y = (x @ a.T).astype('f8')
        peak = np.maximum(1,np.abs(y).max(axis=1,keepdims=True))
        proj = np.copysign(np.floor(127*np.abs(y)/peak+.5),y).astype('f4')
        groups = len(wide)//64
        parts = (proj @ b.T).reshape(len(x),groups,64)
        pick = np.argsort(-parts,kind='stable',axis=2)[:,:,:take]
        chosen = wide[(np.arange(groups)[None,:,None]*64+pick).reshape(len(x),-1)]
        c.append(select(chosen,np.take_along_axis(z,chosen,axis=1)))
        for key,(rows,values,tau) in cuts.items():
            score = (proj @ values.T).astype('f8')
            valid = score >= (score.mean(1)+tau*score.std(1))[:,None]
            empty = np.flatnonzero(~valid.any(1))
            valid[empty,score[empty].argmax(axis=1)] = True
            counts[key].extend(valid.sum(1))
            c.append(select(rows,np.where(valid,z[:,rows],-np.inf)))
        answers.append(np.column_stack(c))
    expected = np.vstack(answers).astype('<u2')
    records = []
    for host in ('m1','pi4'):
        path = host+'-follow.u16'
        got = np.fromfile(path,'<u2').reshape(len(q),8)
        bad = int((got != expected).sum())
        if bad:
            raise ValueError(f'{host} differs on {bad} choices')
        with open(host+'-cut.csv') as f:
            for row in csv.DictReader(f):
                key = row['method']
                if key in counts:
                    j = 64*int(row['window'])
                    samples = counts[key][j:j+64]
                    if sum(samples) != int(row['exact']) or max(samples) != int(row['max_exact']):
                        raise ValueError('rescore count')
        records.append(dict(host=host,choices=got.size,mismatches=bad,sha256=sha(path)))
    write('cut-agreement.csv',records)


if __name__ == '__main__':
    check()
