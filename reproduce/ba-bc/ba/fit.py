"""Learn complementary directions and freeze parameters using only the two training panels."""
from data import D, K, R, SIZES, states, head, write, sha, fixed_rows, rank_order
from pathlib import Path
import numpy as np
import struct

POOL = 4096
MAXR = 64
FAMILIES = ('first','random','pca','score','winner','labels')


def systems(x, w, fit):
    # All moments are uncentered. The small ridge keeps the inverse stable.
    g = (x.T @ x)/len(x)
    values, vectors = np.linalg.eigh(g)
    root = np.sqrt(values + np.trace(g)*1e-5/D)
    half = (vectors * root) @ vectors.T
    inv = (vectors / root) @ vectors.T

    def leading(a):
        return np.linalg.eigh(a)[1][:,::-1][:,:MAXR]

    b = np.eye(D)[:,:MAXR]
    yield 'first', b, w @ b
    b = np.linalg.qr(np.random.default_rng(1285).standard_normal((D,MAXR)))[0]
    yield 'random', b, w @ b
    b = vectors[:,::-1][:,:MAXR]
    yield 'pca', b, w @ b
    counts = np.bincount(fit,minlength=R)
    # The score metric treats all rows equally. The winner metric emphasizes
    # directions used by actual winners while limiting frequent-row dominance.
    for name, importance in [('score', np.ones(R)), ('winner', np.sqrt(counts))]:
        cov = (w.T * importance) @ w
        u = leading(half @ cov @ half)
        yield name, inv @ u, w @ half @ u
    # Supervised low-rank regression onto one-hot winning-row indicators.
    means = np.zeros_like(w)
    np.add.at(means, fit, x)
    target = means / np.sqrt(np.maximum(counts,1))[:,None] @ inv
    u = leading(target.T @ target)
    yield 'labels', inv @ u, target @ u


def quantize(a, b):
    # Transfer the fitted per-direction scale from A into B. Inference uses only
    # signed bytes and integer dot products until the exact shortlist rescore.
    scale = np.max(np.abs(a),axis=0)/127.
    aq = np.rint(a/scale[None,:]).astype('i1')
    b = b * scale[None,:]
    bound = np.max(np.abs(b))
    if not np.isfinite(bound) or bound <= 0 or np.any(aq == -128):
        raise ValueError('degenerate basis')
    bq = np.rint(b * (127./bound)).astype('i1')
    return aq.T.copy(), bq.copy()


def project(q, a):
    p = (q.astype('f4') @ a.astype('f4').T).astype('i8')
    peak = np.maximum(1,np.abs(p).max(axis=1,keepdims=True))
    return (np.sign(p)*((127*np.abs(p) + peak//2)//peak)).astype('i1')


def grouped(order, keep, pool=POOL, take=1):
    groups = (K - keep)//take
    if (K-keep) % take or pool % groups:
        raise ValueError('group width')
    # Stripe rows in decreasing priority so the most common tail rows
    # initially occupy different groups. Earlier slots win ties.
    return order[keep:keep+pool].reshape(-1,groups).T.copy()


def evaluate(q, b, order, tune, depth, keep, pool=POOL, take=1):
    groups = grouped(order,keep,pool,take)
    pos = np.full(R,-1)
    pos[groups.ravel()] = np.arange(pool)
    where = pos[tune]
    available = where >= 0
    chosen = np.isin(tune,order[:keep])
    group = where[available] // groups.shape[1]
    sub = groups[group]
    # Only the true winner's group is needed when measuring survival during fitting.
    p = q[available,:depth].astype('i4')
    succeeds = np.empty(len(group),dtype='bool')
    for i in range(0,len(group),512):
        sl = slice(i,i+512)
        dots = np.einsum('ij,ikj->ik', p[sl], b[sub[sl],:depth], dtype='i4')
        columns = where[available][sl] % groups.shape[1]
        mark = np.take_along_axis(dots,columns[:,None],axis=1)
        better = (dots > mark) | ((dots == mark) & (np.arange(groups.shape[1]) < columns[:,None]))
        succeeds[sl] = better.sum(axis=1) < take
    chosen[available] = succeeds
    return int(chosen.sum())


def pack(path, keep, a, b, order, ids, w, scales, pool=POOL, take=1):
    depth = len(a)
    if depth:
        tail = grouped(order,keep,pool,take).ravel()
        rows = np.concatenate((order[:keep], tail))
        data = a.tobytes() + b[tail].tobytes()
    else:
        rows, data = order[:keep], b''
        take, pool = 0, 0
    if len(set(rows)) != len(rows) or len(data) != depth*(D+pool):
        raise ValueError('packing')
    with open(path,'wb') as f:
        f.write(struct.pack('<8s6I',b'BAPROJ02', keep, depth, len(rows),D,pool,take))
        f.write(ids[rows].astype('<u2').tobytes())
        f.write(w[rows].tobytes())
        f.write(scales[rows].astype('<f4').tobytes())
        f.write(data)
    return dict(model=path, protected=keep, rank=depth, rows=len(rows), take=take, bytes=Path(path).stat().st_size,
                sha256=sha(path))


def main():
    w, s, ids, ix = head()
    fit = ix[np.fromfile('fit.best','<u2')]
    tune = ix[np.fromfile('tune.best','<u2')]
    if (len(fit),len(tune)) != (SIZES['fit'],SIZES['tune']):
        raise ValueError('panel length')
    order = rank_order(fit,ix,ids)
    x,scale = states('fit')
    x = x.astype('f8')*scale[:,None]
    query = states('tune')[0]
    systems8 = {}
    sweep = []
    for family,a,b in systems(x,w.astype('f8')*s[:,None],fit):
        systems8[family] = {}
        for depth in (16,32,64):
            aq,bq = quantize(a[:,:depth], b[:,:depth])
            systems8[family][depth] = aq,bq
            p = project(query,aq)
            for keep in (0,256,384,448):
                hits = evaluate(p, bq, order, tune, depth, keep)
                sweep.append(dict(family=family,rank=depth,protected=keep,
                                  matched=hits,positions=len(tune)))
    write('selection.csv',sweep)
    for_threshold = [r for r in sweep if r['family'] in ('score','winner','labels')]
    # Per-rank winner, ties favor fewer reserved slots then family order.
    selected = []
    for d in (16,32,64):
        best = min((r for r in for_threshold if r['rank']==d),
                   key=lambda r:(-r['matched'],r['protected'],FAMILIES.index(r['family'])))
        selected.append(best)
    write('frozen.csv', selected)
    files = [pack('static512.ba', K, [], None, order, ids, w, s),
             pack('static4096.ba', POOL, [], None, order, ids, w, s)]
    for best in selected:
        depth, keep = best['rank'], best['protected']
        families = FAMILIES if depth == 32 else (best['family'],)
        for family in families:
            a,b = systems8[family][depth]
            prefix = 'learned' if family == best['family'] else family
            files.append(pack(prefix+str(depth)+'.ba',keep,a,b,order,ids,w,s))
    # After the first sweep, check whether losing group runners-up was costly.
    # Hold the 512 exact scores constant. Compare 4K and 8K projected pools.
    extra = []
    for family in ('pca', 'score', 'winner'):
        for depth in (32,64):
            aq,bq = systems8[family][depth]
            p = project(query,aq)
            for pool in (4096,8192):
                for take in (1,2,4,8):
                    for keep in (0,256,384):
                        matches = evaluate(p,bq,order,tune,depth,keep,pool,take)
                        extra.append(dict(family=family,rank=depth,protected=keep,
                                          pool=pool,take=take,matched=matches,positions=len(tune)))
    write('competition.csv',extra)
    finals = []
    for label,pool in [('multi',4096),('wide',8192)]:
        pick = min((r for r in extra if r['pool']==pool),
                   key=lambda r:(-r['matched'],r['rank'],r['take'],r['protected'],r['family']))
        finals.append(dict(method=label,**pick))
        a,b = systems8[pick['family']][pick['rank']]
        files.append(pack(label+'.ba',pick['protected'],a,b,order,ids,w,s,pool,pick['take']))
    write('competition-frozen.csv',finals)
    write('models.csv',files)
    for n in (512,4096):
        print('tuning prior vs calibrated', n, np.isin(tune,fixed_rows(n,ix)).sum(),
              np.isin(tune,order[:n]).sum())
    for r in selected:
        print(r)


if __name__ == '__main__':
    main()
