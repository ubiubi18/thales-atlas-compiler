"""Cache-budget training on the published grid_pos experiment, using its original optimizer."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time

import numpy as np
import torch

from study import CORPUS, MODELS, FITS, SEEDS, assignment, path_for, split_for, verified
import grid_study
import language as lm
import mixed

def fit(job):
    tag,seed=job
    pairs=0
    label=tag
    if tag.startswith('r'):
        count,label=tag.split('_')
        pairs=int(count[1:])
        assert pairs in (4,6)
    torch.set_num_threads(2)
    where=MODELS/tag
    where.mkdir(parents=True,exist_ok=True)
    split=split_for(seed)
    _,train,_=grid_study.samples(CORPUS,split)
    order,a,d,hot=assignment(label,train)
    n_a,n_d=int(a.max()+1),int(d.max()+1)
    original=mixed.discrete
    # The grid uses odd x/y and twice-odd z. Spacing the embeddings by (4,4,2)
    # makes each row's integer dot products congruent modulo 8 before scaling.
    step=torch.tensor([4.,4.,2.]*16) if label.endswith('q') else 1.
    ia=torch.tensor(order[:n_a],dtype=torch.long)
    ib=torch.tensor(order[n_a:n_a+n_d],dtype=torch.long)
    select_a=torch.tensor(a,dtype=torch.long)
    select_b=torch.tensor(d,dtype=torch.long)
    def rounded(values,cap):
        fixed=torch.round(values.detach()*16/step)*step
        return fixed.clamp(-cap,cap)/16+(values-values.detach())

    def constrained(t,scale,limit):
        if (scale,limit)!=(16,16) or t.shape!=(lm.V,48):
            return original(t,scale,limit)
        if hot==lm.V:
            return rounded(t,16)
        # Shared components are real learned parameters. Their sum fits the
        # exact int8 embedding range without clipping or ignoring rare symbols.
        base=torch.cat([rounded(t[ia[:hot]],16),rounded(t[ia[hot:]],8)])
        add=torch.cat([torch.zeros((hot,48)),rounded(t[ib],8)])
        return base[select_a]+add[torch.where(select_a<hot,select_a,hot+select_b)]
    if hot<lm.V:
        assert len(ib)==n_d and n_a+n_d<=lm.V
    # Optional additional reuse. Train adjacent old positions with the same
    # 16 gains. Their inputs still use distinct projections of each character.
    # The gather is inside the graph, so both positions train the same vector.
    plain_forward,plain_fit=mixed.forward,mixed.fit
    columns=np.arange(384)
    for pair in range(pairs):
        i=pair*32
        columns[i+16:i+32]=columns[i:i+16]
    take=torch.tensor(columns,dtype=torch.long)
    def tied_forward(q,tokens,mode):
        e,w,b,v,c=q
        return plain_forward((e,w.index_select(1,take),b,v,c),tokens,mode)
    def tied_fit(*args):
        (e,w,b,v,c),hist=plain_fit(*args)
        return (e,w[:,columns].copy(),b,v,c),hist
    mixed.discrete=constrained
    if pairs:
        mixed.forward,mixed.fit=tied_forward,tied_fit
    try:
        # Keep the existing five epochs, train-only calibration, held-out
        # graph comparison, independent decoder, file format and optimizer.
        row=grid_study.experiment((CORPUS,where,split,seed,'grid_pos'))
    finally:
        mixed.discrete=original
        mixed.forward,mixed.fit=plain_forward,plain_fit
    _,_,_,dense=verified(tag,seed)
    e=np.frombuffer(dense,'i1',65*48,73).reshape(65,48).astype(int)
    if hot<lm.V:
        bank=e[order[:n_a]]
        offsets=e[order[hot:hot+n_a*n_d:n_a-hot]][:n_d]-bank[hot]
        assert np.array_equal(e,bank[a]+offsets[d])
    if label.endswith('q'):
        assert np.all(e%np.array([4,4,2]*16)==0)
    if label=='control':
        assert verified('base',seed)[1]==verified(label,seed)[1]
    row.update(condition=tag,pairs=pairs,hot=hot,unique_rows=n_a+n_d-1,secondary_lookups=int(np.count_nonzero(d[train])),
               training_order=order.tolist(),embedding_lattice=label.endswith('q'))
    (where/f'grid_pos-{seed}.json').write_text(json.dumps(row,indent=2)+'\n')
    print('VERIFIED',tag,seed,row['unique_rows'],round(row['bpc'],6),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fits',nargs='+',choices=(*FITS[1:],'control','r4_base','r4_d48','r4_d40','r4_d32',
                        'r6_base','r6_d48','r6_d32','r6_d26','r6_d16','r6_d16q','r6_d3q','r6_d0q'),default=FITS[1:])
    parser.add_argument('--seeds',type=int,nargs='+',choices=SEEDS,default=SEEDS)
    parser.add_argument('--jobs',type=int,default=2)
    opts=parser.parse_args()
    queue=[(l,s) for s in opts.seeds for l in opts.fits]
    start=time.monotonic()
    if opts.jobs==1:
        for j in queue: fit(j)
    else:
        with ProcessPoolExecutor(max_workers=opts.jobs) as executor:
            list(executor.map(fit,queue))
    print('Done',len(queue),'models in',round(time.monotonic()-start,1),'seconds')
