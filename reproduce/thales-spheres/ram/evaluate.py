"""Paired integer equivalence, allocation and time comparisons on held-out text."""
import argparse
import csv
import json
from pathlib import Path
import random
import subprocess
import tempfile
import time

import numpy as np
from study import OUT, HERE, ROOT, CORPUS, H, C, V, SEEDS, FITS, verified, checksum, split_for
from native import compile_lib, Plan, table_data, PAGE, cpu
import grid_study
import grid_sonnets
import torch

def variants(label):
    standard=['dense','fast','small']
    if label=='base':
        # The existing-model comparison is the only one that cannot pay any quality cost.
        return standard+['dense-cache','shared','ahead','hot8','hot16','hot24','hot32','hot40',
                         'packed4','packed8','packed16','packed24','packed32','packed40',
                         'c12','c10','mix10_8','mix10_16','mix10_24','mix10_32','hint10_16']
    if label=='q':
        return standard+['c8','mix8_16','hint8_16']
    row=['shared','slim_shared','ahead','slim_c10']
    if label=='d0':
        return standard+row+['slim_c12']
    width=8 if label.endswith('q') else 10
    k=min(16,int(label.strip('dq')))
    row+=[f'slim_mix{width}_{k}',f'slim_hint{width}_{k}']
    if label.endswith('q'):
        row+=['slim_c8']
    if label in ('d32','d16'):
        row+=['slim_c12', 'slim_mix10_8']
    return standard+row

def writes(path,rows):
    with path.open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)

def top_metrics(logits,tokens,mask):
    scores=logits[mask].astype('f8')/2048
    target=tokens[C:][mask]
    scores-=scores.max(axis=1,keepdims=True)
    bpc=float((np.log(np.exp(scores).sum(1))-scores[np.arange(len(target)),target]).mean()/np.log(2))
    return dict(sonnet_bpc=bpc,sonnet_correct=int((scores.argmax(1)==target).sum()),sonnet_n=len(target))

def gen_work(test):
    ids=np.linspace(0,len(test)-C,cpu.PROMPTS,dtype=int)
    prompts=np.stack([test[i:i+C] for i in ids])
    return prompts,np.empty((cpu.PROMPTS,cpu.STEPS),'u1')

def fixtures(lib,label,seed,train):
    row,archive,packet,dense=verified(label,seed)
    parts=table_data(label,train,dense)
    plans=[Plan(lib,name,dense,archive,packet,parts) for name in variants(label)]
    return row,archive,plans,parts

def check(lib,label,seed,train,test,sonnets):
    row,archive,plans,parts=fixtures(lib,label,seed,train)
    assert row['checked']==(len(test)-C)*V
    tokens,mask=sonnets
    reference=plans[0].scores(test)
    assert checksum(reference)==row['logits_sha256']
    assert (reference.argmax(1)==test[C:]).sum()==row['correct']
    # Cover all repeated tokens, sequential rank changes and random rare tokens.
    edge=np.r_[np.repeat(np.arange(V,dtype='u1'),C+1),np.tile(np.arange(V,dtype='u1'),3),
               np.random.default_rng(seed).integers(V,size=512,dtype='u1')]
    probe=plans[0].scores(edge)
    prompts,out=gen_work(test)
    answers=[]
    for key in (0,75):
        plans[0].generate(prompts,out,key)
        answers.append(out.copy())
    order,_,_,_,indices,_=parts
    son_reference=plans[0].scores(tokens)
    quality=top_metrics(son_reference,tokens,mask)
    rows=[]
    for i,plan in enumerate(plans):
        if i:
            current=plan.scores(test)
            assert np.array_equal(reference,current),(label,seed,plan.name,'plays')
            assert np.array_equal(probe,plan.scores(edge)),(label,seed,plan.name,'synthetic')
            for key,answer in zip((0,75),answers):
                plan.generate(prompts,out,key)
                assert np.array_equal(out,answer),(label,seed,plan.name,'generate',key)
        # One independently compressed representation per fit for out-of-corpus equivalence.
        extra=plan.name==('c10' if label=='base' else 'c8' if label=='q' else
                          'slim_c8' if label.endswith('q') else 'slim_c10')
        if extra:
            assert np.array_equal(son_reference,plan.scores(tokens))
        resident=plan.resident()
        assert resident==(plan.n+PAGE-1)//PAGE*PAGE
        rows.append(dict(fit=label,seed=seed,split=row['split'],variant=plan.name,
                     bytes=plan.n,pages=resident//PAGE,resident=resident,archive=len(archive),
                     rows=plan.nrows,carries=plan.carries,correct=row['correct'],targets=row['total'],
                     bpc=row['bpc'],**quality,checked=row['checked'] if i else 0,
                     extra_scores=int(mask.sum())*V if extra else 0,
                     synthetic=probe.size if i else 0,greedy_and_sampled=out.size*2 if i else 0,
                     holdout_second_rate=float(np.mean(indices[test,1]!=0)),
                     generated_second_rate=float(np.mean(indices[answers[1],1]!=0)),
                     heldout_hit_rate=float(np.mean(indices[test,0]<plan.nrows)) if plan.name.startswith(('hot','packed')) else '',
                     logits_sha256=row['logits_sha256'],dense_sha256=row['dense_sha256'],
                     archive_sha256=row['archive_sha256']))
    assert sum(r['extra_scores']>0 for r in rows)==1
    return rows

def timed(lib,label,seed,train,test):
    row,_,plans,_=fixtures(lib,label,seed,train)
    prompts,out=gen_work(test)
    rng=random.Random(1373+seed)
    records=[]
    # Interleave candidates and their matched baselines. Both passes in a pair
    # use identical prompt/seed choices, including the unmodified fast path.
    for key in (75,0):
        for p in plans: p.generate(prompts,out,key)
        times=cpu.paired(rng,plans,lambda p:p.generate(prompts,out,key),out.size,repeats=12)
        for rep,t in enumerate(times):
            for i,plan in enumerate(plans):
                records.append(dict(fit=label,seed=seed,variant=plan.name,trial=rep,
                                    generation='sample' if key else 'greedy',
                                    characters=out.size*2,ns_char=t[i],time_over_fast=t[i]/t[1],
                                    time_over_dense=t[i]/t[0],time_over_small=t[i]/t[2]))
    return records

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['verify','time'])
    parser.add_argument('--fits',nargs='+',choices=FITS,default=FITS)
    args=parser.parse_args()
    torch.set_num_threads(1)
    directory=OUT/args.stage
    directory.mkdir(exist_ok=True,parents=True)
    if args.stage=='verify':
        tokens,mask,book=grid_sonnets.prepare(ROOT/'data/pg1041.txt',CORPUS)
        (directory/'sonnets.json').write_text(json.dumps(book,indent=2)+'\n')
    with tempfile.TemporaryDirectory() as work:
        lib=compile_lib(work)
        fingerprint={f:checksum((HERE/f).read_bytes()) for f in ('engine.cpp','native.py','study.py','evaluate.py')}
        version=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
        meta=dict(inputs=fingerprint,published_base=version,page_bytes=PAGE,corpus=checksum(CORPUS.read_bytes()),
                  cpu=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
                  compiler=subprocess.check_output(['clang++','--version'],text=True).splitlines()[0],
                  fits=args.fits,seeds=SEEDS,torch=torch.__version__,numpy=np.__version__,flags=cpu.FLAGS,
                  started=time.time())
        if args.stage=='time':
            checked=json.loads((OUT/'verify/meta.json').read_text())
            assert all(meta[k]==checked[k] for k in ('inputs','published_base','corpus','cpu','compiler'))
        (directory/'meta.json').write_text(json.dumps(meta,indent=2)+'\n')
        for seed in SEEDS:
            _,train,test=grid_study.samples(CORPUS,split_for(seed))
            order=list(args.fits)
            random.Random(551+seed).shuffle(order)
            for fit in order:
                path=directory/f'{fit}-{seed}.csv'
                if args.stage=='verify':
                    rows=check(lib,fit,seed,train,test,(tokens,mask))
                else:
                    with (OUT/'verify'/path.name).open() as f:
                        checks=list(csv.DictReader(f))
                    assert [r['variant'] for r in checks]==variants(fit)
                    assert checks[0]['archive_sha256']==verified(fit,seed)[0]['archive_sha256']
                    rows=timed(lib,fit,seed,train,test)
                writes(path,rows)
                print(args.stage,seed,fit,len(rows),flush=True)

if __name__=='__main__':
    run()
