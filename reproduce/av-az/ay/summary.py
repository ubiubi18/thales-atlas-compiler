"""Summarize paired speculative generation, oracle checks and candidate retention."""
import argparse,csv,math
from pathlib import Path
from statistics import median, geometric_mean
import numpy as np

METHODS=('target','full','shared','short4096','anchor','six','short512','gated')
TARGET=438381596
DRAFT=7895567

def read(path):
    with open(path) as f:return list(csv.DictReader(f))

def write(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def numbers(row):
    return {k:v if k in ('method','stratum') else (float(v) if k.endswith('_ms') else int(v))
            for k,v in row.items()}

def total(rows,k):return sum(r[k] for r in rows)

def decode(host,views=False,initial=False):
    methods=('target','short4096','tied','tied4096') if views else METHODS
    width=len(methods)
    file='preliminary-'+host+'.csv' if initial else host+('-views.csv' if views else '-decode.csv')
    data=[numbers(r) for r in read(file)]
    sizes={r['method']:int(r['head_bytes']) for r in read('heads.csv')}
    sizes.update(target=0,tied=0,tied4096=8192)
    assert len(data)==17*width
    for i in range(17):
        part=data[width*i:width*(i+1)]
        assert {r['method'] for r in part}==set(methods)
        for j,r in enumerate(part):
            assert (r['window'],r['order'],r['generated'],r['top1_differences'])==(i,j,32,0)
            assert r['stratum']==('warm' if not i else 'rare' if i%2 else 'common')
            assert r['head_bytes']==sizes[r['method']]
            assert 0<r['prefill_ms']<=r['first_ms']<=r['total_ms']
            assert r['targets']+r['accepted']==32
            assert r['targets']+r['proposed']==r['verifier_rows']==32+r['discarded']
            if not views:
                assert sum(r[f'match{x}'] for x in range(4))==r['targets']
                assert sum(x*r[f'match{x}'] for x in range(4))==r['accepted']
            assert r['rejection_events']<=r['discarded']
    out=[]
    for group in ('all','common','rare'):
        def for_method(k):
            return [r for r in data[width:] if r['method']==k and (group=='all' or group==r['stratum'])]
        reference=for_method('target')
        n=len(reference)
        assert n==(16 if group=='all' else 8)
        draws=np.random.default_rng(20261220).integers(0,n,(10000,n))
        for name in methods:
            rows=for_method(name)
            assert sorted(r['order'] for r in rows)==sorted(list(range(width))*(n//width))
            def pair(control):return [a['total_ms']/b['total_ms'] for a,b in zip(for_method(control),rows,strict=True)]
            ratios=pair('target')
            low,high=np.exp(np.quantile(np.log(ratios)[draws].mean(1),[.025,.975]))
            proposals=total(rows,'proposed')
            accepted=total(rows,'accepted')
            calls=total(rows,'targets')
            out.append(dict(host=host,stratum=group,method=name,prompts=n,head_bytes=sizes[name],
                 draft_bytes=(DRAFT+sizes[name]) if name!='target' else 0,
                 combined_bytes=TARGET+((DRAFT+sizes[name]) if name!='target' else 0),
                 generated=32*n,target_calls=calls,proposed=proposals,accepted=accepted,
                 accepted_per_call=accepted/calls,emitted_per_call=32*n/calls,
                 acceptance_fraction=accepted/proposals if proposals else '',
                 rejections=total(rows,'rejection_events'),discarded=total(rows,'discarded'),
                 target_rows=total(rows,'verifier_rows'),draft_steps=total(rows,'draft_steps'),
                 head_ms=total(rows,'head_ms'),median_first_ms=median(r['first_ms'] for r in rows),
                 median_total_ms=median(r['total_ms'] for r in rows),
                 verified_tps=32000*n/total(rows,'total_ms'),
                 paired_vs_target=geometric_mean(ratios),low=low,high=high,
                 wins_vs_target=sum(t>1 for t in ratios),
                 paired_vs_full=geometric_mean(pair('tied' if views else 'full')),
                 paired_vs_short=geometric_mean(pair('short4096')),
                 different=total(rows,'top1_differences')))
    return out

def probe(host):
    data=[numbers(r) for r in read(host+'-probe.csv')]
    assert len(data)==32*6
    out=[]
    for group in ('all','common','rare'):
        for stage in range(6):
            rows=[r for r in data if r['stage']==stage and (group=='all' or group==r['stratum'])]
            n=total(rows,'positions')
            assert n==(1024 if group=='all' else 512)
            out.append(dict(host=host,stratum=group,stage=stage,positions=n,
                 rows_per_position=total(rows,'survivors')/n,kept_best=total(rows,'kept_best'),
                 protected_rows_per_position=total(rows,'protected_survivors')/n,
                 protected_best=total(rows,'protected_best'),protected_truth=total(rows,'protected_truth'),
                 short512_best=total(rows,'short512_best'),short4096_best=total(rows,'short4096_best')))
    return out

def verify(host):
    s=read(host+'-verify.csv')
    assert len(s)==8 and all(int(r['different_logits'])==int(r['top1_differences'])==0 for r in s)
    assert all(int(r['checked_logits'])==512000 and float(r['max_nll_error'])<.005 for r in s)
    return dict(host=host,teacher_positions=128,changed=0,max_loss_error=max(float(r['max_nll_error']) for r in s),
                checked_logits=8*512000,unequal_logits=0)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('hosts',nargs='+',choices=['m1','pi4'])
    tags=p.parse_args().hosts
    write('summary.csv',[row for host in tags for row in decode(host)])
    write('preliminary.csv',[row for host in tags for row in decode(host,initial=True)])
    write('views-summary.csv',[row for host in tags for row in decode(host,views=True)])
    write('probe-summary.csv',[row for host in tags for row in probe(host)])
    write('verification.csv',[verify(host) for host in tags])
    if len(set(tags))==2:
        def ids(tag,run):
            result=np.fromfile(tag+'-'+run+'.u16','<u2').reshape(17,32)[1:]
            if np.max(result)>=32000:raise ValueError('bad ID')
            return result
        checks=[]
        for run in ('verified','views'):
            diff=ids('m1',run)!=ids('pi4',run)
            checks.append(dict(panel=run,positions=diff.size,changed=int(diff.sum()),
                               changed_sequences=int(diff.any(1).sum())))
        write('agreement.csv',checks)
