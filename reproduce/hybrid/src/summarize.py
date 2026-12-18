"""Reconcile trial medians and estimate uncertainty using complete stories as units."""
import csv
import math
from pathlib import Path
import random
import statistics

def read(name):
    with open('results/'+name+'.csv') as f:
        return list(csv.DictReader(f))

def index(name):
    return {r['method']:r for r in read(name)}

def write(name,items):
    with open('results/'+name+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=items[0].keys());w.writeheader();w.writerows(items)

def quantiles(values):
    values.sort()
    return [values[int(len(values)*p)] for p in (0.025,0.975)]

def delta(a,b):
    return 100*(float(a)/float(b)-1)

data=index('holdout')
raw=read('holdout_timing')
assert len(raw)==50 and len(data)==10
for name,row in data.items():
    seconds=[float(t['seconds']) for t in raw if t['method']==name]
    assert len(seconds)==5 and math.isclose(2048/statistics.median(seconds),float(row['median_tokens_sec']),abs_tol=.0001)
    if name.startswith(('A-','B-','C-','Shared-')):
        assert int(row['bytes'])==Path('models',name+'.tac').stat().st_size
pairs=[('A-Q8','Q8_0'),('B-Q4','Q4_0'),('C-Thales','C-Grid'),('C-Thales','C-Uniform'),('C-Thales','B-Q4')]
changes=[]
for a,b in pairs:
    x,y=data[a],data[b]
    changes.append(dict(method=a,reference=b,bytes_saved_pct=-delta(x['bytes'],y['bytes']),
                        rate_ratio=float(x['median_tokens_sec'])/float(y['median_tokens_sec']),
                        perplexity_change_pct=delta(x['perplexity'],y['perplexity'])))
write('contrasts',changes)
rows=read('control')
controls=[]
for name in ['A-Q8','B-Q4']:
    times=[]
    for shared in ('0','1'):
        r=[x for x in rows if x['method']==name and x['shared']==shared]
        assert len(r)==5 and all(int(x['changed_vs_shared'])==0 for x in r)
        times.append(statistics.median(float(x['tokens_sec']) for x in r))
    controls.append(dict(method=name,full_tps=times[0],shared_tps=times[1],gain_pct=delta(times[1],times[0]),changed_top1=0))
write('control_summary',controls)
rng=random.Random(236)
quality=[]
for sample in ('holdout','fresh'):
    rows=read(sample+'_per_story')
    summary=index(sample)
    values={name:[x for x in rows if x['method']==name] for name in summary}
    for k,v in values.items():
        assert sum(int(x['correct']) for x in v)==int(summary[k]['correct'])
        assert math.isclose(math.exp(sum(float(x['total_loss']) for x in v)/(len(v)*64)),float(summary[k]['perplexity']),abs_tol=1e-7)
    for a,b in pairs:
        per=list(zip(values[a],values[b]))
        assert all(x['story']==y['story'] for x,y in per)
        hits=[int(x['correct'])-int(y['correct']) for x,y in per]
        nll=[float(x['total_loss'])-float(y['total_loss']) for x,y in per]
        acc,loss=[],[]
        for _ in range(10000):
            ix=rng.choices(range(len(per)),k=len(per))
            acc.append(100*sum(hits[i] for i in ix)/(64*len(per)))
            loss.append(100*math.expm1(sum(nll[i] for i in ix)/(64*len(per))))
        lo,hi=quantiles(acc);pl,ph=quantiles(loss)
        quality.append(dict(split=sample,method=a,reference=b,hits_delta=sum(hits),accuracy_delta_pp=100*sum(hits)/(64*len(per)),
                           accuracy_low_pp=lo,accuracy_high_pp=hi,perplexity_delta_pct=100*math.expm1(sum(nll)/(64*len(per))),
                           perplexity_low_pct=pl,perplexity_high_pct=ph))
write('quality_intervals',quality)
