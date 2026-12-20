"""Summarize AX CPU loss checks and paired latency measurements."""
import argparse,csv
from pathlib import Path
from statistics import median, geometric_mean
from common import write
from layout import METHODS

def read(path):
    with open(path) as f:return list(csv.DictReader(f))

def report(tag):
    checked=read(tag+'-verify.csv')
    trials=read(tag+'-cpu.csv')
    if len(checked)!=24 or len(trials)!=21:raise ValueError('incomplete run')
    for i in range(7):
        group=trials[3*i:3*i+3]
        if (set(x['method'] for x in group)!=set(METHODS) or
            any([int(x[k]) for k in ('window','order','prompt','generated')]!=[i,j,8,16]
                for j,x in enumerate(group))):raise ValueError('unexpected workload')
    summary=[]
    def column(name,key):
        return [float(r[key]) for r in trials if r['method']==name and int(r['window'])]
    for name in METHODS:
        rows=[r for r in checked if r['method']==name]
        if [int(r['window']) for r in rows]!=list(range(8)):raise ValueError('verify windows')
        if not all(int(r['targets'])==32 for r in rows):raise ValueError('verify targets')
        if sorted(column(name,'order'))!=[0,0,1,1,2,2]:raise ValueError('time trial order')
        entry=dict(host=tag,method=name,targets=256,correct=sum(int(r['correct']) for r in rows),
               top1_mismatches=sum(int(r['top1_differences']) for r in rows),
               max_nll_error=max(float(r['max_nll_error']) for r in rows),
               trials=6,first_ms=median(column(name,'first_ms')),
               decode_tps=median(15000/t for t in column(name,'decode_ms')),
               total_ms=median(column(name,'total_ms')))
        for key in ('decode_ms','total_ms'):
            ratios=[a/b for a,b in zip(column('plain',key),column(name,key),strict=True)]
            entry[key+'_vs_plain']=geometric_mean(ratios)
            entry[key+'_wins']=sum(r>1 for r in ratios)
        summary.append(entry)
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('hosts',nargs='+',choices=['m1','pi4'])
    args=p.parse_args()
    write('cpu-summary.csv',[row for host in args.hosts for row in report(host)])
    if len(set(args.hosts))==2:
        import numpy as np
        def private(host):
            a=np.fromfile(host+'-private.u32','<u4').reshape(21,16)
            if a.max()>=151936:raise ValueError('bad token ID')
            return a
        first,second=private('m1'),private('pi4')
        trials=read('m1-cpu.csv')
        if [(r['window'],r['method']) for r in trials]!=[
            (r['window'],r['method']) for r in read('pi4-cpu.csv')]:
            raise ValueError('mismatched ordering')
        rows=[]
        for name in METHODS:
            mask=[r['method']==name and int(r['window'])!=0 for r in trials]
            different=first[mask]!=second[mask]
            rows.append(dict(method=name,generated=different.size,
                  differing_choices=int(different.sum()),different_sequences=int(different.any(1).sum())))
        write('cpu-agreement.csv',rows)
