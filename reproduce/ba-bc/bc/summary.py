"""Audit balanced trials, summarize throughputs and bootstrap paired prompt timings."""
import argparse, csv
from statistics import median
import numpy as np
from common import V, write

def read(path):
    with open(path+'.csv') as f:
        return list(csv.DictReader(f))

def comparisons(records,host,n,methods,groups,metal=False):
    if len(records)!=(n+1)*len(methods):
        raise ValueError('incomplete panel')
    for w in range(n+1):
        block = records[w*len(methods):(w+1)*len(methods)]
        if {r['method'] for r in block}!=set(methods):
            raise ValueError('bad methods')
        for j,r in enumerate(block):
            if [int(r[k]) for k in ('window','order','prompt','generated')]!=[w,j,12,32]:
                raise ValueError('trial layout')
            if int(r['calls'])+int(r['accepted'])!=32 or not 0<=int(r['accepted'])<=int(r['pairs'])<=int(r['calls']):
                raise ValueError('proposal accounting')
            if not metal and int(r['drafts'])-int(r['skips'])+int(r['copies'])!=int(r['pairs']):
                raise ValueError('draft accounting')
            if not 0<float(r['first_ms'])<float(r['total_ms']):
                raise ValueError('timing')
    def col(k,name):
        return np.array([float(r[name]) for r in records if r['method']==k and int(r['window'])])
    rows = []
    for k in methods:
        if sorted(col(k,'order'))!=sorted(list(range(len(methods)))*(n//len(methods))):
            raise ValueError('unbalanced order')
        total = col(k,'total_ms')
        offers = int(col(k,'pairs').sum())
        ok = int(col(k,'accepted').sum())
        row = dict(host=host,method=k,trials=n,tokens=n*32,aggregate_tps=1000*n*32/total.sum(),
                median_total_ms=median(total),median_first_ms=median(col(k,'first_ms')),
                calls=int(col(k,'calls').sum()),drafts=int(col(k,'drafts').sum()),offered=offers,
                accepted=ok,rejected=offers-ok,acceptance=ok/offers if offers else '',
                target_positions=n*32+offers-ok)
        if metal:
            row.update(changed_tokens=int(col(k,'changed').sum()),
                       changed_sequences=int((col(k,'changed')>0).sum()))
        else:
            row.update(copies=int(col(k,'copies').sum()),copy_hits=int(col(k,'copy_hits').sum()),
                skipped=int(col(k,'skips').sum()),draft_ms=col(k,'draft_ms').sum(),
                head_ms=col(k,'head_ms').sum(),target_ms=col(k,'target_ms').sum(),
                prefill_ms=col(k,'prefill_ms').sum())
        rows.append(row)
    draws = np.random.default_rng(20261222).integers(0,n,size=(10000,n))
    paired = []
    for k,control in groups:
        ratio = col(control,'total_ms')/col(k,'total_ms')
        lr = np.log(ratio)
        lo,hi = np.exp(np.quantile(lr[draws].mean(1),[.025,.975]))
        paired.append(dict(host=host,method=k,control=control,trials=n,geomean=np.exp(lr.mean()),
                       low=lo,high=hi,wins=int((ratio>1).sum()),worst=ratio.min(),best=ratio.max(),
                       wall_ratio=col(control,'total_ms').sum()/col(k,'total_ms').sum()))
    return rows,paired

def native(host):
    data = read(host+'-trials')
    methods = ('exact','full','index','full_gate','gate','copy','full_mix','mix')
    groups = [(k,'exact') for k in methods[1:]]
    groups += [('index','full'),('gate','full_gate'),('mix','full_mix'),
               ('mix','copy'),('mix','gate'),('gate','index'),('gate','copy')]
    return comparisons(data,host,16,methods,groups)

def follow(host):
    data = read(host+'-follow')
    methods = ('exact','copy','wide','small_plain','small')
    pairs = [(k,'exact') for k in methods[1:]]
    pairs.extend([('small','wide'),('small','copy'),('small','small_plain'),('wide','copy')])
    return comparisons(data,host,20,methods,pairs)

def check(host):
    data = read(host+'-check')
    if len(data)!=16 or any(int(r['unequal']) or int(r['changed']) for r in data):
        raise ValueError('baseline check')
    def times(k):
        rows = [r for r in data if r['method']==k]
        if [int(r['trial']) for r in rows]!=list(range(8)):
            raise ValueError('timing trials')
        return [float(r['milliseconds']) for r in rows]
    single,pair = times('two_single'),times('pair')
    return dict(host=host,trials=8,compared_logits=sum(int(r['compared']) for r in data),
                unequal=0,two_single_ms=median(single),pair_ms=median(pair),
                cost_per_pair_vs_one=2*median(pair)/median(single))

def crosscheck(file,number):
    data = []
    for host in ('m1','pi4'):
        a = np.fromfile(host+'-'+file+'.u32','<u4').reshape(number+1,32)
        if a.max()>=V:
            raise ValueError('token range')
        data.append(a)
    delta = data[0][1:]!=data[1][1:]
    write(file+'-agreement.csv',[dict(positions=delta.size,changed=int(delta.sum()),
           changed_sequences=int(delta.any(1).sum()))])
    if delta.any():
        raise ValueError('cross-host disagreement')

def gpu():
    methods = ('exact','full','index','full_gate','gate')
    groups = [(k,'exact') for k in methods[1:]]+[('index','full'),('gate','full_gate')]
    rows,pairs = comparisons(read('metal-trials'),'m1-metal',20,methods,groups,True)
    write('metal-summary.csv',rows)
    write('metal-paired.csv',pairs)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compare',action='store_true')
    args = p.parse_args()
    hosts = ('m1','pi4')
    runs = [native(k) for k in hosts]
    write('summary.csv',runs[0][0]+runs[1][0])
    write('paired.csv',runs[0][1]+runs[1][1])
    write('check.csv',[check(k) for k in hosts])
    runs = [follow(k) for k in hosts]
    write('follow-summary.csv',runs[0][0]+runs[1][0])
    write('follow-paired.csv',runs[0][1]+runs[1][1])
    gpu()
    if args.compare:
        crosscheck('primary',16)
        crosscheck('follow',20)
