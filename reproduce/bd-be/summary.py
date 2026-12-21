"""Verify the frozen cross-device panels before publishing numerical aggregates."""
import argparse
import csv
from pathlib import Path
import numpy as np
from common import write, digest

HOSTS = ('m1','pi4')
METHODS = ('exact','copy','wide','small_full','small','tiny')


def table(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def col(rows,key,dtype=float):
    a = np.array([r[key] for r in rows],dtype=dtype)
    if not np.isfinite(a).all():
        raise ValueError(key)
    return a


def require(ok, label):
    if not ok:
        raise ValueError(label)


def checks(host, label, count):
    file = f'{host}-{label}.u32'
    a = np.fromfile(file,'<u4')
    require(len(a)==count and a.max()<151936 and Path(file).stat().st_size==4*count, file)
    return a


def agreement(label, count, warmup=0):
    a,b = [checks(h,label,count+warmup)[warmup:] for h in HOSTS]
    return dict(panel=label,targets=len(a),differences=int((a!=b).sum()))


def resources(rows):
    reads, swapped = [col(rows,k,int) for k in ('read_bytes','host_swapout_pages')]
    return dict(peak_rss_kib=col(rows,'peak_rss_kib',int).max(),
                major_faults=col(rows,'major_faults',int).sum(),
                read_bytes=reads.sum() if reads.min()>=0 else -1,
                host_swapout_pages=swapped.sum() if swapped.min()>=0 else -1,
                min_available_kib=col(rows,'available_kib',int).min())


def quality():
    rows, same = [], []
    for m in ['atlas_guided','tied']:
        same.append(agreement(m,256))
        ref, = table(m+'-oracle.csv')
        require(ref['file_sha256']==table('atlas-model.csv' if m=='atlas_guided'
                    else 'tied-choice.csv')[0]['sha256'],'checkpoint identity')
        for h in HOSTS:
            r = table(f'{h}-{m}.csv')
            require([int(t['window']) for t in r]==list(range(8)) and
                    all(t['method']==m and int(t['targets'])==32 for t in r), 'native coverage')
            gap = col(r,'max_nll_error').max()
            differences = col(r,'top1_differences',int).sum()
            pred = checks(h,m,256)
            expected = np.fromfile(m+'.ref',dtype='<u4',count=256)
            ids = np.fromfile('verify.u32',dtype='<u4').reshape(8,33)
            hits = int((pred.reshape(8,32)==ids[:,1:]).sum())
            require((pred!=expected).sum()==differences and hits==col(r,'correct',int).sum()
                    and gap<.005, 'native choices or NLL')
            rows.append(dict(host=h,method=m,targets=len(pred),correct=hits,
                  mean_nll=col(r,'mean_nll').mean(),top1_differences=differences,
                  max_nll_error=gap,total_ms=col(r,'total_ms').sum(),**resources(r)))
    write('native.csv',rows)
    write('native-agreement.csv',same)
    qual = table('quality.csv')
    windows = table('windows.csv')
    require(len(qual)==33 and len(windows)==11*256,'quality coverage')
    for r in qual:
        w = [s for s in windows if s['method']==r['method'] and
             (s['panel']==r['panel'] or r['panel']=='pooled')]
        require(len(w)==int(r['windows']) and len(w)*128==int(r['targets']) and
                np.isclose(col(w,'mean_nll').mean(),float(r['mean_nll']),atol=1.e-10,rtol=0) and
                np.isclose(np.exp(col(w,'mean_nll').mean()),float(r['perplexity'])) and
                col(w,'correct',int).sum()==int(r['correct']), 'window totals')
    errors = []
    for grid in ('atlas','even','plain'):
        logs = table(grid+'-matrices.csv')
        body = [r for r in logs if r['matrix']!='model.embed_tokens']
        for key, group in [('body',body),('vocabulary',[r for r in logs if r not in body])]:
            if not group:
                continue
            out = {k:col(group,k,int if k in ('codes','changed') else float).sum()
                   for k in ('codes','changed','initial','probe','initial_diagonal','probe_diagonal')}
            errors.append(dict(grid=grid,part=key,matrices=len(group),**out))
    write('residuals.csv',errors)


def bench():
    summary, paired, verified, costs = [], [], [], []
    draws = np.random.default_rng(20261225).integers(0,24,(10000,24))
    for h in HOSTS:
        check = table(h+'-check.csv')
        for key in ('two_single','pair'):
            part = [r for r in check if r['method']==key]
            require(len(part)==8 and col(part,'unequal',int).sum()==0
                    and col(part,'changed',int).sum()==0,'causal check')
            verified.append(dict(host=h,method=key,comparisons=col(part,'compared',int).sum(),
                     unequal=0,top1_differences=0,median_ms=np.median(col(part,'milliseconds'))))
        trials = table(h+'-trials.csv')
        usage = table(h+'-usage.csv')
        require(len(usage)==len(trials)==25*len(METHODS),'trial count')
        for a,b in zip(trials,usage,strict=True):
            require(all(a[key]==b[key] for key in ('window','method','order')), 'usage join')
            require(int(a['calls'])+int(a['accepted'])==int(a['generated'])==32 and
                    int(a['pairs'])==int(a['drafts'])-int(a['skips'])+int(a['copies']) and
                    int(a['accepted'])<=int(a['pairs']) and int(a['prompt'])==12 and
                    0<float(a['prefill_ms'])<float(a['first_ms'])<float(a['total_ms']), 'accounting')
        times = {}
        for m in METHODS:
            rows = [r for r in trials if r['method']==m]
            require(col(rows,'window',int).tolist()==list(range(25)), 'prompt order')
            rows = rows[1:]
            require(sorted(col(rows,'order',int))==sorted(list(range(6))*4), 'unbalanced order')
            t = times[m] = col(rows,'total_ms')
            count = col(rows,'generated',int).sum()
            stats = {k:col(rows,k,int).sum() for k in
                     ('calls','pairs','accepted','copies','copy_hits','drafts','skips')}
            costs.append(dict(host=h,method=m,**resources([r for r in usage
                         if int(r['window']) and r['method']==m])))
            summary.append(dict(host=h,method=m,windows=len(t),generated=count,**stats,
                        aggregate_tps=1000*count/t.sum(),median_total_ms=np.median(t),
                        median_first_ms=np.median(col(rows,'first_ms')),total_ms=t.sum(),
                        prefill_ms=col(rows,'prefill_ms').sum(),draft_ms=col(rows,'draft_ms').sum(),
                        head_ms=col(rows,'head_ms').sum(),target_ms=col(rows,'target_ms').sum()))
        comparisons = [(m,'exact') for m in METHODS[1:]]
        comparisons += [('small','small_full'),('small','copy'),('small','wide'),
                        ('tiny','wide'),('tiny','copy'),('tiny','small')]
        for name,control in comparisons:
            a,b = times[name],times[control]
            log = np.log(b/a)
            lo,hi = np.exp(np.quantile(log[draws].mean(1),[.025,.975]))
            paired.append(dict(host=h,method=name,control=control,prompts=len(log),
                  won=int((log>0).sum()),wall_ratio=b.sum()/a.sum(),
                  geomean=np.exp(log.mean()),low=lo,high=hi))
    write('target-check.csv',verified)
    write('summary.csv',summary)
    write('timing-pairs.csv',paired)
    write('resources.csv',costs)
    write('agreement.csv',[agreement('reply',24*32,32)])
    files = {'exact':[], 'copy':['policy.txt'],
             'wide':['draft.bin','learned.u16','policy.txt'],
             'small_full':['compact/corrected.q4','policy.txt'],
             'small':['compact/corrected.q4','learned.u16','policy.txt'],
             'tiny':['tiny/corrected.q4','learned.u16','policy.txt']}
    size = lambda f: Path(f).stat().st_size
    base = size('cache/tied.safetensors')+size('cache/tied.idx')
    require(size('learned.u16')==8192,'packed index')
    write('sizes.csv',[dict(method=m,target_plus_offsets=base,
          side_bytes=sum(map(size,paths)),total=base+sum(map(size,paths))) for m,paths in files.items()])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['quality','bench'])
    if p.parse_args().stage=='bench':
        bench()
    else:
        quality()
