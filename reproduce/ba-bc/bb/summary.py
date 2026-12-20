"""Audit the recorded CSVs without model files. --compare checks private CPU outputs."""
import argparse, csv
from statistics import median, geometric_mean
import numpy as np
from common import write, L, PROJ

def read(name):
    with open(name+'.csv') as f:
        return list(csv.DictReader(f))

def matrices():
    out = []
    expected = {f'model.layers.{i}.{p}' for i in range(L) for p in PROJ}
    for model in ('atlas_guided','matched','plain','scaled','even_guided'):
        records = read(model+'-matrices')
        models = read(model+'-models')
        labels = list(dict.fromkeys(r['method'] for r in records))
        if len(labels)!=len(models)+1:
            raise ValueError('model inventory')
        base = {}
        for label in labels:
            rows = [r for r in records if r['method']==label]
            if len(rows)!=196 or {r['matrix'] for r in rows}!=expected:
                raise ValueError('projection coverage')
            def total(key):
                return sum(float(r[key]) for r in rows)
            a = {k:total(k) for k in ('fit','fit_diagonal','probe','probe_diagonal')}
            if label=='initial':
                base = a
            weights = int(total('weights'))
            if weights!=440401920:
                raise ValueError('incomplete coverage')
            changed = int(total('changed'))
            out.append(dict(conversion=model,method=label,weights=weights,changed=changed,
                  fraction=changed/weights,**a,probe_cross=a['probe']-a['probe_diagonal'],
                  **{k+'_ratio':a[k]/base[k] for k in a}))
    write('errors.csv',out)

def cpu(compare):
    names = [r['method'] for r in read('oracle')]
    trials = {}
    report = []
    for host in ('m1','pi4'):
        data = read(host+'-cpu')
        trials[host] = [(int(r['window']),r['method']) for r in data]
        check = read(host+'-verify')
        if len(data)!=21 or len(check)!=24:
            raise ValueError('incomplete run')
        for i in range(7):
            block = data[i*3:i*3+3]
            if {r['method'] for r in block}!=set(names) or any(
               [int(r[k]) for k in ('window','order','prompt','generated')]!=[i,j,8,16]
               for j,r in enumerate(block)):
                raise ValueError('invalid trial')
        def column(name,key):
            return [float(r[key]) for r in data if r['method']==name and int(r['window'])]
        for name in names:
            rows = [r for r in check if r['method']==name]
            if [int(r['window']) for r in rows]!=list(range(8)) or any(int(r['targets'])!=32 for r in rows):
                raise ValueError('verification panel')
            if sorted(column(name,'order'))!=[0,0,1,1,2,2]:
                raise ValueError('unbalanced workload')
            row = dict(host=host,method=name,targets=256,correct=sum(int(r['correct']) for r in rows),
               mismatches=sum(int(r['top1_differences']) for r in rows),
               max_error=max(float(r['max_nll_error']) for r in rows),trials=6,
               first_ms=median(column(name,'first_ms')),decode_tps=median(15000/t for t in column(name,'decode_ms')),
               total_ms=median(column(name,'total_ms')))
            for field in ('total_ms','decode_ms'):
                ratios = [a/b for a,b in zip(column(names[0],field),column(name,field),strict=True)]
                row[field+'_speedup'] = geometric_mean(ratios)
                row[field+'_wins'] = sum(a>1 for a in ratios)
            report.append(row)
    if trials['m1']!=trials['pi4']:
        raise ValueError('host order differs')
    write('cpu-summary.csv',report)
    if compare:
        m,p = [np.fromfile(host+'-private.u32','<u4').reshape(21,16) for host in ('m1','pi4')]
        if max(m.max(),p.max())>=151936:
            raise ValueError('invalid outputs')
        rows = []
        for name in names:
            ix = [w>0 and method==name for w,method in trials['m1']]
            delta = m[ix]!=p[ix]
            rows.append(dict(method=name,tokens=delta.size,token_differences=int(delta.sum()),
                             sequence_differences=int(delta.any(1).sum())))
        write('cpu-agreement.csv',rows)

def speed_intervals():
    results = []
    for host,path,n in [('m1-cpu','m1-cpu',6),('pi4-cpu','pi4-cpu',6),('m1-metal','metal-trials',24)]:
        trials = read(path)
        keys = list(dict.fromkeys(r['method'] for r in trials))
        if len(keys)!=(6 if n==24 else 3) or len(trials)!=(n+1)*len(keys):
            raise ValueError('timing inventory')
        draws = np.random.default_rng(20261222).integers(0,n,size=(10000,n))
        def values(name,field):
            rows = [r for r in trials if int(r['window']) and r['method']==name]
            if [int(r['window']) for r in rows]!=list(range(1,n+1)):
                raise ValueError('pairing')
            return np.asarray([float(r[field]) for r in rows])
        for method in keys:
            if method=='atlas_guided':
                continue
            for field in ('decode_ms','total_ms'):
                diff = np.log(values('atlas_guided',field)/values(method,field))
                lo,hi = np.exp(np.quantile(diff[draws].mean(1),[.025,.975]))
                results.append(dict(host=host,method=method,control='atlas_guided',metric=field,
                  trials=n,speedup=np.exp(diff.mean()),low=lo,high=hi,wins=int((diff>0).sum())))
    write('timing-paired.csv',results)

def shared():
    rows = read('confirm-windows')
    winners = [r for r in rows if r['method']=='tied']
    controls = read('shared-windows')
    draws = np.random.default_rng(20261222).integers(0,128,size=(10000,128))
    paired = []
    for model in read('shared-quality'):
        k = model['body']
        matches = [r for r in controls if r['body']==k]
        if [int(r['window']) for r in matches] != list(range(128)):
            raise ValueError('control windows')
        for metric,scale in [('mean_nll',1),('correct',128)]:
            delta = np.asarray([float(a[metric])-float(b[metric])
                                for a,b in zip(winners,matches,strict=True)])/scale
            lo,hi = np.quantile(delta[draws].mean(1),[.025,.975])
            paired.append(dict(method='tied',control=k,metric='accuracy' if scale>1 else 'nats_per_target',
                               difference=delta.mean(),low=lo,high=hi))
    write('shared-paired.csv',paired)

def audit():
    for split,count,methods in [('check',32,11),('fresh',128,15),('test',128,15),('confirm',128,5),('shared',128,4)]:
        summary = read(split+'-quality')
        windows = read(split+'-windows')
        if len(summary)!=methods:
            raise ValueError('wrong model count')
        for r in summary:
            key = 'body' if split=='shared' else 'method'
            group = [w for w in windows if w[key]==r[key]]
            if [int(w['window']) for w in group]!=list(range(count)):
                raise ValueError('window coverage')
            nll = np.mean([float(w['mean_nll']) for w in group])
            if (not np.isclose(nll,float(r['mean_nll']),atol=1.e-10,rtol=0) or
                not np.isclose(np.exp(nll),float(r['perplexity']),atol=1.e-10,rtol=0) or
                sum(int(w['correct']) for w in group)!=int(r['correct']) or int(r['targets'])!=count*128):
                raise ValueError('summary mismatch')
    tied = []
    for host in ('m1','pi4'):
        group = read(host+'-tied-verify')
        if [int(r['window']) for r in group]!=list(range(8)) or any(
                r['method']!='tied' or r['targets']!='32' for r in group):
            raise ValueError('tied panel')
        tied.append(dict(host=host,targets=256,correct=sum(int(r['correct']) for r in group),
                    mismatches=sum(int(r['top1_differences']) for r in group),
                    max_error=max(float(r['max_nll_error']) for r in group)))
    write('tied-cpu.csv',tied)
    print('checked quality summaries and CPU trial coverage')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--compare',action='store_true')
    matrices()
    shared()
    speed_intervals()
    cpu(p.parse_args().compare)
    audit()
