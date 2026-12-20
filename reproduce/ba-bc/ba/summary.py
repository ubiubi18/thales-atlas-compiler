"""Summarize BA's frozen panel scores and per-window paired timings."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).parent/'results'


def read(path):
    with (ROOT/path).open() as f:
        return list(csv.DictReader(f))


def write(path, records):
    with (ROOT/path).open('w',newline='') as f:
        out = csv.DictWriter(f, fieldnames=records[0],lineterminator='\n')
        out.writeheader()
        out.writerows(records)


def main():
    report, contrasts = [], []
    for group,n,m in [('trials',256,15),('cut',192,8),('pack',192,8)]:
        rng = np.random.default_rng(1285)
        ids = rng.integers(n,size=(10000,n))
        clocks = rng.integers(n-1,size=(10000,n-1))
        verified = read('agreement.csv' if group=='trials' else 'cut-agreement.csv')
        if len(verified)!=2 or len(set(r['sha256'] for r in verified))!=1 or any(
                int(r['choices'])!=n*64*m or int(r['mismatches']) for r in verified):
            raise ValueError('verification')
        for host in ('m1','pi4'):
            obs = read(host+'-'+group+'.csv')
            if group=='pack':
                direct = read(host+'-cut.csv')
                if [{k:v for k,v in row.items() if k!='head_ns'} for row in obs] != [
                        {k:v for k,v in row.items() if k!='head_ns'} for row in direct]:
                    raise ValueError('packing changed choices or counts')
            names = list(dict.fromkeys(r['method'] for r in obs))
            if len(names)!=m or len(obs)!=m*n:
                raise ValueError('observations')
            times, hits = {}, {}
            for name in names:
                rows = [r for r in obs if r['method']==name]
                if [int(r['window']) for r in rows] != list(range(n)):
                    raise ValueError('window order')
                ns = np.array([int(r['head_ns']) for r in rows])
                counts = np.array([int(r['matched']) for r in rows])
                if ns[0]!=0 or ns[1:].min()<=0 or counts.min()<0 or counts.max()>64:
                    raise ValueError('timing or count')
                if name=='full' and counts.sum()!=n*64:
                    raise ValueError('full head')
                hits[name],times[name] = counts,ns[1:]
                exact = sum(int(r['exact']) for r in rows)/(n*64) if group!='trials' else ''
                report.append(dict(panel=group,host=host,method=name,positions=n*64,
                                   matches=int(counts.sum()),agreement_pct=round(100*counts.mean()/64,5),
                                   mean_us=round(times[name].mean()/64000,5),
                                   mean_full_rows=round(exact,4) if exact!='' else exact))
            for base in ('prior4096','static4096','static512','first32','pca32'):
                if base not in names:
                    continue
                for name in names:
                    if name==base:
                        continue
                    d = (hits[name]-hits[base])*(100/64)
                    low,high = np.quantile(d[ids].mean(axis=1),[.025,.975])
                    ratios = np.log(times[base]/times[name])
                    lo,hi = np.exp(np.quantile(ratios[clocks].mean(axis=1),[.025,.975]))
                    contrasts.append(dict(panel=group,host=host,method=name,baseline=base,
                                          delta_pp=round(d.mean(),5),pp_lo=round(low,5),pp_hi=round(high,5),
                                          speedup=round(np.exp(ratios.mean()),5),speed_lo=round(lo,5),
                                          speed_hi=round(hi,5),faster=int((ratios>0).sum()),windows=n-1))
    write('summary.csv',report)
    write('paired.csv',contrasts)


if __name__ == '__main__':
    main()
