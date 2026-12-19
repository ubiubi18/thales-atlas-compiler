"""One choice per host using the geometric mean of paired time ratios across both shapes."""
from collections import defaultdict
import csv, sys
from statistics import median, geometric_mean

def ranking(rows):
    runs=defaultdict(dict)
    for r in rows:
        key=r['matrix'],int(r['sample']),int(r['round'])
        assert r['exact']=='1' and r['variant'] not in runs[key]
        runs[key][r['variant']]=float(r['ms'])
    tags=set(next(iter(runs.values())))
    assert all(set(v)==tags for v in runs.values())
    def score(name):
        return geometric_mean(median(v['ag']/v[name] for k,v in runs.items() if k[0]==shape)
                              for shape in ('gate','down'))
    return sorted(((score(name),name) for name in tags),reverse=True)

if __name__=="__main__":
    with open(sys.argv[1]) as f:rows=list(csv.DictReader(f))
    assert len(rows) in (9*32,13*32)
    print(next(name for _,name in ranking(rows) if name not in ("ag","stock")))
