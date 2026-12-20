"""Verify complete methods, paired orders, sizes and precision. Print comparable timings."""
from pathlib import Path
import csv
import sys
from statistics import median, geometric_mean

if not __debug__:
    raise SystemExit("Run without -O")

def load(path):
    host=Path(path).stem
    assert host in ('pi4','m1')
    with open(path) as f:
        rows=iter(csv.DictReader(f))
        for name,n,nrows in [('gate',1024,3072),('down',3072,1024),('head',1024,151936)]:
            methods=['dot','thales']
            if host=='m1' and name!='head': methods.append('fastpath64')
            if host=='pi4' and name=='head': methods.append('pr33374')
            for batch in range(1,9):
                records={m:[] for m in methods}
                orders=[]
                for trial in range(-1,6):
                    order=[]
                    for j in range(len(methods)):
                        r=next(rows)
                        m=r['method']
                        order.append(m)
                        assert r['matrix']==name and [int(r[k]) for k in
                            ('width','rows','batch','trial','order','repeats','outputs')]==[
                              n,nrows,batch,trial,j,1 if name=='head' else 6,nrows*batch]
                        assert float(r['ms'])>0 and 0<=int(r['top_row_changes'])<=batch
                        if m in ('dot','thales'):
                            assert all(float(r[k])==0 for k in
                                ('repack_bytes','panel_bytes','repack_ms','bit_diff','max_abs','rmse','top_row_changes'))
                        else:
                            assert int(r['repack_bytes'])==nrows*(n//256)*(176 if name=='head' else 136)
                            assert int(r['panel_bytes'])==2*(n//256)*1168 and float(r['repack_ms'])>0
                            assert 0<=float(r['max_abs'])<1e-3
                        if trial>=0: records[m].append(r)
                    assert sorted(order)==sorted(methods)
                    if trial>=0: orders.append(tuple(order))
                assert len(set(orders))==(6 if len(methods)==3 else 2)
                for m in methods:
                    assert [sum(o[j]==m for o in orders) for j in range(len(methods))]==[6//len(methods)]*len(methods)
                for baseline in (m for m in methods if m!='thales'):
                    a,b=records[baseline],records['thales']
                    ratios=[float(x['ms'])/float(y['ms']) for x,y in zip(a,b,strict=True)]
                    yield [host,name,batch,baseline,median(float(x['ms']) for x in a),
                           median(float(y['ms']) for y in b),geometric_mean(ratios),sum(v>1 for v in ratios),
                           median(float(x['repack_ms']) for x in a),int(a[0]['repack_bytes']),
                           int(a[0]['panel_bytes']),max(int(x['bit_diff']) for x in a),
                           max(float(x['max_abs']) for x in a),max(int(x['top_row_changes']) for x in a),
                           sum(int(y['outputs']) for y in b)]
        assert next(rows,None) is None

w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('host matrix batch baseline baseline_ms thales_ms paired_ratio wins_of_six pack_ms packed_bytes panel_bytes baseline_bit_diff baseline_max_abs baseline_top_row_changes checked_per_method'.split())
for p in sys.argv[1:]:
    for row in load(p): w.writerow([f'{x:.9g}' if isinstance(x,float) else x for x in row])
