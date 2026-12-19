"""Verify the Pi records and calculate medians from matching rounds."""
import csv
from collections import defaultdict
from itertools import permutations, product
from pathlib import Path
from statistics import median
import sys

root=Path('results')

def records(path):
    with (root/path).open() as f:
        rows=list(csv.reader(f,delimiter='\t'))
    assert rows[-1]==['end'],path
    return rows[:-1]

def save(path,header,rows):
    with (root/path).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(header.split())
        w.writerows(rows)

def speed(stage):
    verified={}
    trials=defaultdict(list)
    hashes={}
    order=defaultdict(list)
    for row in records(stage+'.tsv'):
        kind,model,exe=row[:3]
        if kind=='verify':
            assert row[3]=='4861952' and len(row[4])==64 and (model,exe) not in verified
            verified[model,exe]=row[4]
            continue
        assert kind=='trial' and len(row)==15 and row[4:6]==['13','24']
        assert verified[model,exe]==verified[model,'stock']
        assert hashes.setdefault(model,row[12])==row[12]
        assert abs(float(row[9])-23000/float(row[7]))<1e-5
        assert abs(float(row[10])-24000/float(row[8]))<1e-5
        order[int(row[3])].append((model,exe))
        trials[model,exe].append(row)
    assert len(trials)==3 and list(order)==list(range(6))
    assert list(map(tuple,order.values()))==list(permutations(trials))
    rows=[]
    for (model,exe),data in trials.items():
        assert [int(r[3]) for r in data]==list(range(6))
        def values(i):return [float(r[i]) for r in data]
        v=values(9)
        rows.append([model,exe,median(v),min(v),max(v),median(values(10)),median(values(6)),
                     max(values(11))/1024,max(values(13))/1000,min(values(14))/1024])
    save(stage+'-speed.csv','model runner decode_tps min max inclusive_tps first_ms peak_MiB max_C min_available_MiB',rows)
    print(stage,'verified 18 trials',[(s[0],s[1],round(s[2],3)) for s in rows])

def kernels(stage):
    groups=defaultdict(dict)
    checked=set()
    transfer=stage.startswith('W-')
    for row in records(stage+('.tsv' if transfer else '-probe.tsv')):
        if transfer:
            name,width,rows,i,r,local,t=row
            label=f'{name}-{rows}x{width}'
        elif row[0]=='verify':
            _,name,i,rows,mismatch,error=row
            assert mismatch=='0' and float(error)==0
            assert int(rows)==(3072 if name=='up' else 151936)
            checked.add((name,i))
            continue
        else:
            kind,label,i,r,local,t=row
            assert kind=='time' and (label,i) in checked
        key=(int(i),int(r),int(local))
        assert key not in groups[label] and float(t)>0
        groups[label][key]=float(t)
    assert len(groups)==(1 if stage=='V' else 2)
    result=[]
    for label,times in groups.items():
        assert set(times)==set(product(range(4),range(4),range(2)))
        a,b=([times[i,r,k] for i,r in product(range(4),repeat=2)] for k in (0,1))
        result.append([label,len(a),median(a),median(b),median(a)/median(b),sum(x>y for x,y in zip(a,b))])
    save(stage+'-kernels.csv','matrix pairs reference_ms candidate_ms speedup wins',result)
    print(stage,'matrix speedups',[(x[0],round(x[4],3)) for x in result])

def paired_head():
    rows=records('V-paired.tsv')
    assert len(rows)==32
    summary=[]
    for i in range(8):
        chunk=rows[i*4:i*4+4]
        order=['both','head6'] if i%2==0 else ['head6','both']
        assert [x[:3] for x in chunk]==[[str(i),str(j),exe] for j,exe in enumerate(order+order[::-1])]
        assert len({(x[3],x[4],x[-1]) for x in chunk})==1
        assert all(len(x)==12 and abs(float(x[8])-1000*(int(x[4])-1)/float(x[6]))<1e-5 for x in chunk)
        a,b=[sum(float(x[8]) for x in chunk if x[2]==exe)/2 for exe in ['both','head6']]
        summary.append([i,chunk[0][3],chunk[0][4],a,b,b/a])
    save('V-crossover.csv','prompt prompt_tokens emitted_tokens both_tps specialized_tps ratio',summary)
    print('V matched prompts: median ratio',round(median(x[-1] for x in summary),5),
          'wins',sum(x[-1]>1 for x in summary),'of',len(summary))

if __name__=='__main__':
    for stage in sys.argv[1:] or ['U','V','F','W-1.7B','W-4B']:
        if stage in ['U','V','F']:
            speed(stage)
        if stage=='V':
            paired_head()
        if stage!='F':
            kernels(stage)
