"""Audit raw llama-bench JSON and summarize the same CPU build on each host."""
from pathlib import Path
import math
import csv
import json
from statistics import median,mean
import sys

def checked(p,tag,combo):
    data=json.loads(p.read_bytes())
    shapes=set()
    for r in data:
        assert r['build_commit'].startswith('ef5421c') and r['build_number']==13467
        assert r['model_filename']==tag+'.gguf' and r['model_n_params']==596049920
        assert r['n_gpu_layers']==0 and r['devices']=='none'
        assert r['no_kv_offload'] and r['no_op_offload'] and r['repack']
        assert r['n_batch']==2048 and r['n_ubatch']==512
        assert r['type_k']==r['type_v']=='f16'
        assert len(r['samples_ns'])==len(r['samples_ts'])==(3 if combo else 5)
        thread,prompt,gen=r['n_threads'],r['n_prompt'],r['n_gen']
        shape=thread,prompt,gen
        assert shape not in shapes
        shapes.add(shape)
        ts=[1e9*(prompt+gen)/ns for ns in r['samples_ns']]
        assert abs(mean(ts)-r['avg_ts'])<.00001
        assert all(abs(a-b)<.001 for a,b in zip(ts,r['samples_ts'],strict=True))
    assert shapes==({(2,64,128),(2,512,128)} if combo else
                    {(t,p,n) for t in (1,2,3) for p,n in [(512,0),(0,128)]})
    return data


def summarize(root):
    host=root.name
    rows={}
    for model in ('arm','compact'):
        for r in checked(root/(model+'.json'),model,False):
            rows[r['n_threads'],r['n_prompt'],r['n_gen'],model]=r
    for t,p,n in sorted(k[:3] for k in rows if k[-1]=='arm'):
        a,b=[rows[t,p,n,model]['avg_ts'] for model in ('arm','compact')]
        yield [host,t,p,n,'mean_tokens_per_second',5,a,b,b/a]
    all_ns={}
    for i,model in enumerate(('compact','arm','arm','compact'),1):
        for r in checked(root/f'combined-{i}-{model}.json',model,True):
            all_ns.setdefault((r['n_prompt'],model),[]).extend(r['samples_ns'])
    for p in (64,512):
        a,b=[median(all_ns[p,model])/1e9 for model in ('arm','compact')]
        yield [host,2,p,128,'median_elapsed_seconds',6,a,b,a/b]


if __name__=='__main__':
    if not __debug__: raise SystemExit('Use ordinary Python')
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow(['host','threads','prompt','generation','statistic','n','arm','compact','compact_rate_ratio'])
    for path in sys.argv[1:]:
        for row in summarize(Path(path)):
            w.writerow([round(x,7) if isinstance(x,float) else x for x in row])
