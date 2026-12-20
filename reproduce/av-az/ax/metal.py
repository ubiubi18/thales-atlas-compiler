"""Time warmed MLX greedy generation, one prompt at a time."""
from statistics import median, geometric_mean
from time import perf_counter_ns
import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache
from quality import read
from common import NAMES,panel,write

METHODS=('bf16',)+NAMES+('even_guided','atlas_guided')
STEPS=32

def generate(m,prompt):
    begin=perf_counter_ns()
    cache=make_prompt_cache(m)
    x=prompt
    # Fixed duration. Continue even if an end-of-sequence token is selected.
    for j in range(STEPS):
        z=m(x,cache=cache)
        x=mx.argmax(z[:,-1,:],axis=-1)[:,None]
        mx.eval(x)
        if j==0:first=perf_counter_ns()
    end=perf_counter_ns()
    return (first-begin)*1.e-6,(end-first)*1.e-6

def main():
    models={name:read(name) for name in METHODS}
    rows=[]
    order=[0,1,6,2,5,3,4]
    for i,window in enumerate(panel('bench')[:15]):
        prompt=mx.array(window[None,:])
        mx.eval(prompt)
        seq=order if i<=7 else list(reversed(order))
        for j,k in enumerate(seq):
            name=METHODS[(k+max(i-1,0))%7]
            first,decode=generate(models[name],prompt)
            rows.append(dict(window=i,order=j,method=name,prompt=prompt.size,generated=STEPS,
                     first_ms=first,decode_ms=decode,total_ms=first+decode))
        print('window',i,flush=True)
    write('metal.csv',rows)
    summary=[]
    def values(k,field):
        return [r[field] for r in rows if r['window'] and r['method']==k]
    for method in METHODS:
        if sorted(values(method,'order'))!=sorted(list(range(7))*2):raise ValueError('imbalance')
        entry={'method':method,'trials':14,'median_first_ms':median(values(method,'first_ms')),
          'median_decode_tps':median(1000*(STEPS-1)/v for v in values(method,'decode_ms')),
          'median_total_ms':median(values(method,'total_ms'))}
        for metric in ('total_ms','decode_ms'):
            ratios=[a/b for a,b in zip(values('plain',metric),values(method,metric),strict=True)]
            entry[metric+'_vs_plain']=geometric_mean(ratios)
            entry[metric+'_wins']=sum(r>1 for r in ratios)
        summary.append(entry)
    write('metal-summary.csv',summary)

if __name__=='__main__':main()
