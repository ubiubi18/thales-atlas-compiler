"""Fresh-context WikiText evaluation. Use validation to develop the method before testing."""
import argparse
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_lm import load
from common import NAMES,panel,write
from runtime import from_cache

def read(name):
    if name=='bf16':return load('original')[0]
    return from_cache(name)

def score(model,ids):
    results=[]
    for row in ids:
        x=mx.array(row)
        z=model(x[None,:-1])[0].astype(mx.float32)
        loss=mx.logsumexp(z,axis=1)-z[mx.arange(len(row)-1),x[1:]]
        pred=mx.argmax(z,axis=1)
        mx.eval(loss,pred)
        results.append(np.stack([np.array(loss),np.array(pred)==row[1:],np.array(pred)],axis=1))
    output=np.stack(results)
    if not np.isfinite(output).all():raise ValueError('nonfinite logits')
    return output

def main(split,guided):
    ids=panel(split)
    results={}
    rows=[]
    for name in ('bf16',)+NAMES+(('even_guided','atlas_guided') if guided else ()):
        model=read(name)
        r=results[name]=score(model,ids)
        del model
        mean=r[:,:,0].mean()
        row=dict(method=name,windows=len(r),targets=r.shape[0]*r.shape[1],correct=int(r[:,:,1].sum()),
             top1=r[:,:,1].mean(),mean_nll=mean,perplexity=np.exp(mean),
             top1_changes_vs_bf16=int((r[:,:,2]!=results['bf16'][:,:,2]).sum()))
        rows.append(row)
        print(row,flush=True)
        mx.clear_cache()
    write(split+'-quality.csv',rows)
    draws=np.random.default_rng(20261220).integers(0,len(ids),size=(10000,len(ids)))
    pairs=[]
    comparisons=[('atlas','plain'),('atlas','scaled'),('atlas','even'),
                 ('even','scaled'),('scaled','plain')]
    if guided:
        comparisons.extend([('atlas_guided',k) for k in ('plain','scaled','atlas','even_guided')])
    for method,control in comparisons:
        for i,k in enumerate(['nats_per_target','accuracy']):
            diff=(results[method][:,:,i]-results[control][:,:,i]).mean(axis=1)
            lo,hi=np.quantile(diff[draws].mean(1),[.025,.975])
            pairs.append(dict(method=method,control=control,metric=k,difference=diff.mean(),low=lo,high=hi))
    write(split+'-paired.csv',pairs)
    write(split+'-windows.csv',[dict(method=k,window=i,correct=int(row[:,1].sum()),mean_nll=row[:,0].mean())
                 for k,r in results.items() for i,row in enumerate(r)])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=['check','test'])
    p.add_argument('--guided',action='store_true')
    args=p.parse_args()
    main(args.split,args.guided)
