"""Evaluate the conversion using MLX. Choose only on AX validation windows."""
import argparse, csv, json
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3 import Model,ModelArgs
from quality import read, score
from common import G, panel, write, digest
from build import BASE,NAMES,private_panel

CONTROLS = ('plain','scaled','even_guided')

def load_model(k):
    if not k.startswith('plain-'):
        return read(k)
    cfg = ModelArgs.from_dict(json.loads(Path('original/config.json').read_text()))
    m = Model(cfg)
    nn.quantize(m,group_size=G,bits=4)
    m.load_weights(list(mx.load(f'cache/{k}.safetensors').items()),strict=True)
    m.eval()
    mx.eval(m.parameters())
    return m

def selected():
    with open('choice.csv') as f:
        row, = csv.DictReader(f)
    best = row['method']
    if best not in NAMES or digest('cache/'+best+'.safetensors')!=row['sha256']:
        raise ValueError('choice drift')
    return best

def evaluate(split):
    validation = split=='check'
    best = None if validation else selected()
    names = ('bf16',*CONTROLS,BASE,*NAMES)
    if not validation:
        names += ('local3',) + tuple(k+'-'+best for k in CONTROLS)
    ids = private_panel(split) if split=='fresh' else panel(split)
    results,summary,windows = {},[],[]
    for name in names:
        model = load_model(name)
        r = results[name] = score(model,ids)
        del model
        mean = r[:,:,0].mean()
        row = dict(method=name,windows=len(r),targets=r.shape[0]*r.shape[1],
                   correct=int(r[:,:,1].sum()),top1=r[:,:,1].mean(),mean_nll=mean,
                   perplexity=np.exp(mean),top1_changes_vs_bf16=int((r[:,:,2]!=results['bf16'][:,:,2]).sum()))
        summary.append(row)
        print(split,name,round(mean,6),round(row['perplexity'],5),row['correct'],flush=True)
        for i,window in enumerate(r):
            windows.append(dict(method=name,window=i,correct=int(window[:,1].sum()),
                                mean_nll=window[:,0].mean()))
        mx.clear_cache()
    if validation:
        best = min(NAMES,key=lambda k:results[k][:,:,0].mean())
        write('choice.csv',[dict(method=best,sha256=digest('cache/'+best+'.safetensors'),
               mean_validation_nll=results[best][:,:,0].mean())])
        print('frozen',best,flush=True)
    draws = np.random.default_rng(20261221).integers(0,len(ids),size=(10000,len(ids)))
    pairs = []
    comparisons = [(best,k) for k in names if k!=best]
    comparisons += [(a,BASE) for a in NAMES if a!=best]
    if not validation:
        comparisons += [(k+'-'+best,k) for k in CONTROLS]
    for method,control in comparisons:
        for i,k in enumerate(['nats_per_target','accuracy']):
            diff = (results[method][:,:,i]-results[control][:,:,i]).mean(axis=1)
            lo,hi = np.quantile(diff[draws].mean(1),[.025,.975])
            pairs.append(dict(method=method,control=control,metric=k,difference=diff.mean(),low=lo,high=hi))
    write(split+'-quality.csv',summary)
    write(split+'-windows.csv',windows)
    write(split+'-paired.csv',pairs)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('split',choices=['check','fresh','test'])
    evaluate(p.parse_args().split)
