"""Choose rotations on the calibration windows using complete causal LM loss."""
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx.utils import tree_flatten
from common import L,EMBED,panel,write
from runtime import from_cache
from convert import export

def loss(m,cal):
    ids=mx.array(cal[:,:-1])
    targets=mx.array(cal[:,1:].copy().reshape(-1))
    h=m.model(ids).reshape(len(targets),-1)
    values=[]
    for i in range(0,len(targets),128):
        scores=m.model.embed_tokens.as_linear(h[i:i+128]).astype(mx.float32)
        values.append(mx.logsumexp(scores,axis=1)-scores[mx.arange(len(scores)),targets[i:i+128]])
        mx.eval(values[-1])
    result=mx.mean(mx.concatenate(values)).item()
    if not np.isfinite(result):raise ValueError('invalid calibration')
    return result

def choose(grid,cal):
    start=time.monotonic()
    inc,alt=from_cache('scaled'),from_cache(grid)
    history=[]
    current=loss(inc,cal)
    keep=[]
    for i in range(L):
        prev=inc.layers[i]
        inc.layers[i]=alt.layers[i]
        trial=loss(inc,cal)
        accept=(current-trial)>0.0001
        history.append(dict(grid=grid,block=i,scaled=current,rotation=trial,chosen=grid if accept else 'scaled'))
        if accept:
            current=trial
            keep.append(i)
        else:
            inc.layers[i]=prev
        if i%7==6:print(grid,i+1,round(current,5),keep,round(time.monotonic()-start,1),flush=True)
    # Copy only checkpoint tensors, excluding any cached trigonometric arrays.
    weights=mx.load('scaled/model.safetensors')
    alt_weights=mx.load(grid+'/model.safetensors')
    for key in weights:
        if key.startswith('model.layers.') and int(key.split('.')[2]) in keep:
            weights[key]=alt_weights[key]
    params=dict(tree_flatten(inc.parameters()))
    if not mx.all(mx.stack([mx.array_equal(v,params[k]) for k,v in weights.items()
                            if not k.startswith(EMBED+'.')])).item():raise ValueError('wrong blocks')
    row=export(grid+'_guided',weights)
    return row,history

def main():
    rows=[]
    history=[]
    for grid in ('even','atlas'):
        model,steps=choose(grid,panel('cal'))
        rows.append(model)
        history.extend(steps)
        mx.clear_cache()
    write('guided-interchange.csv',rows)
    write('selection-blocks.csv',history)

if __name__=='__main__':main()
