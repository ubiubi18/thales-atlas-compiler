"""Check the upstream MLX loader, then freeze and strictly reload its packed tensors."""
import json, time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm import load as load_mlx
from mlx_lm.models.qwen3 import Model,ModelArgs
from paroquant.inference.backends.mlx.load import load as load_paro, _patch_quantized_layers
from paroquant.inference.backends.mlx.modules import RotateQuantizedLinear
from common import G,EMBED,PROJ,NAMES,L,panel,digest,write

def cache(name):
    return Path('cache')/(name+'.safetensors')

def from_cache(name,promote=False):
    weights=mx.load(str(cache(name)))
    cfg=ModelArgs.from_dict(json.loads(Path('original/config.json').read_text()))
    m=Model(cfg)
    if name!='plain':
        _patch_quantized_layers(m,weights,4,G)
        nn.quantize(m,group_size=G,bits=4,class_predicate=lambda p,op:p==EMBED)
    else:
        nn.quantize(m,group_size=G,bits=4)
    if promote:
        weights={k:v.astype(mx.float32) if v.dtype==mx.float16 else v for k,v in weights.items()}
    m.load_weights(list(weights.items()),strict=True)
    m.eval()
    mx.eval(m.parameters())
    return m

def check(name):
    start=time.monotonic()
    if name=='plain':m,t=load_mlx(name)
    else:
        m,t,vision=load_paro(name,force_text=True)
        if vision:raise ValueError('text model required')
    load_ms=(time.monotonic()-start)*1000
    if t.eos_token_id!=151643:raise ValueError('tokenizer')
    raw=mx.load(name+'/model.safetensors')
    packed=dict(tree_flatten(m.parameters()))
    if name!='plain':
        dense=raw.pop(EMBED+'.weight')
        for k,v in zip(('weight','scales','biases'),mx.quantize(dense,group_size=G,bits=4),strict=True):
            raw[EMBED+'.'+k]=v
    # The upstream loader uses strict=False. Independently enforce complete equality.
    if raw.keys()!=packed.keys():raise ValueError('key mismatch')
    equal=[]
    for k,v in packed.items():
        w=raw[k]
        if w.dtype!=v.dtype or w.shape!=v.shape:raise ValueError('type mismatch '+k)
        equal.append(mx.array_equal(w,v))
    if not mx.all(mx.stack(equal)).item():raise ValueError('changed model parameter')
    expect=nn.QuantizedLinear if name=='plain' else RotateQuantizedLinear
    for layer in m.layers:
        for key in PROJ:
            kind,leaf=key.split('.')
            if not isinstance(getattr(getattr(layer,kind),leaf),expect):raise ValueError('missing map')
    if len(m.layers)!=L:raise ValueError('block count')
    path=cache(name)
    path.parent.mkdir(exist_ok=True)
    mx.save_safetensors(str(path),packed,metadata={'format':'mlx'})
    again=from_cache(name)
    peak=0
    count=0
    # Exercise the single-row and tiled rotation kernels on real token windows.
    ids=panel('check')
    for n in (1,4,7,32,128):
        x=mx.array(ids[:1,:n])
        a,b=m(x),again(x)
        delta=mx.max(mx.abs(a.astype(mx.float32)-b.astype(mx.float32))).item()
        if not np.isfinite(delta) or delta!=0:raise ValueError(f'cache mismatch {delta}')
        peak=max(peak,delta)
        count+=a.size
    aux=0
    if name!='plain':
        for _,op in m.named_modules():
            if isinstance(op,RotateQuantizedLinear):
                # _scales_flat is a view of channel_scales.
                aux+=sum(a.nbytes for a in (op._packed_pairs,op._cos,op._sin))
    return dict(method=name,maps=L*len(PROJ),verified_tensors=len(packed),
           parameter_bytes=sum(v.nbytes for v in packed.values()),rotation_cache_bytes=aux,
           packed_file_bytes=path.stat().st_size,checked_logits=count,max_logit_error=peak,
           first_load_ms=load_ms,sha256=digest(path))

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--guided',action='store_true')
    guided=parser.parse_args().guided
    rows=[]
    for name in (('even_guided','atlas_guided') if guided else NAMES):
        row=check(name)
        print(row,flush=True)
        rows.append(row)
        mx.clear_cache()
    write('guided-runtime.csv' if guided else 'runtime.csv',rows)
