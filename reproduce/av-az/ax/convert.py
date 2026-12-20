"""Convert Qwen3-0.6B-Base to four matched MLX checkpoints. See REPRODUCE.md."""
import json, math, shutil, time
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.qwen3 import Model,ModelArgs
from mlx_lm.models.base import create_attention_mask
from mlx.utils import tree_flatten
import numpy as np
from common import G,L,NAMES,PROJ,EMBED,digest,panel,write

ROOT=Path('original')
CONFIG=json.loads((ROOT/'config.json').read_text())
ATLAS=(0.,2*math.atan(.2),math.pi/4,2*math.atan(2/3))
EVEN=(0.,math.pi/8,math.pi/4,3*math.pi/8)
POWERS=(0.,.25,.5)

def rotate(x,c,s):
    a,b=x[...,::2],x[...,1::2]
    return mx.stack([c*a+s*b,c*b-s*a],axis=-1).reshape(x.shape)

def quantize(name,w,x):
    rows,cols=w.shape
    groups=cols//G
    x=x.reshape(-1,groups,G).transpose(1,0,2).astype(mx.float32)
    gram=(x.transpose(0,2,1)@x)/x.shape[1]
    ref=w.reshape(rows,groups,G).transpose(1,0,2).astype(mx.float32)
    rms_x=mx.mean(x*x,axis=1,keepdims=True)
    rms_w=mx.mean(ref*ref,axis=1,keepdims=True)
    delta=.5*(mx.log(rms_w+1.e-16)-mx.log(rms_x+1.e-16))
    direction=mx.clip(delta-mx.mean(delta,axis=-1,keepdims=True),-2.,2.)
    candidates={}
    for power in POWERS:
        gain=mx.exp(direction*power).astype(mx.float16)
        scaled=ref/gain.astype(mx.float32)
        for angle in sorted(set(ATLAS+EVEN)):
            c,s=mx.cos(mx.array(angle)),mx.sin(mx.array(angle))
            arg=rotate(scaled,c,s).astype(mx.float16)
            q,sc,b=mx.quantize(arg,group_size=G,bits=4)
            approx=mx.dequantize(q,sc.astype(mx.float32),b.astype(mx.float32),group_size=G,bits=4)
            err=rotate(approx,c,-s)*gain.astype(mx.float32)-ref
            error=mx.sum((err@gram)*err,axis=(1,2))
            candidates[power,angle]=(error,q,sc,b,gain)
    mx.eval(list(candidates.values()))
    out={}
    stats=[]
    for method,angles,powers in [('plain',(0.,),(0.,)),('scaled',(0.,),POWERS),
                                 ('even',EVEN,POWERS),('atlas',ATLAS,POWERS)]:
        keys=[(p,a) for p in powers for a in angles]
        loss=mx.stack([candidates[k][0] for k in keys])
        ix=mx.argmin(loss,axis=0)
        group=mx.arange(groups)
        def take(field):
            return mx.stack([candidates[k][field] for k in keys])[ix,group]
        part={k:take(j).transpose(1,0,2).reshape(rows,-1)
              for j,k in enumerate(('weight','scales','biases'),1)}
        theta=mx.array([k[1] for k in keys])[ix]
        if method!='plain':
            part['theta']=mx.repeat(theta,G//2).reshape(1,-1)
            part['pairs']=mx.tile(mx.arange(G,dtype=mx.int16),groups).reshape(1,-1)
            part['channel_scales']=take(4).reshape(1,-1)
        out[method]={name+'.'+k:mx.contiguous(v) for k,v in part.items()}
        chosen=np.array(ix)
        cost=np.array(loss)
        if not np.isfinite(cost).all():raise ValueError('nonfinite objective')
        stats.append(dict(matrix=name,method=method,groups=groups,
           rotated=sum(int(keys[int(i)][1]!=0) for i in chosen),
           scaled=sum(int(keys[int(i)][0]!=0) for i in chosen),
           weighted_error=float(cost.min(0).sum(dtype=np.float64)),
           plain_error=float(cost[0].sum(dtype=np.float64))))
    mx.eval(out)
    return out,stats

def export(method,tensors):
    directory=Path(method)
    directory.mkdir(exist_ok=True)
    cfg=dict(CONFIG,torch_dtype='float16')
    quant=dict(group_size=64,bits=4)
    if method=='plain':
        cfg['quantization']=quant
    else:
        cfg['quantization_config']=dict(quant,quant_method='paroquant',krot=1)
    (directory/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    for f in ('tokenizer.json','tokenizer_config.json','generation_config.json','LICENSE'):
        shutil.copyfile(ROOT/f,directory/f)
    path=directory/'model.safetensors'
    mx.save_safetensors(str(path),tensors,metadata={'format':'mlx'})
    payload=sum(x.nbytes for x in tensors.values())
    return dict(method=method,tensors=len(tensors),tensor_bytes=payload,file_bytes=path.stat().st_size,
                config_bytes=(directory/'config.json').stat().st_size,sha256=digest(path))

def main():
    start=time.monotonic()
    weights=mx.load(str(ROOT/'model.safetensors'))
    if len(weights)!=310 or sum(w.size for w in weights.values())!=596049920:
        raise ValueError('wrong model')
    weights={k:v.astype(mx.float16) for k,v in weights.items()}
    model=Model(ModelArgs.from_dict(CONFIG))
    model.load_weights(list(weights.items()),strict=True)
    model.eval()
    mx.eval(model.parameters())
    data={method:{k:v for k,v in weights.items() if v.ndim==1} for method in NAMES}
    emb=weights[EMBED+'.weight']
    for method in NAMES:
        if method!='plain':data[method][EMBED+'.weight']=emb
        else:
            for k,v in zip(('weight','scales','biases'),mx.quantize(emb,group_size=G,bits=4),strict=True):
                data[method][EMBED+'.'+k]=v
    x=model.model.embed_tokens(mx.array(panel('cal')))
    mask=create_attention_mask(x,None)
    logs=[]
    for i,layer in enumerate(model.layers):
        # Record the inputs during a clean forward pass and immediately restore each map.
        calls={}
        original={}
        def tap(key,op):
            def call(values):
                calls[key]=values
                return op(values)
            return call
        for key in PROJ:
            kind,leaf=key.split('.')
            mod=getattr(layer,kind)
            original[key]=getattr(mod,leaf)
            setattr(mod,leaf,tap(key,original[key]))
        x=layer(x,mask)
        mx.eval(x,calls)
        for key,shape in PROJ.items():
            kind,leaf=key.split('.')
            setattr(getattr(layer,kind),leaf,original[key])
            if original[key].weight.shape!=shape:raise ValueError('projection shape')
            name=f'model.layers.{i}.'+key
            encoded,stats=quantize(name,original[key].weight,calls[key])
            logs.extend(stats)
            for method in NAMES:data[method].update(encoded[method])
        print('converted',i+1,round(time.monotonic()-start,1),flush=True)
    if len(logs)!=len(NAMES)*196:raise ValueError('incomplete coverage')
    write('selection.csv',logs)
    write('interchange.csv',[export(k,v) for k,v in data.items()])

if __name__=='__main__':main()
