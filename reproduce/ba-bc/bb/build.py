"""Re-round only the 196 internal Q4 matrices. Preserve every AX decoding parameter."""
import argparse, json, time
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.qwen3 import Model,ModelArgs
from common import G, L, PROJ, digest, panel, write
from rounding import unpack, pack, affine, refine, loss
from panels import private_panel

# span 0 includes every input. Penalties multiply the corresponding diagonal.
SETTINGS = {'pair':(2,0.), 'group':(G,0.), 'full':(0,0.), 'ridge':(0,.25), 'local':(G,.25)}
NAMES = ('pair3','group3','full1','full3','ridge1','ridge3')
BASE = 'atlas_guided'

def teacher():
    cfg = json.loads(Path('original/config.json').read_text())
    weights = mx.load('original/model.safetensors')
    model = Model(ModelArgs.from_dict(cfg))
    model.load_weights([(k,v.astype(mx.float16)) for k,v in weights.items()],strict=True)
    model.eval()
    cal = np.vstack((panel('cal'),private_panel('extra')))
    probe = private_panel('probe')
    x = model.model.embed_tokens(mx.array(np.vstack((cal,probe))))
    mask = create_attention_mask(x,None)
    for i,layer in enumerate(model.layers):
        inputs,original = {},{}
        def tap(key,op):
            def call(a):
                inputs[key] = a
                return op(a)
            return call
        for key in PROJ:
            kind,leaf = key.split('.')
            mod = getattr(layer,kind)
            original[key] = getattr(mod,leaf)
            setattr(mod,leaf,tap(key,original[key]))
        x = layer(x,mask)
        mx.eval(x,inputs)
        for key in PROJ:
            kind,leaf = key.split('.')
            setattr(getattr(layer,kind),leaf,original[key])
        for key,shape in PROJ.items():
            w = original[key].weight
            if w.shape != shape:
                raise ValueError('unexpected projection')
            yield f'model.layers.{i}.'+key, np.asarray(w,dtype='f'), inputs[key], len(cal)

def rotate(a,theta):
    c,s = np.cos(theta),np.sin(theta)
    out = np.empty_like(a)
    out[:,::2] = a[:,::2]*c + a[:,1::2]*s
    out[:,1::2] = a[:,1::2]*c - a[:,::2]*s
    return out

def prepare(data,name,w,inputs,ncal):
    def arr(key):
        return np.asarray(data[name+'.'+key])
    rows,n = w.shape
    x = np.asarray(inputs,dtype='f').reshape(-1,n)
    cut = ncal*inputs.shape[1]
    if name+'.theta' in data:
        if not np.array_equal(arr('pairs')[0],np.arange(n)%G):
            raise ValueError('adjacent channels required')
        theta = arr('theta')
        gain = arr('channel_scales').astype('f')
        if not np.all(gain>0):
            raise ValueError('invalid gain')
        z = rotate(x*gain,theta)
        target = rotate(w/gain,theta)
        if not np.allclose(z[:16]@target[:32].T,x[:16]@w[:32].T,atol=.001,rtol=5.e-5):
            raise ValueError('rotation identity')
    else:
        z,target = x,w
    q0 = unpack(arr('weight'))
    sc,b = [np.ascontiguousarray(arr(k).T,dtype='f') for k in ('scales','biases')]
    ref = np.ascontiguousarray(target.T)
    if q0.shape != (n,rows) or not np.array_equal(pack(q0),arr('weight')):
        raise ValueError('initial codes')
    g,check = (np.ascontiguousarray((part.T@part)/len(part)) for part in (z[:cut],z[cut:]))
    # Validate the quadratic estimate against actual held-out projection residuals.
    e = affine(q0,sc,b)-ref
    explicit = np.sum((z[cut:]@e[:,:16])**2,dtype=np.float64)/(len(z)-cut)
    if not np.isclose(explicit,loss(check,e[:,:16].copy())[0],rtol=.0002):
        raise ValueError('quadratic check failed')
    return q0,sc,b,ref,g,check

def fit(source,methods):
    start = time.monotonic()
    path = Path('cache')/(source+'.safetensors')
    original = mx.load(str(path))
    prefix = '' if source==BASE else source+'-'
    label = source if methods != ['local3'] else 'matched'
    output = {m:dict(original) for m in methods}
    records = []
    for idx,(key,w,x,ncal) in enumerate(teacher()):
        q0,sc,b,ref,g,test = prepare(original,key,w,x,ncal)
        def record(method,q):
            e = affine(q,sc,b)-ref
            fit_loss,fit_diag = loss(g,e)
            probe,diag = loss(test,e)
            records.append(dict(source=source,matrix=key,method=method,weights=q.size,
                changed=int(np.count_nonzero(q!=q0)),fit=fit_loss,fit_diagonal=fit_diag,
                probe=probe,probe_diagonal=diag))
        record('initial',q0)
        for family,(span,penalty) in SETTINGS.items():
            wanted = [int(m[-1]) for m in methods if m[:-1]==family]
            if not wanted:
                continue
            for j,q in enumerate(refine(q0,sc,b,ref,g,span,penalty,max(wanted)),1):
                if j not in wanted:
                    continue
                method = family+str(j)
                record(method,q)
                output[method][key+'.weight'] = mx.array(pack(q))
        if (idx+1)%7 == 0:
            print(source,(idx+1)//7,'blocks',round(time.monotonic()-start,1),'s',flush=True)
            mx.clear_cache()
    if len(records) != L*len(PROJ)*(len(output)+1):
        raise ValueError('incomplete conversion')
    write(label+'-matrices.csv',records)
    results = []
    for method,params in output.items():
        name = prefix+method
        dest = Path('cache')/(name+'.safetensors')
        mx.save_safetensors(str(dest),params,metadata={'format':'mlx'})
        frozen = mx.load(str(dest))
        if original.keys()!=frozen.keys() or dest.stat().st_size!=path.stat().st_size:
            raise ValueError('format changed')
        changed = {f'model.layers.{i}.{p}.weight' for i in range(L) for p in PROJ}
        exact = [mx.array_equal(v,frozen[k]) for k,v in original.items() if k not in changed]
        if not mx.all(mx.stack(exact)).item():
            raise ValueError('non-code tensor changed')
        results.append(dict(source=source,source_sha256=digest(path),method=name,
            file_bytes=dest.stat().st_size,tensor_bytes=sum(v.nbytes for v in frozen.values()),
            preserved=len(exact),sha256=digest(dest)))
    write(label+'-models.csv',results)
    print(source,'finished',round(time.monotonic()-start,1),flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',choices=(BASE,'even_guided','scaled','plain'))
    p.add_argument('--method',choices=NAMES+('local3',))
    a = p.parse_args()
    if a.method=='local3' and a.source!=BASE:
        p.error('matched control uses the guided atlas')
    fit(a.source, [a.method] if a.method else NAMES)
