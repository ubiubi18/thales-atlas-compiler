"""Secondary BB test. The same Q4 vocabulary matrix supplies both input and output rows."""
from pathlib import Path
import json
import numpy as np
import mlx.core as mx
from mlx_lm.models.qwen3 import Model,ModelArgs
from common import D, EMBED, V, panel, write, digest
from build import private_panel
from rounding import unpack, pack, refine, affine, loss
from evaluate import load_model, selected, score

def states(tokens):
    cfg = json.loads(Path('original/config.json').read_text())
    model = Model(ModelArgs.from_dict(cfg))
    data = mx.load('original/model.safetensors')
    model.load_weights([(k,v.astype(mx.float16)) for k,v in data.items()],strict=True)
    model.eval()
    h = model.model(mx.array(tokens)).reshape(-1,D)
    mx.eval(h)
    return np.asarray(h,dtype='f'),np.asarray(model.model.embed_tokens.weight,dtype='f')

def candidates(data,ref,fit,probe,penalty):
    # Chunk by output row. Every row still sees the complete 1024 x 1024 metric.
    words = np.asarray(data[EMBED+'.weight'])
    fixed = np.empty_like(words)
    scales = np.asarray(data[EMBED+'.scales'])
    bias = np.asarray(data[EMBED+'.biases'])
    total = np.zeros(7)
    for i in range(0,V,2048):
        sl = slice(i,i+2048)
        q0 = unpack(words[sl])
        s,b = [np.ascontiguousarray(v[sl].T,dtype='f') for v in (scales,bias)]
        w = np.ascontiguousarray(ref[sl].T)
        q = list(refine(q0,s,b,w,fit,0,penalty,3))[-1]
        fixed[sl] = pack(q)
        e0,e = [affine(c,s,b)-w for c in (q0,q)]
        total += [np.count_nonzero(q!=q0),*loss(probe,e0),*loss(probe,e),
                  np.sum(e0*e0,dtype=np.float64),np.sum(e*e,dtype=np.float64)]
    return fixed,dict(penalty=penalty,codes=V*D,changed=int(total[0]),initial=total[1],
              initial_diagonal=total[2],probe=total[3],probe_diagonal=total[4],
              input_initial=total[5],input_updated=total[6])

def tune(base):
    data = mx.load('cache/'+base+'.safetensors')
    tokens = np.vstack((panel('cal'),private_panel('extra')))
    probe = private_panel('probe')
    x,ref = states(np.vstack((tokens,probe)))
    fit,check = [(z.T@z)/len(z) for z in (x[:tokens.size],x[tokens.size:])]
    model = load_model(base)
    validation = panel('check')
    freq = np.bincount(tokens.ravel(),minlength=V)
    initial = np.asarray(data[EMBED+'.weight'])
    metrics,errors = [],[]
    def evaluate(label,w,n):
        model.model.embed_tokens.weight = mx.array(w)
        a = score(model,validation)
        mean = float(a[:,:,0].mean())
        metrics.append(dict(method=label,protected=int(n),altered=int(np.sum((w!=initial).any(1))),
            targets=a[:,:,0].size,correct=int(a[:,:,1].sum()),mean_nll=mean,perplexity=np.exp(mean)))
        print(label,mean,flush=True)
        return mean
    origin = evaluate('unchanged',initial,0)
    # Keep one modified candidate even when its validation score is worse.
    best,winner,chosen = np.inf,None,None
    for penalty in (.25,2.0):
        w,record = candidates(data,ref,fit,check,penalty)
        errors.append(record)
        for label,mask in [('every',np.zeros(V,dtype=bool)),('common',freq>=4),('seen',freq>=1)]:
            w[mask] = initial[mask]  # cumulative protection
            key = f'{label}-{penalty}'
            cost = evaluate(key,w,mask.sum())
            if cost < best:
                best,winner,chosen = cost,key,w.copy()
    write('tied-validation.csv',metrics)
    write('tied-error.csv',errors)
    data[EMBED+'.weight'] = mx.array(chosen)
    out = Path('cache/tied.safetensors')
    mx.save_safetensors(str(out),data,metadata={'format':'mlx'})
    if out.stat().st_size != Path('cache/'+base+'.safetensors').stat().st_size:
        raise ValueError('size change')
    write('tied-choice.csv',[dict(base=base,choice=winner,validation_delta=best-origin,
          file_bytes=out.stat().st_size,sha256=digest(out))])

def confirm(base):
    data = private_panel('confirm')
    results,summary,windows = {},[],[]
    for name in ('bf16','plain','atlas_guided',base,'tied'):
        a = results[name] = score(load_model(name),data)
        mean = float(a[:,:,0].mean())
        summary.append(dict(method=name,targets=a[:,:,0].size,correct=int(a[:,:,1].sum()),
             top1=a[:,:,1].mean(),mean_nll=mean,perplexity=np.exp(mean)))
        windows.extend(dict(method=name,window=i,correct=int(w[:,1].sum()),mean_nll=w[:,0].mean())
                       for i,w in enumerate(a))
        print('confirm',name,mean,flush=True)
        mx.clear_cache()
    draws = np.random.default_rng(20261222).integers(0,len(data),size=(10000,len(data)))
    pairs = []
    for method,control in [('tied',base),(base,'atlas_guided'),('tied','atlas_guided')]:
        for i,k in enumerate(['nats_per_target','accuracy']):
            diff = (results[method][:,:,i]-results[control][:,:,i]).mean(axis=1)
            lo,hi = np.quantile(diff[draws].mean(1),[.025,.975])
            pairs.append(dict(method=method,control=control,metric=k,difference=diff.mean(),low=lo,high=hi))
    write('confirm-quality.csv',summary)
    write('confirm-windows.csv',windows)
    write('confirm-paired.csv',pairs)

if __name__ == '__main__':
    base = selected()
    tune(base)
    mx.clear_cache()
    confirm(base)
