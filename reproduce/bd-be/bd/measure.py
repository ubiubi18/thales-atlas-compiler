"""Blind transfer of the BB settings. Score both held-out panels and export CPU references."""
import argparse
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from common import EMBED, digest, write
from evaluate import load_model, score
from runtime import from_cache
from panels import private_panel
from shapes import D, L, FINAL, Source

NAMES = ('bf16','plain','plain-ridge3','plain-tied','scaled',
         'even_guided','even_ridge3','even_tied','atlas_guided','ridge3','tied')


def bf16(ids):
    # Bound peak memory. Keep the unquantized reference in its native dtype.
    src = Source()
    x = src.read(EMBED+'.weight',mx.bfloat16)[mx.array(ids[:,:-1])]
    mx.eval(x)
    mask = create_attention_mask(x,None)
    for i in range(L):
        layer = src.layer(i,mx.bfloat16)
        parts = []
        for j in range(0,len(ids),8):
            part = layer(x[j:j+8], mask)
            mx.eval(part)
            parts.append(part)
        x = mx.concatenate(parts)
        mx.eval(x)
        del layer, parts
    x = mx.fast.rms_norm(x,src.read(FINAL,mx.bfloat16),eps=1.e-6)
    head = src.read(EMBED+'.weight',mx.bfloat16)
    mx.eval(x,head)
    out = []
    for pos,row in enumerate(ids):
        z = (x[pos]@head.T).astype(mx.float32)
        loss = mx.logsumexp(z,axis=1)-z[mx.arange(len(row)-1),mx.array(row[1:])]
        pred = mx.argmax(z,axis=1)
        mx.eval(loss,pred)
        out.append(np.stack([np.asarray(loss),np.asarray(pred)==row[1:],np.asarray(pred)],axis=1))
    return np.stack(out)


def evaluate():
    ids = np.vstack([private_panel(k) for k in ('fresh','confirm')])
    results = {}
    for name in NAMES:
        a = bf16(ids) if name=='bf16' else score(load_model(name),ids)
        if a.shape != (256,128,3) or not np.isfinite(a).all():
            raise ValueError('invalid evaluation')
        results[name] = a
        print(name, np.exp(a[:,:,0].mean()), int(a[:,:,1].sum()), flush=True)
        mx.clear_cache()
    metrics, windows, paired = [], [], []
    comparisons = [('ridge3','atlas_guided'),('tied','ridge3'),('tied','atlas_guided'),
                   ('tied','even_tied'),('tied','plain-tied'),('tied','plain'),('tied','bf16'),
                   ('atlas_guided','even_guided'),('atlas_guided','plain'),
                   ('even_ridge3','even_guided'),('plain-ridge3','plain'),
                   ('ridge3','even_ridge3'),('ridge3','plain-ridge3')]
    for phase, sl in [('fresh',slice(128)),('confirm',slice(128,None)),('pooled',slice(None))]:
        for name, a in results.items():
            r = a[sl]
            nll = r[:,:,0].mean()
            metrics.append(dict(panel=phase,method=name,windows=len(r),targets=r[:,:,0].size,
                correct=int(r[:,:,1].sum()),top1=r[:,:,1].mean(),mean_nll=nll,perplexity=np.exp(nll),
                changed_vs_bf16=int((r[:,:,2]!=results['bf16'][sl,:,2]).sum())))
            if phase!='pooled':
                windows.extend(dict(panel=phase,method=name,window=i,correct=int(row[:,1].sum()),
                                    mean_nll=row[:,0].mean()) for i,row in enumerate(r))
        # The two panels share a stride. Pair the windows in each 1,024-token region.
        draws = np.random.default_rng(20261224).integers(0,128,size=(10000,128))
        for method,control in comparisons:
            for i,metric in enumerate(('nats_per_target','accuracy')):
                d = (results[method][sl,:,i]-results[control][sl,:,i]).reshape(-1,128,128).mean((0,2))
                lo,hi = np.quantile(d[draws].mean(1),[.025,.975])
                paired.append(dict(panel=phase,method=method,control=control,metric=metric,
                                   difference=d.mean(),low=lo,high=hi))
    write('quality.csv', metrics)
    write('windows.csv', windows)
    write('paired.csv', paired)


def oracle(name):
    ids = private_panel('fresh')[:8,:33]
    ids.tofile('verify.u32')
    r = score(from_cache(name,promote=True),ids)
    with open(name+'.ref','wb') as f:
        f.write(r[:,:,2].astype('<u4').tobytes())
        f.write(r[:,:,0].astype('<f4').tobytes())
    files = ['cache/'+name+'.safetensors','cache/'+name+'.idx',name+'.ref','verify.u32']
    Path(name+'.sha256').write_text(''.join(f'{digest(s)}  {s}\n' for s in files))
    write(name+'-oracle.csv',[dict(method=name,targets=r[:,:,0].size,
          correct=int(r[:,:,1].sum()),mean_nll=r[:,:,0].mean(),file_sha256=digest(files[0]),
          index_sha256=digest(files[1]),reference_sha256=digest(files[2]),ids_sha256=digest(files[3]))])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['atlas_guided','tied','quality'])
    args = p.parse_args()
    if args.stage=='quality':
        evaluate()
    else:
        oracle(args.stage)
