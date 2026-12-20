"""Transfer the chosen vocabulary codes to all controls and verify the native target."""
from pathlib import Path
import csv
import numpy as np
import mlx.core as mx
from common import EMBED, digest, write
from evaluate import load_model, selected, score, CONTROLS
from runtime import from_cache
from layout import index
from build import private_panel

def main():
    with open('tied-choice.csv') as f:
        settings, = csv.DictReader(f)
    base = selected()
    path = 'cache/tied.safetensors'
    if settings['base']!=base or digest(path)!=settings['sha256']:
        raise ValueError('tied checkpoint identity')
    index('tied',settings['sha256'])
    verify = private_panel('fresh')[:8,:33]
    if Path('verify.u32').read_bytes()!=verify.tobytes():
        raise ValueError('mismatched native panel')
    ref = score(from_cache('tied',promote=True),verify)
    with open('tied.ref','wb') as f:
        f.write(ref[:,:,2].astype('<u4').tobytes())
        f.write(ref[:,:,0].astype('<f4').tobytes())
    files = [path,'cache/tied.idx','tied.ref','verify.u32']
    Path('tied.sha256').write_text(''.join(f'{digest(s)}  {s}\n' for s in files))
    write('tied-oracle.csv',[dict(method='tied',targets=256,correct=int(ref[:,:,1].sum()),
                                 mean_nll=ref[:,:,0].mean())])
    original = mx.load('cache/'+base+'.safetensors')
    new = mx.load(path)
    if new.keys()!=original.keys() or not mx.all(mx.stack([
        mx.array_equal(v,new[key]) for key,v in original.items() if key!=EMBED+'.weight'])).item():
        raise ValueError('unexpected changes outside vocabulary')
    del original,new
    shared = load_model('tied').model.embed_tokens
    initial = load_model(base).model.embed_tokens
    data = private_panel('confirm')
    summary,windows = [],[]
    for name in ('atlas_guided',)+tuple(k+'-'+base for k in CONTROLS):
        m = load_model(name)
        emb = m.model.embed_tokens
        if not all(mx.array_equal(emb[p],initial[p]).item() for p in ('weight','scales','biases')):
            raise ValueError('different initial vocabulary')
        emb.weight = shared.weight
        r = score(m,data)
        mean = r[:,:,0].mean()
        summary.append(dict(body=name,head='tied',targets=r[:,:,0].size,correct=int(r[:,:,1].sum()),
                    top1=r[:,:,1].mean(),mean_nll=mean,perplexity=np.exp(mean)))
        windows.extend(dict(body=name,window=i,correct=int(w[:,1].sum()),mean_nll=w[:,0].mean())
                       for i,w in enumerate(r))
        del m
        mx.clear_cache()
    write('shared-quality.csv',summary)
    write('shared-windows.csv',windows)

if __name__ == '__main__':
    main()
