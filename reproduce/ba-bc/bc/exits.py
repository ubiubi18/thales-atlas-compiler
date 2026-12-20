"""Development diagnostics only. Test early readouts on the teacher's cached rollout."""
import numpy as np
import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from common import D, write
from shortlist import read_model, private_panel
from teacher import STEPS,P

def main():
    m = read_model()
    prompts = private_panel('develop')[:,:P]
    seq = np.fromfile('development.u32','<u4').reshape(len(prompts),STEPS+1)
    if not np.array_equal(seq[:,0],prompts[:,-1]):
        raise ValueError('development prompts')
    ids = np.column_stack((prompts,seq[:,1:-1]))
    winner = seq[:,1:].ravel()
    x = m.model.embed_tokens(mx.array(ids))
    mask = create_attention_mask(x,None)
    rows = []
    for i,layer in enumerate(m.layers,1):
        x = layer(x,mask)
        if i not in (1,2,4,8,12,16,20,24,26,27,28):
            continue
        h = m.model.norm(x[:,P-1:,:]).reshape(-1,D)
        preds = []
        for j in range(0,len(h),128):
            score = m.model.embed_tokens.as_linear(h[j:j+128])
            preds.append(np.array(mx.argmax(score,axis=1)))
        matched = np.count_nonzero(np.concatenate(preds)==winner)
        rows.append(dict(method='exit',layer=i,positions=len(winner),matched=matched))
    for k in ('index','learned'):
        lookup = np.cumsum(np.fromfile(k+'.u16','<u2'))
        rows.append(dict(method=k,layer=28,positions=len(winner),matched=np.isin(winner,lookup).sum()))
    write('exits.csv',rows)

if __name__ == '__main__':
    main()
