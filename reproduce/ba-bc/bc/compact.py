"""Compress the 256-wide predictor. Compare fixed-grid Q4 with BB's cross-channel rounding."""
from pathlib import Path
import struct
import numpy as np
import mlx.core as mx
from common import D, G, write, digest
from oracle import load_predictor
from rounding import unpack, pack, affine, refine, loss
from train import FIT, STEPS, SOURCES, vocabulary

WIDTH = 256

def inputs(emb,where):
    tok = np.fromfile('train.u32','<u4').reshape(-1,STEPS+1)
    raw = np.memmap('train.f16',dtype='<f2',mode='r',shape=(len(tok),STEPS+1,SOURCES-1,D))
    w,t = np.divmod(where,STEPS)
    x = raw[w,t].reshape(len(w),-1)
    return np.concatenate([x,emb[tok[w,t]]],axis=1),tok[w,t+1]

def features(x,params):
    return np.clip((x-params[0])*params[1],-6.,6.)

def hidden(a,weight,bias):
    z = a@weight.T+bias
    z *= 1/np.sqrt((z*z).mean(axis=1,keepdims=True)+1.e-5)
    return z/(1+np.exp(-z))

def compress(label,w,x,validation):
    words,scale,bias = mx.quantize(mx.array(w,dtype=mx.float16),group_size=G,bits=4)
    q0 = unpack(np.array(words))
    s,b = [np.ascontiguousarray(np.array(v).T,dtype='f') for v in (scale,bias)]
    ref = np.ascontiguousarray(w.T)
    g = (x.T@x)/len(x)
    for q in refine(q0,s,b,ref,g,0,.25,3):
        pass
    out = {}
    stats = []
    for key,codes in [('plain',q0),('corrected',q)]:
        quant = affine(codes,s,b)
        err = quant-ref
        full,diag = loss(g,err)
        check = np.sum((validation@err)**2,dtype=np.float64)/len(validation)
        out[key] = (quant.T,(pack(codes),np.array(scale),np.array(bias)))
        stats.append(dict(matrix=label,method=key,weights=w.size,changed=int((codes!=q0).sum()),
                          fit=full,diagonal=diag,holdout=check))
    return out,stats

def main():
    params = load_predictor('draft.bin')
    mean,inv,origin,scale,w1,b1,w2,b2 = params
    if w1.shape!=(WIDTH,SOURCES*D) or w2.shape!=(D,WIDTH):
        raise ValueError('expected 256-wide model')
    emb = np.array(vocabulary())
    ids = np.cumsum(np.fromfile('learned.u16','<u2')).astype(np.int32)
    head = emb[ids]
    xfit,_ = inputs(emb,np.arange(0,FIT,12))
    xhold,y = inputs(emb,np.arange(FIT,FIT+256*STEPS))
    a,v = features(xfit,params),features(xhold,params)
    first,stats1 = compress('input',w1,a,v)
    second,stats2 = compress('output',w2,hidden(a,w1,b1),hidden(v,w1,b1))
    write('compression.csv',stats1+stats2)
    rows = []
    for key in ('wide','narrow','plain','corrected'):
        path = Path('../draft.bin' if key=='wide' else 'draft.bin')
        pars = load_predictor(path)
        _,_,origin,scale,w1,b1,w2,b2 = pars
        if key in first:
            path = Path(key+'.q4')
            w1,c1 = first[key]
            w2,c2 = second[key]
            with path.open('wb') as f:
                f.write(struct.pack('<8sIII',b'BCDRAQ41',SOURCES,D,WIDTH))
                for v0 in (mean,inv,origin,scale,b1,b2,*c1,*c2):
                    f.write(v0.tobytes(order='C'))
        query = origin+scale*(hidden(features(xhold,pars),w1,b1)@w2.T+b2)
        pred = ids[(query@head.T).argmax(1)]
        rows.append(dict(method=key,examples=len(y),matched=int((pred==y).sum()),
               draft_bytes=path.stat().st_size,including_index=path.stat().st_size+8192,sha256=digest(path)))
    write('compact.csv',rows)
    print([(r['method'],r['matched'],r['including_index']) for r in rows])

if __name__ == '__main__':
    main()
