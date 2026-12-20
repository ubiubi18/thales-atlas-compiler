"""Independently check the draft weights and both shortlists on saved native states."""
import struct
from pathlib import Path
import numpy as np
import mlx.core as mx
from common import D, EMBED, V, digest, write

def load_predictor(path):
    with open(path,'rb') as f:
        header = struct.unpack('<8sIII',f.read(20))
        if header[:3]!=(b'BCDRAFT1',5,D) or header[3] not in range(16,2049,16):
            raise ValueError('unsupported draft')
        width = header[3]
        def take(n,kind='<f4'):
            return np.fromfile(f,kind,n).astype('f')
        values = (take(5*D),take(5*D),take(D),take(D),take(width*5*D,'<f2').reshape(width,-1),
                  take(width),take(D*width,'<f2').reshape(D,width),take(D))
        if f.read(1) or not all(np.isfinite(v).all() for v in values):
            raise ValueError('invalid draft data')
    return values

def unpack(data,sl):
    q = np.asarray(data[EMBED+'.weight'][sl])
    s,b = [np.asarray(data[EMBED+'.'+key][sl],dtype='f') for key in ('scales','biases')]
    raw = (q[:,:,None] >> (4*np.arange(8,dtype=np.uint32))) & 15
    groups = raw.reshape(len(q),-1,64).astype('f')
    return (groups*s[:,:,None]+b[:,:,None]).reshape(-1,D)

def main():
    mean,inv,origin,scale,w1,b1,w2,b2 = load_predictor('draft.bin')
    fmt = np.dtype([('features','<f4',(4*D,)),('token','<i4'),('query','<f4',(D,)),
                    ('results',[('id','<i4'),('top','<f4'),('runner','<f4')],(3,))])
    data = np.fromfile('examples.bin',dtype=fmt)
    if len(data)!=16 or data.nbytes!=Path('examples.bin').stat().st_size:
        raise ValueError('incomplete examples')
    weights = mx.load('cache/tied.safetensors')
    tok = data['token']
    emb = np.concatenate([unpack(weights,slice(int(t),int(t)+1)) for t in tok])
    x = np.concatenate([data['features'],emb],axis=1)
    z = np.clip((x-mean)*inv,-6.,6.) @ w1.T+b1
    z /= np.sqrt((z*z).mean(axis=1,keepdims=True)+1.e-5)
    y = origin+scale*((z/(1+np.exp(-z)))@w2.T+b2)
    query_error = float(np.max(np.abs(y-data['query'])))
    if not query_error<.002:
        raise ValueError('native feature query')
    all_scores = np.empty((len(x),V),'f')
    for s in range(0,V,2048):
        sl = slice(s,min(V,s+2048))
        all_scores[:,sl] = y@unpack(weights,sl).T
    rows = []
    for j,key in enumerate(('index','learned','full')):
        ids = np.arange(V) if key=='full' else np.cumsum(np.fromfile(key+'.u16','<u2'))
        if len(ids)!=(V if key=='full' else 4096) or ids[-1]>=V or not (ids[1:]>ids[:-1]).all():
            raise ValueError('index coverage')
        scores = all_scores[:,ids]
        ordered = np.argsort(-scores,axis=1,kind='stable')[:,:2]
        answer = data['results'][:,j]
        delta = np.stack((answer['top'],answer['runner']),axis=1)-np.take_along_axis(scores,ordered,axis=1)
        mismatches = int(np.sum(ids[ordered[:,0]]!=answer['id']))
        error = float(np.max(np.abs(delta)))
        if mismatches or not error<.002:
            raise ValueError('native head')
        rows.append(dict(view=key,rows=len(ids),choices=len(data),mismatches=mismatches,
                        max_abs_query_error=query_error,max_abs_top_two_error=error))
    write('draft-check.csv',rows)

if __name__ == '__main__':
    main()
