"""Check both compact ARM readers on the same captured states using independent NumPy arithmetic."""
import struct
import numpy as np
import mlx.core as mx
from common import D, write
from oracle import load_predictor, unpack

def read_q4(key):
    with open('compact/'+key+'.q4','rb') as f:
        if struct.unpack('<8sIII',f.read(20))!=(b'BCDRAQ41',5,D,256):
            raise ValueError('compact dimensions')
        mean,inv,origin,scale,b1,b2 = [np.fromfile(f,'<f4',n) for n in (5*D,5*D,D,D,256,D)]
        def weight(out,n):
            q = np.fromfile(f,'u1',out*n//2)
            s,b = [np.fromfile(f,'<f2',out*n//64).astype('f') for _ in range(2)]
            z = np.stack((q&15,q>>4),axis=1).reshape(-1,64)
            return (s[:,None]*z+b[:,None]).reshape(out,n)
        w1,w2 = weight(256,5*D),weight(D,256)
        if f.read(1):
            raise ValueError('extra data')
    return mean,inv,origin,scale,w1,b1,w2,b2

def main():
    src = np.fromfile('examples.bin',np.dtype([('features','<f4',(4*D,)),('token','<i4'),
                     ('skip','u1',(4132,))]))
    if len(src)!=16:
        raise ValueError('example count')
    data = mx.load('cache/tied.safetensors')
    ids = np.cumsum(np.fromfile('learned.u16','<u2')).astype('i')
    emb = np.concatenate([unpack(data,slice(int(t),int(t)+1)) for t in src['token']])
    x = np.concatenate([src['features'],emb],axis=1)
    head = unpack(data,mx.array(ids))
    logs,by_host = [],[]
    for host in ('m1','pi4'):
        out = np.fromfile(host+'-compact-check.bin',np.dtype([('query','<f4',(D,)),
                        ('id','<i4'),('scores','<f4',(2,))])).reshape(16,3)
        by_host.append(out)
        for j,key in enumerate(('wide','plain','corrected')):
            params = load_predictor('draft.bin') if j==0 else read_q4(key)
            mean,inv,origin,scale,w1,b1,w2,b2 = params
            v = np.clip((x-mean)*inv,-6.,6.) @ w1.T+b1
            v /= np.sqrt((v*v).mean(axis=1,keepdims=True)+1.e-5)
            y = origin+scale*((v/(1+np.exp(-v)))@w2.T+b2)
            logits = y@head.T
            top = np.argsort(-logits,axis=1,kind='stable')[:,:2]
            mismatch = np.count_nonzero(ids[top[:,0]]!=out['id'][:,j])
            err = np.abs(y-out['query'][:,j]).max()
            peak = np.abs(np.take_along_axis(logits,top,axis=1)-out['scores'][:,j]).max()
            if mismatch or not max(err,peak)<.002:
                raise ValueError('predictor disagreement')
            logs.append(dict(host=host,method=key,choices=len(x),mismatches=mismatch,
                             max_query_error=err,max_top_two_error=peak))
    write('compact-check.csv',logs)
    m,p = by_host
    rows = []
    for field in ('query','id','scores'):
        a,b = m[field],p[field]
        rows.append(dict(field=field,count=a.size,unequal=int((a!=b).sum()),
                         max_absolute_difference=float(np.abs(a-b).max())))
    write('cross-reader.csv',rows)
    if not np.array_equal(m['id'],p['id']):
        raise ValueError('inconsistent cross-host decisions')

if __name__ == '__main__':
    main()
