"""An MLX specialization for the single, adjacent-pair stage in AX."""
from itertools import permutations
from statistics import median, geometric_mean
import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import make_prompt_cache
from runtime import from_cache
from common import PROJ,G,panel,write
from metal import generate,STEPS

# Each thread owns both channels. A group uses one angle and 64 learned gains.
rotate=mx.fast.metal_kernel(name='ax_adjacent',input_names=['x','gain','frame'],
                          output_names=['y'],source="""
    uint p = thread_position_in_grid.x;
    uint i = p % PAIRS;
    uint group = (i / 32) * 2;
    float c = frame[group], s = frame[group+1];
    float a = float(x[2*p]) * float(gain[2*i]);
    float b = float(x[2*p+1]) * float(gain[2*i+1]);
    y[2*p] = a*c + b*s;
    y[2*p+1] = b*c - a*s;
""")

class Adjacent:
    def __init__(self,layer):
        self.weight,self.scales,self.biases=layer.weight,layer.scales,layer.biases
        self.gain=layer.channel_scales
        self.pairs=layer.theta.size
        t=np.array(layer.theta).reshape(-1,G//2)
        if (layer.theta.shape[0]!=1 or layer.group_size!=G or layer.bits!=4 or
            not (t==t[:,:1]).all() or
            not (np.array(layer.pairs).reshape(-1,G)==np.arange(G)).all()):
            raise ValueError('requires one constant angle per group and adjacent pairs')
        angles=mx.array(t[:,0].copy())
        self.frame=mx.stack([mx.cos(angles),mx.sin(angles)],axis=1) if t.any() else None
        if self.frame is not None:mx.eval(self.frame)
    def __call__(self,x):
        if self.frame is None:
            y=x*self.gain
        else:
            y=rotate(inputs=[x,self.gain,self.frame],template=[('PAIRS',self.pairs)],
                     grid=(x.size//2,1,1),threadgroup=(128,1,1),
                     output_shapes=[x.shape],output_dtypes=[x.dtype])[0]
        return mx.quantized_matmul(y,self.weight,scales=self.scales,biases=self.biases,
                                   transpose=True,group_size=G,bits=4)

def specialize(m):
    count=0
    size=0
    for layer in m.layers:
        for key in PROJ:
            kind,leaf=key.split('.')
            mod=getattr(layer,kind)
            op=Adjacent(getattr(mod,leaf))
            setattr(mod,leaf,op)
            if op.frame is not None:
                count+=1
                size+=op.frame.nbytes
    return count,size

def validate(reference,fast,data):
    results=[]
    for i,arr in enumerate(data):
        caches=[make_prompt_cache(m) for m in (reference,fast)]
        x=mx.array(arr[None,:])
        different=changed=total=0
        peak=0.
        for _ in range(STEPS):
            a=reference(x,cache=caches[0])
            b=fast(x,cache=caches[1])
            gap=mx.abs(a.astype(mx.float32)-b.astype(mx.float32)).max().item()
            if not np.isfinite(gap):raise ValueError('nonfinite logits')
            peak=max(peak,gap)
            different+=int(mx.sum(a!=b).item())
            total+=a.size
            top=mx.argmax(a[:,-1,:],axis=-1)[:,None]
            other=mx.argmax(b[:,-1,:],axis=-1)[:,None]
            changed+=int((top!=other).item())
            x=top
        results.append(dict(window=i,checked_logits=total,unequal=different,peak=peak,
                            choices=STEPS,changed=changed))
    return results

def main():
    data=panel('bench')
    models={k:from_cache(k) for k in ('plain','atlas_guided')}
    models['adjacent']=fast=from_cache('atlas_guided')
    count,aux=specialize(fast)
    print('rotations',count,'auxiliary frame bytes',aux,flush=True)
    tests=validate(models['atlas_guided'],fast,data[:4])
    write('special-check.csv',tests)
    if any(t['unequal'] for t in tests):raise ValueError('specialization changed logits')
    orders=list(permutations(models))
    rows=[]
    for i,img in enumerate(data[12:]):
        x=mx.array(img[None,:])
        mx.eval(x)
        for j,k in enumerate(orders[max(i-1,0)%6]):
            first,decode=generate(models[k],x)
            rows.append(dict(window=i+12,order=j,method=k,prompt=x.size,generated=STEPS,
                         first_ms=first,decode_ms=decode,total_ms=first+decode))
    write('special-trials.csv',rows)
    def column(k,f):return [r[f] for r in rows if r['window']>12 and r['method']==k]
    summary=[]
    for k in models:
        decode=column(k,'decode_ms')
        assert sorted(column(k,'order'))==sorted(list(range(3))*4)
        entry=dict(method=k,trials=len(decode),median_first_ms=median(column(k,'first_ms')),
                 median_decode_tps=median(1000*(STEPS-1)/v for v in decode),
                 median_total_ms=median(column(k,'total_ms')))
        for other in ('plain','atlas_guided'):
            ratios=[a/b for a,b in zip(column(other,'decode_ms'),decode,strict=True)]
            entry['vs_'+other]=geometric_mean(ratios)
            entry['wins_'+other]=sum(r>1 for r in ratios)
        summary.append(entry)
    write('special-summary.csv',summary)
if __name__=='__main__':main()
