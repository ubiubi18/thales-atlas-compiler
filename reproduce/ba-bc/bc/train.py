"""Distill a one-step Qwen3 draft on the Mac. The native reader uses FP16 weights."""
from pathlib import Path
import math, struct, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from common import EMBED, V, D, digest, write
from shortlist import encode, K
from teacher import STEPS, WINDOWS, LAYERS

WIDTH = 640
SOURCES = len(LAYERS)+2
FIT = (WINDOWS-256)*STEPS
SEED = 198712
EPOCHS = 18
BS = 512

def vocabulary():
    data = mx.load('cache/tied.safetensors')
    q,s,b = [data[EMBED+'.'+k] for k in ('weight','scales','biases')]
    return mx.dequantize(q,s.astype(mx.float32),b.astype(mx.float32),group_size=64,bits=4)

def arrays(stem,emb):
    tok = np.fromfile(stem+'.u32','<u4').reshape(-1,STEPS+1)
    raw = np.memmap(stem+'.f16',dtype='<f2',mode='r',shape=(len(tok),STEPS+1,SOURCES-1,D))
    x = mx.array(np.ascontiguousarray(raw[:,:-1].reshape(-1,(SOURCES-1)*D)))
    inp = mx.array(tok[:,:-1].copy().reshape(-1))
    tgt = mx.array(tok[:,1:].copy().reshape(-1))
    x = mx.concatenate((x,emb[inp].astype(mx.float16)),axis=1)
    h = mx.array(np.ascontiguousarray(raw[:,1:,-1,:].reshape(-1,D)))
    mx.eval(x,h)
    return x,h,tgt

def index(labels):
    # Keep the draft's storage fixed and avoid training on test trajectories.
    counts = np.bincount(np.array(labels[:FIT]),minlength=V)
    prior = np.cumsum(np.fromfile('index.u16','<u2')).astype(np.int32)
    preferred = np.zeros(V,dtype=np.int32)
    preferred[prior] = 1
    ids = np.sort(np.lexsort((np.arange(V),-preferred,-counts))[:K])
    a = encode(ids)
    a.tofile('learned.u16')
    write('learned.csv',[dict(positions=FIT,distinct_winners=int((counts>0).sum()),rows=K,
         above_u16=int((ids>65535).sum()),largest_id=int(ids.max()),largest_gap=int(a.max()),
         covered=int(counts[ids].sum()),bytes=a.nbytes,sha256=digest('learned.u16'))])
    return mx.array(ids.astype(np.int32))

def normalize(x):
    # Accumulate moments in float32 on the fitting examples only.
    a,b = mx.zeros((x.shape[1],)), mx.zeros((x.shape[1],))
    for j in range(0,FIT,4096):
        part = x[j:min(FIT,j+4096)].astype(mx.float32)
        a,b = a+mx.sum(part,axis=0),b+mx.sum(part*part,axis=0)
        mx.eval(a,b)
    mean = a/FIT
    std = mx.sqrt(mx.maximum(b/FIT-mean*mean,1.e-10))
    return mean,std

class Predict(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp = nn.Linear(SOURCES*D,WIDTH)
        self.out = nn.Linear(WIDTH,D)

    def __call__(self,x):
        def linear(x,layer):
            value = x.astype(mx.float16) @ layer.weight.astype(mx.float16).T
            return value.astype(mx.float32)+layer.bias
        a = linear(x,self.inp)
        z = a*mx.rsqrt(mx.mean(a*a,axis=-1,keepdims=True)+1.e-5)
        return linear(nn.silu(z),self.out)

def save(model,norms):
    values = [*norms,model.inp.weight.astype(mx.float16),model.inp.bias,
              model.out.weight.astype(mx.float16),model.out.bias]
    with open('draft.bin','wb') as f:
        f.write(struct.pack('<8sIII',b'BCDRAFT1',SOURCES,D,WIDTH))
        for v in values:
            a = np.array(v)
            if not np.isfinite(a).all():
                raise ValueError('nonfinite parameter')
            f.write(a.tobytes(order='C'))

def main():
    start = time.monotonic()
    mx.random.seed(SEED)
    rng = np.random.default_rng(SEED)
    model = Predict()
    optimizer = optim.AdamW(learning_rate=.001,weight_decay=.02,bias_correction=True)
    emb = vocabulary()
    x,h,labels = arrays('train',emb)
    if len(x)!=STEPS*WINDOWS:
        raise ValueError('incomplete training file')
    ids = index(labels)
    head = emb[ids].astype(mx.float16)
    mean,std = normalize(x)
    origin,scale = normalize(h)
    inv = 1/std
    norms = (mean,inv,origin,scale)
    mx.eval(norms,head)
    def transform(a):
        return mx.clip((a.astype(mx.float32)-mean)*inv,-6.,6.).astype(mx.float16)
    x = mx.concatenate([transform(x[i:i+4096]) for i in range(0,len(x),4096)])
    mx.eval(x)
    def logits(y):
        return (y.astype(mx.float16)@head.T).astype(mx.float32)
    def loss(model,features,hidden):
        pred = model(features)
        ref = hidden.astype(mx.float32)
        actual = origin+scale*pred
        # The target distribution is restricted to the same output view.
        gold = mx.softmax(logits(ref)*2.,axis=-1)
        ce = -mx.sum(gold*nn.log_softmax(logits(actual),axis=-1),axis=1)
        reg = mx.mean(mx.square(pred-(ref-origin)/scale),axis=1)
        return mx.mean(ce+.5*reg)
    grad_fn = nn.value_and_grad(model,loss)
    rows = []
    best = -1
    for epoch in range(EPOCHS):
        lr = .00008+.0014*(.5+.5*math.cos(math.pi*epoch/(EPOCHS-1)))
        optimizer.learning_rate = lr
        order = rng.permutation(FIT).astype(np.int32)
        total = mx.array(0.)
        for j in range(0,FIT,BS):
            ix = mx.array(order[j:j+BS])
            value,grads = grad_fn(model,x[ix],h[ix])
            optimizer.update(model,grads)
            total = total+value
            mx.eval(model.parameters(),optimizer.state,total)
        hits = 0
        for j in range(FIT,len(x),BS):
            query = origin+scale*model(x[j:j+BS])
            pred = ids[mx.argmax(logits(query),axis=1)]
            hits += int(mx.sum(pred==labels[j:j+BS]).item())
        current = float(total.item())/(FIT//BS)
        if not math.isfinite(current):
            raise ValueError('nonfinite loss')
        if hits>best:
            save(model,norms)
            best = hits
        rows.append(dict(epoch=epoch+1,learning_rate=lr,mean_loss=current,hits=hits,
                         positions=len(x)-FIT,best_hits=best))
        print(epoch+1,round(current,4),hits,len(x)-FIT,round(time.monotonic()-start,1),flush=True)
    write('fit.csv',rows)
    write('draft.csv',[dict(width=WIDTH,inputs=SOURCES*D,output=D,examples=FIT,
         selected_epoch=next(r['epoch'] for r in rows if r['hits']==best),
         file_bytes=Path('draft.bin').stat().st_size,sha256=digest('draft.bin'))])

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width',type=int,choices=(256,640),default=WIDTH)
    WIDTH = parser.parse_args().width
    main()
