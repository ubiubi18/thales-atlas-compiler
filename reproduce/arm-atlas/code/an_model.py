"""Small causal byte transformer. Paired weights share a signed coefficient and one axis."""
import math, struct
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CTX=64
HEADS=4
MODES=('dense','small','thales8','even8','thales2','even2')
SEEDS=(101,211,307,419,523)
PARAMS={'dense':(64,128),'small':(48,116)}

def angles(even):
    if even:
        theta=torch.arange(8,dtype=torch.float64)*math.pi/8
        a=torch.stack([theta.cos(),theta.sin()],dim=1)
    else:
        a=torch.tensor([(1,0),(12,5),(1,1),(5,12),(0,1),(-5,12),(-1,1),(-12,5)],dtype=torch.float64)
    return F.normalize(a,dim=1).float()

def project(w,axes,two=False,restore=False):
    m,n=w.shape
    p=w.reshape(m,n//2,2)
    dots=p@axes.T
    if two:
        # One of four orthogonal frames per 16 outputs and input pair.
        energy=dots.square().reshape(m//16,16,n//2,2,4).amax(3).sum(1)
        frame=energy.argmax(-1).repeat_interleave(16,0)
        first=dots.gather(2,frame.unsqueeze(2)).squeeze(2)
        second=dots.gather(2,(frame+4).unsqueeze(2)).squeeze(2)
        idx=frame+4*(second.abs()>first.abs()).long()
    else:
        idx=dots.abs().argmax(-1)
    value=dots.gather(2,idx.unsqueeze(2)).squeeze(2)
    if restore:
        value=value*(w.norm(dim=1,keepdim=True)/value.norm(dim=1,keepdim=True).clamp_min(1e-10))
    return value,idx

class Linear(nn.Module):
    def __init__(self,n,m,axes,two):
        super().__init__()
        w=torch.randn(m,n)/math.sqrt(n)
        self.index=None
        if axes is not None:
            v,self.index=project(w,axes,two,True)
            self.register_buffer('direction',axes[self.index],persistent=False)
            self.value=nn.Parameter(v)
        else:
            self.value=nn.Parameter(w)
    def weight(self):
        if self.index is None:return self.value
        return (self.value.unsqueeze(-1)*self.direction).flatten(1)
    def forward(self,x):
        return F.linear(x,self.weight())

def norm(x,gain):
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)*gain

class Block(nn.Module):
    def __init__(self,d,h,axes,two):
        super().__init__()
        self.g1=nn.Parameter(torch.ones(d))
        self.g2=nn.Parameter(torch.ones(d))
        self.qkv=Linear(d,3*d,axes,two)
        self.out=Linear(d,d,axes,two)
        self.up=Linear(d,h,axes,two)
        self.down=Linear(h,d,axes,two)
    def matrices(self):
        return self.qkv,self.out,self.up,self.down
    def forward(self,x):
        b,t,d=x.shape
        z=self.qkv(norm(x,self.g1)).reshape(b,t,3,HEADS,d//HEADS)
        q,k,v=z.permute(2,0,3,1,4).unbind(0)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(a.transpose(1,2).reshape(b,t,d))
        return x+self.down(F.relu(self.up(norm(x,self.g2))))

class Net(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.d,self.h=PARAMS.get(mode,(64,128))
        self.axes=None if mode in PARAMS else angles(mode.startswith('even'))
        self.tok=nn.Parameter(torch.randn(256,self.d)*.07)
        self.pos=nn.Parameter(torch.randn(CTX,self.d)*.02)
        self.blocks=nn.ModuleList([Block(self.d,self.h,self.axes,mode.endswith('2')) for _ in range(2)])
        self.gain=nn.Parameter(torch.ones(self.d))
    def forward(self,x):
        h=F.embedding(x,self.tok)+self.pos[:x.shape[1]]
        for layer in self.blocks:h=layer(h)
        return F.linear(norm(h,self.gain),self.tok)

def pack(t,n):
    a=t.cpu().numpy().reshape(-1).astype('u1')
    assert len(a)*n%8==0 and a.max()<2**n
    bits=((a[:,None]>>np.arange(n))&1).astype('u1')
    return np.packbits(bits,bitorder='little').tobytes()

def unpack(b,n):
    return torch.from_numpy((np.unpackbits(np.frombuffer(b,dtype='u1'),bitorder='little')
                            .reshape(-1,n)@(1<<np.arange(n))).astype('int64'))

def floats(t):
    return t.detach().numpy().astype('<f4',copy=False).tobytes()

@torch.no_grad()
def encode(model,post=None):
    if post is not None:assert model.mode=='dense'
    mode=post or model.mode
    axes=angles(mode.startswith('even')) if post and mode.startswith(('thales','even')) else model.axes
    kind={'fp16':3,'q8':4}.get(mode,0 if axes is None else (2 if mode.endswith('2') else 1))
    out=bytearray(struct.pack('<4s6I',b'AN01',model.d,model.h,HEADS,CTX,kind,len(model.blocks)))
    if axes is not None:out.extend(floats(axes))
    for t in (model.tok,model.pos,model.gain):out.extend(floats(t))
    count=pos=groups=total_active=0
    for layer in model.blocks:
        out.extend(floats(layer.g1));out.extend(floats(layer.g2))
        for mat in layer.matrices():
            w=mat.weight()
            if kind==0:out.extend(floats(w))
            elif kind==3:out.extend(w.numpy().astype('<f2').tobytes())
            elif kind==4:
                s=w.abs().amax(1,keepdim=True).clamp_min(1e-8)/127
                out.extend(floats(s));out.extend((w/s).round().clamp(-127,127).to(torch.int8).numpy().tobytes())
            else:
                value,index=project(w,axes,kind==2) if post else (mat.value,mat.index)
                # Input pair first. Each group has 16 contiguous output rows.
                ids=index.T.contiguous()
                count+=ids.numel();pos+=ids.shape[0]
                tile=ids.reshape(-1,16)
                total_active+=int((F.one_hot(tile,8).sum(1)>0).sum());groups+=tile.shape[0]
                if kind==1:
                    out.extend(pack(ids,3))
                else:
                    frames=tile[:,0]%4
                    assert torch.equal((tile%4),frames[:,None].expand_as(tile))
                    out.extend(pack(frames,2));out.extend(pack(tile//4,1))
                out.extend(floats(value.T.contiguous()))
    return bytes(out),dict(pairs=count,positions=pos,tiles=groups,active=total_active)

@torch.no_grad()
def unpack_model(data):
    import io
    f=io.BytesIO(data)
    magic,d,h,heads,ctx,kind,layers=struct.unpack('<4s6I',f.read(28))
    assert magic==b'AN01' and (heads,ctx,layers)==(HEADS,CTX,2)
    model=Net('dense' if d==64 else 'small')
    assert (d,h)==(model.d,model.h) and kind in range(5)
    def arr(shape,dtype='<f4'):
        n=math.prod(shape)*np.dtype(dtype).itemsize
        return torch.from_numpy(np.frombuffer(f.read(n),dtype=dtype).copy().reshape(shape))
    axes=arr((8,2)) if kind in (1,2) else None
    for t in (model.tok,model.pos,model.gain):t.copy_(arr(t.shape))
    for layer in model.blocks:
        for t in (layer.g1,layer.g2):t.copy_(arr(t.shape))
        for mat in layer.matrices():
            m,n=mat.value.shape
            if kind==0:w=arr((m,n))
            elif kind==3:w=arr((m,n),'<f2').float()
            elif kind==4:w=arr((m,1))*arr((m,n),'i1').float()
            else:
                size=m*n//2
                if kind==1:idx=unpack(f.read(size*3//8),3)
                else:
                    frames=unpack(f.read(size//64),2)
                    idx=frames.repeat_interleave(16)+4*unpack(f.read(size//8),1)
                coeff=arr((n//2,m)).T
                w=(coeff.unsqueeze(-1)*axes[idx.reshape(n//2,m).T]).flatten(1)
            mat.value.copy_(w)
    assert not f.read(1)
    return model.eval()
