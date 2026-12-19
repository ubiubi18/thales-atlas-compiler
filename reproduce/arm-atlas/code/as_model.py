"""AS01 models. Fit shared projections to pairs of input channels on 16 output rows."""
import io
import itertools
import struct
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from an_model import Net, angles, pack, unpack

MODES = ('dense', 'q4', 'q3', 'vq', 'even', 'thales', 'pairs', 'learned')
SIZES = dict(dense=303772, q4=82588, q3=67996, vq=67228,
             even=67996, thales=67996, pairs=67996, learned=67996)
NAMES = ('qkv','out','up','down')


def maps(net):
    for block in net.blocks:
        for name in NAMES:
            yield block, name, getattr(block,name)


def half(x):
    return x.to(torch.float16).float()


def fp16(x):
    return x.detach().numpy().astype('<f2').tobytes()


@torch.no_grad()
def moments(net, windows):
    """Second moments of each input pair, including within-pair covariance."""
    result = []
    def capture(_, args):
        x = args[0].reshape(-1,args[0].shape[-1]//2,2).transpose(0,1).double()
        result.append((x.transpose(1,2) @ x)/x.shape[1])
    handles = [module.register_forward_pre_hook(capture) for _,_,module in maps(net)]
    try:
        net(windows)
    finally:
        for h in handles:
            h.remove()
    assert len(result)==8 and all(torch.isfinite(c).all() for c in result)
    return result


@torch.no_grad()
def fit(w, moment, mode):
    """Choose one pair of axes per tile and one member per output."""
    m,n = w.shape
    p = w.double().reshape(m,n//2,2).transpose(0,1)
    axes = angles(mode=='even').double()
    free = mode in ('pairs','learned')
    options = list(itertools.combinations(range(8),2)) if free else [(i,i+4) for i in range(4)]
    options = torch.tensor(options)
    cov = moment + 1e-10*torch.eye(2)
    if not free:
        cov = torch.eye(2,dtype=p.dtype).expand(n//2,2,2)
    target = p @ cov
    for step in range(7 if mode=='learned' else 1):
        dot = target @ axes.T
        squared = ((axes @ cov)*axes).sum(-1).clamp_min(1e-12)
        energy = dot.square()/squared[:,None,:]
        both = energy.reshape(-1,16,8)[:,:,options]
        best = both.amax(-1).sum(1).argmax(-1)
        frame = options[best]
        choices = energy.reshape(-1,16,8).gather(2,frame[:,None,:].expand(-1,16,-1))
        selector = choices.argmax(2)
        index = frame.gather(1,selector).reshape(n//2,m)
        values = (dot/squared[:,None,:]).gather(2,index[...,None]).squeeze(-1)
        if step==0:
            initial = index.clone()
        if mode!='learned' or step==6:
            break
        # With the current coefficients fixed, solve eight weighted 2x2 least
        # squares problems. Refit coefficients after normalizing each axis.
        for a in range(8):
            v = values*(index==a)
            system = (v.square().sum(1)[:,None,None]*cov).sum(0)
            rhs = (v[:,:,None]*target).sum((0,1))
            update = torch.linalg.solve(system+1e-12*torch.eye(2),rhs)
            if update.norm()>1e-9:
                axes[a] = F.normalize(update,dim=0)
    return axes.float(),frame,selector,index.T.contiguous(),values.T.contiguous().float(),initial.T


class Quant(nn.Module):
    """Uniform odd levels, one learned positive scale per group and a straight-through round."""
    def __init__(self, value, bits, group):
        super().__init__()
        self.bits = bits
        self.limit = (1<<bits)-1
        self.value = nn.Parameter(value.clone())
        groups = value.reshape(-1,group)
        scale = groups.abs().amax(1,keepdim=True).clamp_min(1e-5)/self.limit
        for _ in range(5):
            q = self.encode(groups/scale)*2-self.limit
            scale = ((q*groups).sum(1,keepdim=True)/q.square().sum(1,keepdim=True)).clamp_min(1e-7)
        self.log_scale = nn.Parameter(scale.log())

    def encode(self,x):
        return ((x+self.limit)*.5).round().clamp(0,self.limit)

    def components(self):
        scale = half(self.log_scale.exp()).clamp_min(2**-23)
        x = self.value.reshape(len(scale),-1)/scale
        return scale,x

    def forward(self):
        scale,x = self.components()
        bounded = x.clamp(-self.limit,self.limit)
        q = self.encode(x.detach())*2-self.limit
        return ((q + (bounded-bounded.detach()))*scale).reshape_as(self.value)

    @torch.no_grad()
    def codes(self):
        s,x = self.components()
        return s, self.encode(x).long().reshape_as(self.value)


class Projection(nn.Module):
    def __init__(self, weight, moment, mode):
        super().__init__()
        axes, self.frame, self.selector, self.index, value, initial = fit(weight,moment,mode)
        self.changed = int((self.index!=initial).sum())
        self.base = axes
        self.theta = None
        if mode=='learned':
            self.theta = nn.Parameter(torch.atan2(axes[:,1],axes[:,0]))
        self.quant = Quant(value,4,16)

    def axes(self):
        if self.theta is None:
            return half(self.base)
        return half(torch.stack([self.theta.cos(),self.theta.sin()],1))

    def weight(self):
        return (self.quant()[...,None]*self.axes()[self.index]).flatten(1)

    def forward(self,x):
        return F.linear(x,self.weight())


class Scalar(nn.Module):
    def __init__(self, weight, bits):
        super().__init__()
        self.quant = Quant(weight,bits,weight.shape[1] if bits==3 else 16)

    def weight(self):
        return self.quant()

    def forward(self,x):
        return F.linear(x,self.weight())


class Dictionary(nn.Module):
    """Ordinary 32-vector dictionary per matrix. One scale per 16 input pairs."""
    def __init__(self, weight):
        super().__init__()
        x = weight.reshape(-1,16,2)
        scale = x.square().mean((1,2)).sqrt().clamp_min(1e-6)
        normalized = (x/scale[:,None,None]).reshape(-1,2)
        init = torch.randperm(len(normalized),generator=torch.Generator().manual_seed(917))[:32]
        table = normalized[init].clone()
        for _ in range(16):
            distances = table.square().sum(1) - 2*normalized@table.T
            ids = distances.argmin(1)
            for i in range(32):
                assigned = normalized[ids==i]
                if len(assigned):
                    table[i] = assigned.mean(0)
        self.ids = ids.reshape(-1,16)
        self.table = nn.Parameter(table)
        self.log_scale = nn.Parameter(scale.log())
        self.shape = weight.shape

    def weight(self):
        return (half(self.table)[self.ids]*half(self.log_scale.exp())[:,None,None]).reshape(self.shape)

    def forward(self,x):
        return F.linear(x,self.weight())


def convert(net, mode, covariance):
    for (block,name,module),moment in zip(maps(net),covariance,strict=True):
        w = module.value.detach()
        if mode=='dense':
            continue
        if mode=='vq':
            item = Dictionary(w)
        elif mode in ('q3','q4'):
            item = Scalar(w,int(mode[-1]))
        else:
            item = Projection(w,moment,mode)
        setattr(block,name,item)
    return net


def common(net):
    return [net.tok,net.pos,net.gain,*[gain for block in net.blocks for gain in (block.g1,block.g2)]]


@torch.no_grad()
def encode(net, mode):
    out = bytearray(struct.pack('<4s6I',b'AS01',64,128,4,64,MODES.index(mode),2))
    for value in common(net):
        out.extend(fp16(value))
    for _,_,mat in maps(net):
        if mode=='dense':
            out.extend(mat.weight().numpy().astype('<f4').tobytes())
        elif mode=='vq':
            out.extend(fp16(mat.table))
            out.extend(fp16(mat.log_scale.exp()))
            out.extend(pack(mat.ids,5))
        elif mode in ('q3','q4'):
            scale, codes = mat.quant.codes()
            out.extend(fp16(scale))
            out.extend(pack(codes,mat.quant.bits))
        else:
            scale, codes = mat.quant.codes()
            out.extend(fp16(mat.axes()))
            out.extend(pack(mat.frame,3))
            out.extend(pack(mat.selector,1))
            out.extend(fp16(scale.reshape(codes.shape[0],-1).T.contiguous()))
            out.extend(pack(codes.T.contiguous(),4))
    assert len(out)==SIZES[mode]
    return bytes(out)


@torch.no_grad()
def decode(data):
    f = io.BytesIO(data)
    magic,d,h,heads,ctx,tag,layers = struct.unpack('<4s6I',f.read(28))
    assert (magic,d,h,heads,ctx,layers)==(b'AS01',64,128,4,64,2)
    mode = MODES[tag]
    assert len(data)==SIZES[mode]
    model = Net('dense')
    def halfs(count):
        return torch.from_numpy(np.frombuffer(f.read(2*count),dtype='<f2').astype('f4'))
    for t in common(model):
        t.copy_(halfs(t.numel()).reshape_as(t))
    for _,_,mat in maps(model):
        m,n = mat.value.shape
        k = m*n//2
        if mode=='dense':
            w = torch.from_numpy(np.frombuffer(f.read(4*m*n),dtype='<f4').copy())
        elif mode=='vq':
            table = halfs(64).reshape(32,2)
            scale = halfs(k//16)
            ids = unpack(f.read(k*5//8),5).reshape(-1,16)
            w = table[ids]*scale[:,None,None]
        elif mode in ('q3','q4'):
            bits = int(mode[-1])
            group = n if bits==3 else 16
            scale = halfs(m*n//group)
            ids = unpack(f.read(m*n*bits//8),bits)
            w = (ids.float().reshape(-1,group)*2-(2**bits-1))*scale[:,None]
        else:
            axes = halfs(16).reshape(8,2)
            frame = unpack(f.read(6*k//128),3).reshape(-1,2)
            assert (frame[:,0]<frame[:,1]).all()
            selector = unpack(f.read(k//8),1).reshape(-1,16)
            ids = frame.gather(1,selector).reshape(n//2,m)
            scale = halfs(k//16).reshape(n//32,m)
            codes = unpack(f.read(k//2),4).reshape(n//2,m)
            values = (2*codes.float()-15)*scale.repeat_interleave(16,0)
            w = (values[...,None]*axes[ids]).transpose(0,1)
        mat.value.copy_(w.reshape(m,n))
    assert f.tell()==len(data)
    return model.eval()
