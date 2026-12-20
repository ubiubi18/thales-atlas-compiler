"""AS02. Share an orthogonal frame across all output rows, keep both coordinates."""
import io
import math
import struct
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from an_model import Net, pack, unpack, floats
from as_model import Quant, common, fp16, half, maps

MODES = ('atlas3','plain4','atlas4')
SIZE = 67996
# Half-angle tangents for the Thales directions (1,0), (12,5), (1,1), (5,12).
INITIAL = torch.tensor([0.,.2,math.sqrt(2)-1,2/3])


def frame(t):
    # The points ((1+c)/2, s/2) are on the circle with diameter [0,1].
    square = t*t
    return (1-square)/(1+square), (2*t)/(1+square)


def rotate(w, t, inverse=False):
    a,b = w.reshape(*w.shape[:-1],-1,2).unbind(-1)
    c,s = frame(t)
    if inverse:
        s = -s
    return torch.stack((a*c+b*s,b*c-a*s),-1).flatten(-2)


@torch.no_grad()
def select(w, moment, bits, group):
    """Choose one of four orientations per input pair using training moments only."""
    m,n = w.shape
    slopes = half(INITIAL)
    candidates = rotate(w[None],slopes[:,None,None])
    choices = torch.zeros(n//2,dtype=torch.long)
    x = w
    limit = (1<<bits)-1
    for _ in range(4):
        scale = Quant(x,bits,group).components()[0].repeat_interleave(group).reshape(m,n)
        levels = ((candidates/scale+limit)*.5).round().clamp(0,limit)*2-limit
        diff = rotate(levels*scale,slopes[:,None,None],True)-w
        diff = diff.reshape(4,m,n//2,2).double()
        # Sum the expected squared output error for the pair over all rows.
        cost = torch.einsum('ampi,pij,ampj->ap',diff,moment,diff)
        choices = cost.argmin(0)
        x = rotate(w,slopes[choices])
    return choices,x


class Shared(nn.Module):
    def __init__(self,w,moment,mode,table):
        super().__init__()
        bits = 3 if mode=='atlas3' else 4
        group = w.shape[1] if bits==3 else 64
        self.theta = None
        self.index = None
        if mode!='plain4':
            ids,w = select(w,moment,bits,group)
            if bits==3:
                self.theta = table
                self.index = ids
            else:
                self.theta = nn.Parameter(INITIAL[ids])
        self.quant = Quant(w,bits,group)

    def weight(self):
        w = self.quant()
        if self.theta is None:
            return w
        t = half(self.theta)
        return rotate(w,t if self.index is None else t[self.index],True)

    def forward(self,x):
        return F.linear(x,self.weight())


def convert(net,mode,moments):
    assert mode in MODES
    for i,((block,name,module),cov) in enumerate(zip(maps(net),moments,strict=True)):
        if i%2==0:
            table = nn.Parameter(INITIAL.clone())
        setattr(block,name,Shared(module.value.detach(),cov,mode,table))
    return net


def quant_rows(value,bits):
    limit = (1<<(bits-1))-1
    scale = half(value.abs().amax(1,keepdim=True)/limit).clamp_min(2**-24)
    codes = (value/scale).round().clamp(-limit,limit).long() + limit
    return scale,codes


def packed_rows(value,bits):
    scale,codes = quant_rows(value,bits)
    # an_model.pack accepts at most one byte per code.
    array = codes.numpy().reshape(-1,1)
    packed = np.packbits(((array>>np.arange(bits))&1).astype('u1'),bitorder='little')
    return fp16(scale)+packed.tobytes()


@torch.no_grad()
def encode(net,mode):
    out = bytearray(struct.pack('<4s6I',b'AS02',64,128,4,64,MODES.index(mode),2))
    tok,pos,*gains = common(net)
    if mode=='atlas3':
        out.extend(fp16(tok))
        out.extend(fp16(pos))
    else:
        out.extend(packed_rows(tok,12))
        out.extend(packed_rows(pos,13))
    for g in gains:
        out.extend(floats(g) if mode=='plain4' else fp16(g))
    for block in net.blocks:
        layers = block.matrices()
        parts = [layer.quant.codes() for layer in layers]
        scales = torch.cat([s.flatten() for s,_ in parts])
        assert (scales>0).all() and torch.isfinite(scales).all()
        if mode=='atlas3':
            # 448 positive row scales per layer leave 448 sign bits. Use all
            # 320 bits for 160 indices and 128 bits for the two slope tables.
            aux = pack(torch.cat([l.index for l in layers]),2)
            aux += fp16(layers[0].theta)+fp16(layers[2].theta)
            signs = unpack(aux,1).bool()
            assert signs.numel()==scales.numel()==448
            scales = torch.where(signs,-scales,scales)
        if mode=='atlas4':
            for layer in layers:
                out.extend(fp16(layer.theta))
        out.extend(fp16(scales))
        for _,codes in parts:
            out.extend(pack(codes,3 if mode=='atlas3' else 4))
    assert len(out)==SIZE
    return bytes(out)


@torch.no_grad()
def decode(data):
    src = io.BytesIO(data)
    magic,d,h,heads,ctx,tag,layers = struct.unpack('<4s6I',src.read(28))
    assert len(data)==SIZE and (magic,d,h,heads,ctx,layers)==(b'AS02',64,128,4,64,2)
    mode = MODES[tag]
    net = Net('dense')

    def halves(n,f=src):
        return torch.from_numpy(np.frombuffer(f.read(n*2),dtype='<f2').astype('f4'))

    tok,pos,*gains = common(net)
    for t,bits in ((tok,12),(pos,13)):
        if mode=='atlas3':
            t.copy_(halves(t.numel()).reshape_as(t))
        else:
            scale = halves(len(t))[:,None]
            q = unpack(src.read(t.numel()*bits//8),bits).reshape_as(t)
            assert q.max()<2**bits-1 and (scale>0).all()
            t.copy_(scale*(q-((1<<(bits-1))-1)))
    for g in gains:
        if mode=='plain4':
            g.copy_(torch.from_numpy(np.frombuffer(src.read(256),dtype='<f4').copy()))
        else:
            g.copy_(halves(64))
    for block in net.blocks:
        if mode=='atlas4':
            slopes = halves(160)
        scale = halves(448 if mode=='atlas3' else 512)
        if mode=='atlas3':
            extra = pack((scale<0).long(),1)
            ids = unpack(extra[:40],2)
            table = halves(8,io.BytesIO(extra[40:])).reshape(2,4)
            slopes = torch.cat((table[0,ids[:64]],table[1,ids[64:]]))
            scale = scale.abs()
        assert (scale>0).all()
        offset = pair = 0
        for mat in block.matrices():
            m,n = mat.value.shape
            bits,group = (3,n) if mode=='atlas3' else (4,64)
            count = m*n//group
            ids = unpack(src.read(m*n*bits//8),bits)
            w = ((ids.float().reshape(count,group)*2-(2**bits-1))*
                 scale[offset:offset+count,None]).reshape(m,n)
            if mode!='plain4':
                w = rotate(w,slopes[pair:pair+n//2],True)
            mat.value.copy_(w)
            offset += count
            pair += n//2
        assert offset==len(scale) and pair==160
    assert src.tell()==SIZE and all(torch.isfinite(t).all() for t in net.parameters())
    return net.eval()
