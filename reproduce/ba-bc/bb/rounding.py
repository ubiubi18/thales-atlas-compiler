"""Cross-channel discrete coordinate descent, with the original AX affine Q4 grids."""
import ctypes as ct
from pathlib import Path
import numpy as np
from common import G

lib = ct.CDLL(str(Path('sweep.dylib').resolve()))
fp = np.ctypeslib.ndpointer(np.float32, flags='C_CONTIGUOUS')
lib.update.argtypes = [ct.c_int]*3 + [fp]*5
lib.update.restype = ct.c_int

def unpack(words):
    codes = (words[...,None] >> (np.arange(8,dtype=np.uint32)*4)) & 15
    return np.ascontiguousarray(codes.reshape(len(words),-1).T,dtype=np.float32)

def pack(q):
    if not np.all((q >= 0) & (q <= 15) & (np.rint(q) == q)):
        raise ValueError('invalid Q4 value')
    a = np.ascontiguousarray(q.T,dtype=np.uint32).reshape(q.shape[1],-1,8)
    return np.bitwise_or.reduce(a << (np.arange(8,dtype=np.uint32)*4),axis=2)

def affine(q,scale,bias):
    return (q.reshape(len(scale),G,-1)*scale[:,None,:]+bias[:,None,:]).reshape(q.shape)

def block_gram(g,span,penalty):
    if span not in (2,G,0) or penalty < 0:
        raise ValueError('unknown coupling')
    if not span and not penalty:
        return g
    h = g.copy()
    if span == 2:
        for i in range(0,len(h),G):
            sub = h[i:i+G,i:i+G]
            ids = np.arange(G)//2
            sub[ids[:,None] != ids[None,:]] = 0
    if penalty:
        h.flat[::len(h)+1] *= np.float32(1+penalty)
    return h

def sweep(h,scale,q,error,local):
    n,rows = q.shape
    if n%G or rows%4 or rows>3072 or scale.shape!=(n//G,rows) or h.shape!=(n,n) or error.shape!=q.shape:
        raise ValueError('bad shapes')
    for i in range(0,n,G):
        sl = slice(i,i+G)
        # Recompute after earlier blocks. Inside the tile update the remaining
        # derivatives for every changed channel, including signed MLX scales.
        if local:
            grad = h[sl,sl] @ error[sl]
        else:
            grad = h[sl] @ error
        sub = np.ascontiguousarray(h[sl,sl])
        rc = lib.update(G,rows,G,sub,scale[i//G],q[sl],error[sl],grad)
        if rc:
            raise ValueError('sweep error '+str(rc))

def refine(q0,scale,bias,ref,g,span,penalty,rounds):
    q = q0.copy()
    h = block_gram(g,span,penalty)
    for _ in range(rounds):
        error = affine(q,scale,bias)-ref
        sweep(h,scale,q,error,span!=0)
        yield q

def loss(g,error):
    full = np.sum(error*(g@error),dtype=np.float64)
    diag = np.sum((error*error)*np.diag(g)[:,None],dtype=np.float64)
    if not 0 <= full < np.inf or not 0 <= diag < np.inf:
        raise ValueError('nonfinite loss')
    return full,diag
