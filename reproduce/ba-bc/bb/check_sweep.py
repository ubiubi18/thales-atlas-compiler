"""Compare the update against explicit enumeration of all sixteen allowed levels."""
import numpy as np
from rounding import affine, pack, unpack, refine

def check():
    rng = np.random.default_rng(10881)
    x = rng.normal(size=(192,128)).astype('f')
    x[:,64:] += .7*x[:,:64]
    scale = rng.uniform(.03,.12,(2,8)).astype('f')
    scale[:,::2] *= -1
    scale[1,2] = 0
    bias = -7*scale
    ref = rng.normal(0,.35,size=(128,8)).astype('f')
    q0 = rng.integers(0,16,size=(128,8)).astype('f')
    g = (x.T@x)/len(x)
    if not np.array_equal(q0,unpack(pack(q0))):
        raise ValueError('round trip')
    for span,ridge in ((2,0),(64,0),(0,0),(0,.25)):
        q = q0.copy()
        for result in refine(q0,scale,bias,ref,g,span,ridge,2):
            for i in range(len(q)):
                width = span or len(q)
                lo = i//width*width
                err = (affine(q,scale,bias)-ref)[lo:lo+width].astype('d')
                xx = x[:,lo:lo+width].astype('d')
                err[i-lo] = 0
                offset = xx@err
                s,b = scale[i//64],bias[i//64]
                losses = []
                for code in range(16):
                    diff = code*s + b - ref[i]
                    trial = offset + x[:,i,None].astype('d')*diff
                    losses.append((trial*trial).mean(0)+ridge*g[i,i]*diff*diff)
                q[i] = np.where(s==0,q[i],np.argmin(losses,axis=0))
            if not np.array_equal(q,result):
                raise ValueError('brute force mismatch')
    print('8192 coordinate decisions verified')

if __name__ == '__main__':
    check()
