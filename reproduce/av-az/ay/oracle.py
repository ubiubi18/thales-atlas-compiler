"""Independent FP32 NumPy oracle for the 110M target, teacher-forced."""
import numpy as np
from prepare import TARGET,digest

D,F,L,V,H,B,T=768,2048,12,32000,64,8,16
def norm(x,w):
    return x*w/np.sqrt((x*x).mean(-1,keepdims=True)+np.float32(1.e-5))

def main():
    if digest('target.bin')!=TARGET:raise ValueError('target checksum')
    ids=np.fromfile('oracle.u16','<u2').reshape(B,T)
    keys=np.column_stack([np.ones(B,dtype='<u2'),ids[:,:-1]])
    with open('target.bin','rb') as f:
        if np.fromfile(f,'<i4',7).tolist()!=[D,F,L,12,12,V,1024]:raise ValueError('dimensions')
        def read(*shape):return np.fromfile(f,'<f4',int(np.prod(shape))).reshape(shape)
        embed=read(V,D)
        att=read(L,D)
        q,k,v,o=[read(L,D,D) for _ in range(4)]
        ff=read(L,D)
        gate,down,up=read(L,F,D),read(L,D,F),read(L,F,D)
        last=read(D)
        if len(f.read())!=1024*H*4:raise ValueError('trailing arrays')
    x=embed[keys]
    mask=np.triu(np.full((T,T),-np.inf,'f4'),1)
    theta=np.arange(T)[:,None]/10000.**(np.arange(0,H,2)/H)
    c=np.cos(theta)[:,None,:].astype('f4')
    s=np.sin(theta)[:,None,:].astype('f4')
    def rotated(a):
        u,z=a[...,::2],a[...,1::2]
        return np.stack((c*u-s*z,s*u+c*z),axis=-1).reshape(a.shape)
    for i in range(L):
        a=norm(x,att[i])
        qa,ka,va=[(a@w[i].T).reshape(B,T,12,H) for w in (q,k,v)]
        p=rotated(qa).transpose(0,2,1,3)@rotated(ka).transpose(0,2,3,1)/8+mask
        e=np.exp(p-p.max(-1,keepdims=True))
        y=((e/e.sum(-1,keepdims=True))@va.transpose(0,2,1,3)).transpose(0,2,1,3)
        x=x+y.reshape(B,T,D)@o[i].T
        a=norm(x,ff[i])
        g=a@gate[i].T
        x=x+(g*(a@up[i].T)/(1+np.exp(-g)))@down[i].T
    logits=norm(x,last)@embed.T
    best=logits.argmax(-1)
    logits-=logits.max(-1,keepdims=True)
    loss=np.log(np.exp(logits).sum(-1,dtype='f8'))-np.take_along_axis(logits,ids[:,:,None],axis=-1)[:,:,0]
    if not np.isfinite(loss).all():raise ValueError('infinite loss')
    with open('oracle.ref','wb') as f:
        f.write(best.astype('<u2').tobytes())
        f.write(loss.astype('<f4').tobytes())
    print('Independent reference',loss.size,int((best==ids).sum()),loss.mean())

if __name__=='__main__':main()
