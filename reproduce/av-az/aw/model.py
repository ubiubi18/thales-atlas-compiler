"""NumPy reference for the tied TinyLlamas stories15M legacy layout. See NOTICE.md."""
from pathlib import Path
import csv, hashlib, struct
import numpy as np

L,D,F,T,V,H=6,288,768,64,32000,48
HEADER=struct.pack('<7i',D,F,L,6,6,V,256)
MAGIC=b'AW15V001'
MODEL_HASH='cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a'
SHAPES={'vocab':(V,D),'att':(L,D)}
for part,r,c in [('q',D,D),('k',D,D),('v',D,D),('o',D,D),('ff',L,D),
                 ('gate',F,D),('down',D,F),('up',F,D)]:
    if part=='ff':SHAPES[part]=(r,c)
    else:
        for i in range(L):SHAPES[part+str(i)]=(r,c)
SHAPES.update(last=(D,),legacy=(256,H))
MATRICES=[k for k in SHAPES if k not in ('att','ff','last','legacy')]
ANGLE=(np.arange(32,dtype='f8')+.5)*np.pi/16
DIRECTIONS=np.stack((np.cos(ANGLE),np.sin(ANGLE)),axis=1).astype('f4')
COS_ANGLES=np.arange(T,dtype='f4')[:,None]/np.power(np.float32(10000),np.arange(0,H,2,dtype='f4')/H)
COS,SIN=np.cos(COS_ANGLES)[:,None,:],np.sin(COS_ANGLES)[:,None,:]
MASK=np.triu(np.full((T,T),-np.inf,'f4'),1)

def write(path,rows):
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

def panel(root,name):
    filename=name+'.csv' if name in ('confirm','replicate') else 'panels.csv'
    with (Path(__file__).parent/'results'/filename).open() as f:
        row=next(x for x in csv.DictReader(f) if x['panel']==name)
    blob=(root/(name+'.u16')).read_bytes()
    if hashlib.sha256(blob).hexdigest()!=row['sha256_uint16le']:raise ValueError('wrong panel')
    return np.frombuffer(blob,'<u2').reshape(int(row['stories']),T)

def read_original(path):
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=MODEL_HASH or not data.startswith(HEADER):
        raise ValueError('wrong checkpoint')
    model={}
    pos=len(HEADER)
    for k,shape in SHAPES.items():
        w=np.frombuffer(data,'<f4',int(np.prod(shape)),pos).reshape(shape)
        model[k]=w
        pos+=w.nbytes
    if pos!=len(data):raise ValueError('checkpoint layout')
    return model

def codebook(kind,levels):
    code=np.arange(256)
    if kind==0:
        both=np.r_[levels[0],-levels[0]]
        return np.stack((both[code&15],both[code>>4]),axis=1)
    if kind==1:
        return DIRECTIONS[code&31]*levels[1,code>>5,None]
    if kind==2:
        return np.stack((code&15,code>>4),axis=1).astype('f4')
    raise ValueError('bad table ID')

def decode(buf,kind,levels,shape):
    count=int(np.prod(shape))//256
    h=np.frombuffer(buf,'<f2',count*2).reshape(-1,2).astype('f4')
    code=np.frombuffer(buf,'u1',count*128,4*count)
    values=codebook(kind,levels)[code].reshape(-1,256)
    return (h[:,:1]+h[:,1:]*values).reshape(shape)

def read_pack(path):
    src=path.read_bytes()
    if not src.startswith(MAGIC+HEADER):raise ValueError('format')
    pos=len(MAGIC+HEADER)
    levels=np.frombuffer(src,'<f4',16,pos).reshape(2,8)
    pos+=64
    model={}
    for k,shape in SHAPES.items():
        n=int(np.prod(shape))
        if k in MATRICES:
            kind=src[pos]
            pos+=1
            size=n//256*132
            model[k]=decode(memoryview(src)[pos:pos+size],kind,levels,shape)
        else:
            size=n*4
            model[k]=np.frombuffer(src,'<f4',n,pos).reshape(shape)
        pos+=size
    if pos!=len(src) or any(not np.isfinite(a).all() for a in model.values()):
        raise ValueError('invalid contents')
    return model

def rotate(y):
    a,b=y[...,0::2],y[...,1::2]
    return np.stack((a*COS-b*SIN,a*SIN+b*COS),axis=-1).reshape(y.shape)

def norm(x,w):
    return x*(w/np.sqrt(np.mean(x*x,-1,keepdims=True)+np.float32(1e-5)))

def forward(model,tokens,tap=None):
    """Teacher forcing. Collect the projection inputs on the unmodified model."""
    ids=np.empty_like(tokens)
    ids[:,0]=1
    ids[:,1:]=tokens[:,:-1]
    x=model['vocab'][ids]
    batch=len(ids)
    def linear(name,a):
        key=name+str(i)
        if tap is not None:tap(key,a)
        return a@model[key].T
    for i in range(L):
        a=norm(x,model['att'][i])
        q,k,v=[linear(name,a).reshape(batch,T,D//H,H) for name in 'qkv']
        q=rotate(q).transpose(0,2,1,3)
        k=rotate(k).transpose(0,2,3,1)
        s=(q@k)*np.float32(H**-.5)+MASK
        p=np.exp(s-s.max(axis=-1,keepdims=True))
        context=(p/p.sum(axis=-1,keepdims=True))@v.transpose(0,2,1,3)
        x=x+linear('o',context.transpose(0,2,1,3).reshape(batch,T,D))
        a=norm(x,model['ff'][i])
        g,u=linear('gate',a),linear('up',a)
        x=x+linear('down',u*g/(1+np.exp(-g)))
    final=norm(x,model['last'])
    if tap is not None:tap('vocab',final)
    return final

def score(model,tokens,chunk=128):
    output=[]
    h=forward(model,tokens).reshape(-1,D)
    flat=tokens.ravel()
    for start in range(0,len(flat),chunk):
        z=h[start:start+chunk]@model['vocab'].T
        targets=flat[start:start+chunk]
        pred=z.argmax(axis=1)
        z-=z.max(axis=1,keepdims=True)
        nll=np.log(np.exp(z).sum(axis=1,dtype='f8'))-z[np.arange(len(z)),targets]
        output.append(np.stack((nll,pred==targets,pred),axis=1))
    out=np.concatenate(output).reshape(len(tokens),T,3)
    if not np.isfinite(out).all():raise ValueError('nonfinite')
    return out
