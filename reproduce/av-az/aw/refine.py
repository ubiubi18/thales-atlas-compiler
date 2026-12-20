"""AW follow-up. Jointly update each two-weight code using the full input Gram matrix."""
import argparse, csv, hashlib
from pathlib import Path
import numpy as np
from build import encode, levels
from model import HEADER, MAGIC, MATRICES, SHAPES, L, codebook, decode, forward, panel, read_original, read_pack, score, write

def improve(w,gram,kind,buf,levels):
    """Two deterministic sweeps, exact 256-way local search at fixed FP16 headers."""
    count=w.size//256
    rows,cols=w.shape
    headers=np.frombuffer(buf,'<f2',count*2).reshape(-1,2).astype('f4')
    base,step=[np.repeat(a,256).reshape(w.shape) for a in headers.T]
    choice=np.frombuffer(buf,'u1',w.size//2,4*count).copy().reshape(rows,-1)
    original=decode(buf,kind,levels,w.shape)
    out=original.copy()
    lut=codebook(kind,levels)
    g=gram.copy()
    g.flat[::cols+1]+=.03*np.trace(g)/cols
    residual=(out.astype('f8')-w)@g
    changes=0
    for indices in (range(0,cols,2),range(cols-2,-1,-2)):
        for j in indices:
            pair=slice(j,j+2)
            gg=g[pair,pair]
            # For a pair change d, the regularized error changes by
            # 2 d dot residual[pair] + d G[pair,pair] d^T.
            mu,a=base[:,j:j+1],step[:,j:j+1]
            old=out[:,pair]
            linear=((old-mu).astype('f8')@gg-residual[:,pair])/a
            cost=np.sum((lut@gg)*lut,axis=1)-2*(linear@lut.T)
            key=cost.argmin(1)
            new=mu+a*lut[key]
            delta=new.astype('f8')-old
            gain=np.sum(delta*(2*residual[:,pair]+delta@gg),axis=1)
            accept=gain<0
            delta[~accept]=0.
            residual+=delta@g[pair,:]
            changes+=int(accept.sum())
            choice[accept,j//2]=key[accept]
            old[accept]=new[accept]
    blob=buf[:4*count]+choice.tobytes()
    np.testing.assert_array_equal(decode(blob,kind,levels,w.shape),out)
    def energy(x,c):
        diff=x.astype('f8')-w
        return float(np.sum((diff@c)*diff))
    if energy(out,g)>energy(original,g)+1.e-10:raise ValueError('increased regularized error')
    return blob,out,changes,energy(out,gram)/energy(original,gram)

def build(work):
    src=read_original(work/'original.bin')
    cal=panel(work,'cal')
    table=levels()
    gram={}
    def capture(k,x):
        if k!='vocab':
            a=x.reshape(-1,x.shape[-1]).astype('f8')
            gram[k]=a.T@a/len(a)
    forward(src,cal,capture)
    with (work/'selection.csv').open() as f:
        scales={(r['matrix'],r['method']):float(r['multiplier']) for r in csv.DictReader(f)}
    ref=read_pack(work/'scalar.aw')
    base=encode(src['vocab'],0,scales['vocab','scalar'],table)
    np.testing.assert_array_equal(decode(base,0,table,src['vocab'].shape),ref['vocab'])
    keys=[k for k in MATRICES if k!='vocab']
    data={'vocab':[(0,base,ref['vocab'],0.)]}
    stats=[]
    for k in keys:
        w=src[k]
        data[k]=[]
        for kind,name in enumerate(('scalar','polar')):
            buf=encode(w,kind,scales[k,name],table)
            blob,q,changes,ratio=improve(w,gram[k],kind,buf,table)
            diff=q.astype('f8')-w
            error=np.sum((diff@gram[k])*diff)
            data[k].append((kind,blob,q,error))
            stats.append(dict(matrix=k,grid=name,pair_updates=changes,projection_error_ratio=ratio))
    scalar={k:0 for k in MATRICES}
    polar={k:int(k!='vocab') for k in MATRICES}
    local={k:int(k!='vocab' and data[k][1][3]<data[k][0][3]) for k in MATRICES}
    guided=scalar.copy()
    steps=[]
    for i in range(L):
        group=[k for k in keys if k.endswith(str(i))]
        cases={'scalar':scalar,'polar':polar,'local':local}
        losses={}
        for name,candidate in cases.items():
            trial={**guided,**{k:candidate[k] for k in group}}
            model={**src,**{k:data[k][v][2] for k,v in trial.items()}}
            losses[name]=score(model,cal)[:,:,0].mean()
        winner=min(losses,key=losses.get)
        guided.update({k:cases[winner][k] for k in group})
        steps.append(dict(layer=i,**losses,winner=winner))
        print(steps[-1],flush=True)
    records=[]
    for name,pick in [('cd_scalar',scalar),('cd_mixed',polar),('cd_local',local),('cd_guided',guided)]:
        path=work/(name+'.aw')
        with path.open('wb') as f:
            f.write(MAGIC+HEADER+table.tobytes())
            for k in SHAPES:
                if k in pick:
                    kind,blob,_,_=data[k][pick[k]]
                    f.write(bytes([kind])+blob)
                else:
                    f.write(src[k].tobytes())
        check=read_pack(path)
        for k in MATRICES:np.testing.assert_array_equal(check[k],data[k][pick[k]][2])
        if path.stat().st_size!=(work/'scalar.aw').stat().st_size:raise ValueError('size change')
        records.append(dict(method=name,bytes=path.stat().st_size,polar=sum(pick.values()),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    write(work/'refined-packs.csv',records)
    write(work/'refined-calibration.csv',steps)
    write(work/'refined-errors.csv',stats)
    write(work/'refined-grids.csv',[dict(matrix=k,local=local[k],guided=guided[k]) for k in MATRICES])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    build(p.parse_args().work)
