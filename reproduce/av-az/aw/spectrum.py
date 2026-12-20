"""Directional controls for AW. Preserve the spectrum while disrupting channel alignment."""
import argparse, csv, hashlib
from pathlib import Path
import numpy as np
from model import HEADER,MAGIC,SHAPES,panel,read_original,read_pack,score,write
from coupling import moments_for,block_diagonal
from refine import improve

def convert(work):
    src=read_original(work/'original.bin')
    grams=moments_for(work,src,'cal')
    rng=np.random.default_rng(20261220)
    fixed=(work/'fixed.aw').read_bytes()
    base=len(MAGIC+HEADER)
    levels=np.frombuffer(fixed,'<f4',16,base).reshape(2,8)
    pos=base+64
    paths={k:bytearray(fixed) for k in ('scrambled','rank8','rank8_scrambled')}
    diagnostics=[]
    for k,shape in SHAPES.items():
        n=int(np.prod(shape))
        if k not in grams:
            pos+=1+n//256*132 if k=='vocab' else n*4
            continue
        kind=fixed[pos]
        pos+=1
        end=pos+n//256*132
        g=grams[k]
        eig,basis=np.linalg.eigh(g)
        top=(basis[:,-8:]*eig[-8:])@basis[:,-8:].T
        approx=top+block_diagonal(g-top)
        # One sign per input pair. D G D is orthogonally similar to G.
        signs=np.repeat(rng.choice([-1.,1.],size=len(g)//2),2)
        mask=np.outer(signs,signs)
        controls={'scrambled':g*mask,'rank8':approx,'rank8_scrambled':approx*mask}
        diagnostics.append(dict(matrix=k,width=len(g),top8_trace=eig[-8:].sum()/np.trace(g),
             flipped_pairs=int((signs<0).sum()//2)))
        for key,cov in controls.items():
            np.testing.assert_allclose(block_diagonal(cov),block_diagonal(g),atol=1.e-12)
            blob=improve(src[k],cov,kind,fixed[pos:end],levels)[0]
            paths[key][pos:end]=blob
        pos=end
    if pos!=len(fixed) or len(grams)!=42:raise ValueError('layout')
    write(work/'spectrum-matrices.csv',diagnostics)
    records=[]
    for key,out in paths.items():
        if len(out)!=len(fixed):raise ValueError('size')
        (work/(key+'.aw')).write_bytes(out)
        records.append(dict(method=key,bytes=len(out),sha256=hashlib.sha256(out).hexdigest()))
    write(work/'spectrum-packs.csv',records)

def evaluate(work,run):
    # Reuse the two previously scored controls from the same replication run.
    with (work/'spectrum-packs.csv').open() as f:packs=list(csv.DictReader(f))
    data=panel(work,'replicate')
    results={k:np.load(run/(k+'.npy'),allow_pickle=False) for k in ('pair','cd_guided')}
    for r in packs:
        path=work/(r['method']+'.aw')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r['sha256']:raise ValueError('digest')
        model=read_pack(path)
        results[r['method']]=np.concatenate([score(model,data[i:i+16]) for i in range(0,len(data),16)])
        print(r['method'],flush=True)
    records=[]
    for k,x in results.items():
        if x.shape!=(512,64,3):raise ValueError('dimensions')
        records.append(dict(method=k,decisions=data.size,correct=int(x[:,:,1].sum()),
           mean_nll=x[:,:,0].mean(),perplexity=np.exp(x[:,:,0].mean())))
    write(run/'spectrum.csv',records)
    paired=[]
    draws=np.random.default_rng(20261220).integers(0,512,(10000,512),dtype=np.int32)
    for a,b in [('cd_guided','scrambled'),('rank8','rank8_scrambled'),
                ('rank8','pair'),('rank8','cd_guided')]:
        diff=(results[a][:,:,0]-results[b][:,:,0]).mean(1)
        low,high=np.quantile(diff[draws].mean(1),[.025,.975])
        paired.append(dict(candidate=a,control=b,nats_per_target=diff.mean(),low=low,high=high))
    write(run/'spectrum-paired.csv',paired)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('--replication',type=Path,help='Score with prior controls from this run')
    args=p.parse_args()
    if args.replication:evaluate(args.work,args.replication)
    else:convert(args.work)
