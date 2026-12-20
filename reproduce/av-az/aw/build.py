"""Build matched 4-bit checkpoints from the calibration split only."""
import argparse, csv, hashlib
from pathlib import Path
import numpy as np
from model import (DIRECTIONS, HEADER, L, MAGIC, MATRICES, SHAPES, decode,
                   forward, panel, read_original, read_pack, score, write)

def levels():
    with (Path(__file__).parent/'levels.csv').open() as f:
        d={r['method']:r['values'].split() for r in csv.DictReader(f)}
    return np.array([d['scalar_learned'],d['mid32_learned']],dtype='<f4')

def encode(w,kind,scale,table):
    x=w.reshape(-1,256)
    if kind==2:
        base=x.min(1,keepdims=True).astype('<f2')
        step=((x.max(1,keepdims=True)-base.astype('f4'))/15).astype('<f2')
    else:
        base=x.mean(1,dtype='f8',keepdims=True).astype('<f2')
        z=x-base.astype('f4')
        if kind==1:
            peak=np.sqrt((z.reshape(-1,128,2)**2).sum(-1).max(1,keepdims=True))
        else:
            peak=np.abs(z).max(1,keepdims=True)
        step=(scale*peak/table[kind,-1]).astype('<f2')
    if not np.all(np.isfinite(step)&(step>0)):raise ValueError('bad scales')
    y=(x-base.astype('f4'))/step.astype('f4')
    if kind==1:
        points=y.reshape(-1,2)
        direction=(np.rint(np.arctan2(points[:,1],points[:,0])*(16/np.pi)-.5).astype('i2')%32).astype('u1')
        p=(DIRECTIONS[direction]*points).sum(axis=1)
        radius=np.searchsorted((table[1,1:]+table[1,:-1])*.5,p).astype('u1')
        code=direction|(radius<<5)
    else:
        if kind==2:
            q=np.rint(y).clip(0,15).astype('u1')
        else:
            q=np.searchsorted((table[0,1:]+table[0,:-1])*.5,np.abs(y)).astype('u1')
            q|=(y<0).astype('u1')<<3
        code=q[:,::2]|(q[:,1::2]<<4)
    return np.concatenate([base,step],axis=1).tobytes()+code.tobytes()

def build(work):
    original=read_original(work/'original.bin')
    cal=panel(work,'cal')
    table=levels()
    gram={}
    def capture(k,x):
        a=x.reshape(-1,x.shape[-1]).astype('f8')
        gram[k]=((a.T@a)/len(a)).astype('f4')
    forward(original,cal,capture)
    # The tied table is also used to look up input rows.
    ids=np.column_stack((np.ones(len(cal),dtype=int),cal[:,:-1])).ravel()
    select={name:{} for name in ['affine','peak_scalar','peak_mixed','scalar','polar','weight','activation']}
    choices=[]
    def energies(x,k):
        return np.array([np.sum(x*x,dtype='f8'),np.sum((x@gram[k])*x,dtype='f8'),
                         np.sum(x[ids]**2,dtype='f8') if k=='vocab' else 1.])
    for key in MATRICES:
        x=original[key]
        den=energies(x,key)
        options={}
        for kind in (0,1,2):
            for mul in ((.75,.85,.925,1.,1.1) if kind!=2 else (1.,)):
                blob=encode(x,kind,mul,table)
                quant=decode(blob,kind,table,x.shape)
                weight,act,emb=energies(x-quant,key)/den
                cost=(act+emb)/2 if key=='vocab' else act
                options[kind,mul]=(weight,cost,blob)
        best=lambda k:min((a for a in options if a[0]==k),key=lambda a:options[a][1])
        paired=[a for a in options if a[0]<2]
        order={'affine':(2,1.),'peak_scalar':(0,1.),'peak_mixed':(int(key!='vocab'),1.),
               'scalar':best(0),'polar':best(1),'weight':min(paired,key=lambda a:options[a][0]),
               'activation':min(paired,key=lambda a:options[a][1])}
        for name,option in order.items():
            kind,mul=option
            weight,act,blob=options[option]
            select[name][key]=(kind,blob)
            choices.append(dict(method=name,matrix=key,grid=['scalar','polar','affine'][kind],
                                multiplier=mul,relative_weight_mse=weight,relative_projection_mse=act))
    # Secondary calibration-only pass. Start with scalar. Try replacing each
    # whole layer with its local assignment or its polar alternative exactly once.
    chosen=select['scalar'].copy()
    current=original.copy()
    def replace(name,keys):
        for k in keys:
            kind,blob=select[name][k]
            current[k]=decode(blob,kind,table,SHAPES[k])
    replace('scalar',MATRICES)
    history=[]
    for group in range(L+1):
        keys=['vocab'] if group==L else [k for k in MATRICES if k.endswith(str(group))]
        scores={}
        for name in ('scalar','polar','activation'):
            replace(name,keys)
            scores[name]=score(current,cal)[:,:,0].mean()
        winner=min(scores,key=scores.get)
        replace(winner,keys)
        for k in keys:
            chosen[k]=select[winner][k]
            r=next(x for x in choices if x['method']==winner and x['matrix']==k)
            choices.append({**r,'method':'guided'})
        history.append(dict(group=group if group<L else 'vocab',**scores,winner=winner))
        print(history[-1],flush=True)
    select['guided']=chosen
    write(work/'selection.csv',choices)
    write(work/'calibration.csv',history)
    records=[]
    for name,pick in select.items():
        dest=work/(name+'.aw')
        with dest.open('wb') as f:
            f.write(MAGIC+HEADER+table.tobytes())
            for k in SHAPES:
                if k in pick:
                    kind,blob=pick[k]
                    f.write(bytes([kind])+blob)
                else:
                    f.write(original[k].tobytes())
        reread=read_pack(dest)
        for k in MATRICES:
            kind,blob=pick[k]
            if not np.array_equal(reread[k],decode(blob,kind,table,SHAPES[k])):
                raise ValueError('failed round trip')
        records.append(dict(method=name,bytes=dest.stat().st_size,
            polar=sum(kind==1 for kind,_ in pick.values()),
            sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    if len(set(r['bytes'] for r in records))!=1: raise ValueError('size mismatch')
    write(work/'packs.csv',records)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    build(p.parse_args().work)
