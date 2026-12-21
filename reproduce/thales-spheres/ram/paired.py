"""Specialize the validated engine for tied old gains without changing its baseline."""
import argparse
import csv
import json
import random
from pathlib import Path
import tempfile
import time

import numpy as np
from study import OUT, HERE, ROOT, CORPUS, SEEDS, assignment, checksum, split_for, verified
import evaluate
import grid_sonnets
import grid_study
import native
import torch

FITS=('base','r4_base','r4_d48','r4_d40','r4_d32','r6_base','r6_d48','r6_d32','r6_d26','r6_d16','r6_d16q','r6_d3q','r6_d0q')

def replace_once(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)

def specialized(pairs):
    assert pairs in (4,6)
    src=(HERE/'engine.cpp').read_text()
    begin=src.index('inline void history_dot(')
    end=src.index('inline void add16(')
    src=src[:begin]+(HERE/'pair_history.inc').read_text()+'\n'+src[end:]
    src=replace_once(src,'namespace lab {','namespace lab {\nconstexpr int Pairs='+str(pairs)+';')
    src=replace_once(src,'Byte old[H*Old*16]','Byte old[H*(Old-Pairs)*16]')
    src=replace_once(src,'block[(j*Old+k)*16+t]=g;',"""
                    int dest=(j*(Old-Pairs)+(k<2*Pairs ? k/2 : k-Pairs))*16+t;
                    if(k<2*Pairs && k%2 && block[dest]!=g) return false;
                    block[dest]=g;""")
    return replace_once(src,'tile32<32,Old*16>(block,p.old+i*Old*16);',
                         'tile32<32,(Old-Pairs)*16>(block,p.old+i*(Old-Pairs)*16);')

def packed_gains(src,pairs):
    snippet=(HERE/'gain_pack.inc').read_text()
    if not pairs:
        src=replace_once(src,'namespace lab {','namespace lab {\nconstexpr int Pairs=0;')
    src=replace_once(src,'struct Index {',snippet+'\nstruct Index {')
    size='(Old-Pairs)*16' if pairs else 'Old*16'
    src=replace_once(src,'Byte old[H*'+size+']','Byte old[GainBytes]')
    src=replace_once(src,'tile32<32,'+size+'>(block,p.old+i*'+size+');',
                     'alignas(16) Byte tile[32*Inputs];\n'
                     '        tile32<32,Inputs>(block,tile);\n'
                     '        store_gains(tile,p.old+(i/32)*Tile);')
    assert src.count('dot<'+('cols' if pairs else size)+',H,8>(m.weight,')==(2 if pairs else 1)
    return src.replace('dot<'+('cols' if pairs else size)+',H,8>(m.weight,','gain_dot(m.weight,')

def engine_source(pairs,compressed_old=False):
    content=specialized(pairs) if pairs else (HERE/'engine.cpp').read_text()
    content=replace_once(content,'constexpr Step modes[]={',
                         (HERE/'fused.inc').read_text()+'\nconstexpr Step modes[]={')
    content=replace_once(content,'compressed<10>,compressed<8>','fused<10>,fused<8>')
    if compressed_old:
        content=packed_gains(content,pairs)
    # Preserve the measured translation unit's final blank line for comparison.
    return content.rstrip('\n')+'\n\n'

def compile_special(work,pairs,compressed_old=False):
    d=Path(work)/str(pairs)
    d.mkdir()
    content=engine_source(pairs,compressed_old)
    (d/'engine.cpp').write_text(content)
    old=native.HERE
    try:
        native.HERE=d
        lib=native.compile_lib(d)
    finally:
        native.HERE=old
    return lib,checksum(content.encode())

def variants(label):
    standard=['dense','fast','small']
    if label=='base':
        return standard+['c10']
    if label.endswith('_base'):
        return standard+['shared','ahead','slim_c10','c10','mix10_16','hint10_16']
    choices=['shared','slim_shared','ahead','slim_c10']
    if label.endswith('q'):
        choices+=['slim_c8']
    if not label.endswith('d0q'):
        width=8 if label.endswith('q') else 10
        k=3 if label.endswith('d3q') else 16
        choices+=[f'slim_mix{width}_{k}',f'slim_hint{width}_{k}']
    return standard+choices

def packed_variants(label):
    standard=['dense','fast','small']
    if label=='base':
        return standard+['c10','packed4','packed16']
    if label.endswith('_base'):
        return standard+['slim_c10','c10','shared']
    return standard+['slim_shared','slim_c10']+(['slim_c8'] if label.endswith('q') else [])

def count_overflow(label,seed,test):
    row,_,_,full=verified(label,seed)
    x=np.frombuffer(full,'i1',65*48,73).reshape(65,16,3).astype(int)@(2*np.ones((3,3),int)-3*np.eye(3,dtype=int))
    require=np.zeros(len(test)-16,dtype=bool)
    worst=0
    for i in range(0,2*row.get('pairs',0),2):
        s=x[test[i:i+len(require)],:,i%3]+x[test[i+1:i+1+len(require)],:,(i+1)%3]
        require|=((s>127)|(s<-128)).any(axis=1)
        worst=max(worst,int(np.abs(s-s.clip(-128,127)).max()))
    return dict(overflow=int(require.sum()),largest_remainder=worst)

def interleave(lib,label,seed,train,test):
    _,_,plans,_=evaluate.fixtures(lib,label,seed,train)
    # Embed the actual unmodified original fast runner in every comparison.
    # Its generation can differ from a retrained fit, so also time one fixed
    # stream of evaluation contexts for every model, with no sampling.
    _,archive,packet,dense=verified('base',seed)
    original=native.Plan(lib,'fast',dense,archive,packet,None)
    original.name='original'
    if label!='base':
        plans.append(original)
    ref=1 if label=='base' else len(plans)-1
    rng=random.Random(1373+seed)
    prompts,out=evaluate.gen_work(test)
    n=4096
    z=np.empty((n,65),'i4')
    def fixed(p):
        if p.path<4:
            p.lib.evaluate_plan(p.mem,p.path,test.ctypes.data,n,z.ctypes.data)
        else:
            p.lib.scores_local(p.mem,test.ctypes.data,n,z.ctypes.data)
    result=[]
    for key in (75,0,None):
        call=fixed if key is None else lambda p:p.generate(prompts,out,key)
        count=n if key is None else out.size
        for p in plans:call(p)
        times=native.cpu.paired(rng,plans,call,count,repeats=12)
        for rep,t in enumerate(times):
            for i,plan in enumerate(plans):
                result.append(dict(fit=label,seed=seed,variant=plan.name,trial=rep,
                                   generation='fixed' if key is None else 'sample' if key else 'greedy',
                                   characters=count*2,ns_char=t[i],time_over_fast=t[i]/t[1],
                                   time_over_dense=t[i]/t[0],time_over_small=t[i]/t[2],
                                   time_over_original=t[i]/t[ref]))
    return result

def run():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['verify','time'])
    parser.add_argument('--fits',nargs='+',choices=FITS,default=FITS)
    parser.add_argument('--keep-packed',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    stem='packed-' if args.keep_packed else 'paired-'
    directory=OUT/(stem+args.stage)
    directory.mkdir(exist_ok=True,parents=True)
    if args.stage=='verify':
        tokens,mask,_=grid_sonnets.prepare(ROOT/'data/pg1041.txt',CORPUS)
    fingerprints={f:checksum((HERE/f).read_bytes()) for f in ('engine.cpp','pair_history.inc','fused.inc','gain_pack.inc','native.py','study.py','train.py','evaluate.py','paired.py')}
    # Reuse the identical timing, reference and output checks from the first study.
    native.assignment=lambda label,train:assignment(label.split('_',1)[-1],train)
    evaluate.variants=packed_variants if args.keep_packed else variants
    with tempfile.TemporaryDirectory() as work:
        libraries={k:compile_special(work,k,args.keep_packed) for k in (0,4,6)}
        meta=dict(inputs=fingerprints,generated={str(k):digest for k,(_,digest) in libraries.items()},fits=args.fits,seeds=SEEDS,started=time.time())
        if args.stage=='time':
            checked=json.loads((OUT/(stem+'verify')/'meta-paired.json').read_text())
            assert all(meta[k]==checked[k] for k in ('inputs','generated'))
        (directory/'meta-paired.json').write_text(json.dumps(meta,indent=2)+'\n')
        for seed in SEEDS:
            _,train,test=grid_study.samples(CORPUS,split_for(seed))
            for fit in args.fits:
                n=0 if fit=='base' else int(fit[1])
                lib=libraries[n][0]
                out=directory/f'{fit}-{seed}.csv'
                if args.stage=='verify':
                    rows=evaluate.check(lib,fit,seed,train,test,(tokens,mask))
                    extra=count_overflow(fit,seed,test)
                    for r in rows:r.update(extra)
                else:
                    with (OUT/(stem+'verify')/out.name).open() as f:
                        checks=list(csv.DictReader(f))
                    assert [r['variant'] for r in checks]==evaluate.variants(fit)
                    assert checks[0]['archive_sha256']==verified(fit,seed)[0]['archive_sha256']
                    rows=interleave(lib,fit,seed,train,test)
                evaluate.writes(out,rows)
                print(args.stage,seed,fit,len(rows),flush=True)

if __name__=='__main__':
    run()
