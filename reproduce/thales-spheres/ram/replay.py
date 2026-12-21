"""Launch a tested plan from an archived checkpoint without loading the training text."""
import argparse
import gc
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from study import path_for,checksum,SEEDS,C,V
from paired import compile_special,FITS
from native import Plan,table_data
from restore import expand
from compact import decode

def replay(lib,fit,seed):
    start=time.perf_counter_ns()
    name=path_for(fit,seed)
    archive=name.with_suffix('.tz').read_bytes()
    meta=json.loads(name.with_suffix('.json').read_text())
    assert checksum(archive)==meta['archive_sha256']
    dense=expand(archive)
    assert checksum(dense)==meta['dense_sha256']
    flavor=fit.split('_')[-1]
    # The full-row variant can use natural alphabet order. Additive models
    # need only their 65 rank indices from training, never the source text.
    if flavor=='base':
        ranks=np.arange(V)
    else:
        ranks=np.array(meta['training_order'])
        assert sorted(ranks)==list(range(V))
    rank_basis=np.repeat(ranks,np.arange(V,0,-1))
    parts=table_data(flavor,rank_basis,dense)
    if flavor=='base': variant='c10'
    else: variant='slim_c8' if flavor.endswith('q') else 'slim_c10'
    plan=Plan(lib,variant,dense,archive,decode(archive),parts)
    setup_ms=(time.perf_counter_ns()-start)/1e6
    alphabet=dense[8:8+V]
    prefix=b'To be, or not to be'
    prompt=np.array([[alphabet.index(x) for x in prefix[-C:]]],dtype='u1')
    expected=np.empty((1,1024),dtype='u1')
    Plan(lib,'dense',dense,archive,None,None).generate(prompt,expected,75)
    del parts,archive,dense,meta
    gc.collect()
    output=np.empty_like(expected)
    plan.generate(prompt,output,75)
    assert np.array_equal(expected,output)
    return dict(model=fit,seed=seed,variant=variant,plan_bytes=plan.n,resident=plan.resident(),
                setup_ms=setup_ms,generated=output.size,generated_sha256=checksum(output),
                sample=(prefix+bytes(alphabet[i] for i in output[0,:100])).decode())

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fits',nargs='+',choices=FITS,default=['r4_base'])
    parser.add_argument('--seed',type=int,choices=SEEDS,default=801)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        libs={}
        result=[]
        for name in args.fits:
            p=0 if name=='base' else int(name[1])
            if p not in libs:libs[p]=compile_special(work,p)[0]
            result.append(replay(libs[p],name,args.seed))
        print(json.dumps(result,indent=2))
