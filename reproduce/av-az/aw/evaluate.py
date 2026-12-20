"""Score immutable AW files, exporting aggregate metrics and paired intervals only."""
import argparse, csv, hashlib, time
from pathlib import Path
import numpy as np
from model import panel, read_original, read_pack, score, write

def evaluate(work,run,confirm,replicate):
    run.mkdir(exist_ok=True)
    data=panel(work,'replicate' if replicate else 'confirm' if confirm else 'eval')
    with (work/'packs.csv').open() as f: packs=list(csv.DictReader(f))
    assert [r['method'] for r in packs]==['affine','peak_scalar','peak_mixed','scalar','polar',
                                         'weight','activation','guided']
    if replicate:
        packs=[]
        for name in ['refined-packs','scalar-pack','control-packs']:
            with (work/(name+'.csv')).open() as f:
                packs.extend(r for r in csv.DictReader(f) if r['method'] in
                             ('cd_guided','cd_scalar','search_scalar','pair'))
        assert [r['method'] for r in packs]==['cd_scalar','cd_guided','search_scalar','pair']
    elif confirm:
        packs=[r for r in packs if r['method'] in ('scalar','guided')]
        for name in ['refined-packs','control-packs']:
            with (work/(name+'.csv')).open() as f:packs.extend(csv.DictReader(f))
        assert [r['method'] for r in packs]==['scalar','guided','cd_scalar','cd_mixed','cd_local',
                                              'cd_guided','fixed','diagonal','pair']
    assert len({r['bytes'] for r in packs})==1
    all_runs={}
    records=[]
    for row in [dict(method='fp32',polar=0)]+packs:
        name=row['method']
        path=work/('original.bin' if name=='fp32' else name+'.aw')
        if name!='fp32':
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
            assert path.stat().st_size==int(row['bytes'])
        start=time.monotonic()
        model=read_original(path) if name=='fp32' else read_pack(path)
        # Process in bounded memory, including the dense vocabulary.
        result=np.concatenate([score(model,data[i:i+16]) for i in range(0,len(data),16)])
        elapsed=time.monotonic()-start
        assert result.shape==(512,64,3)
        all_runs[name]=result
        np.save(run/(name+'.npy'),result,allow_pickle=False)
        average=result[:,:,0].mean()
        r=dict(method=name,bytes=path.stat().st_size,polar_matrices=row['polar'],
               decisions=data.size,correct=int(result[:,:,1].sum()),accuracy=result[:,:,1].mean(),
               mean_nll=average,perplexity=np.exp(average),
               changed_vs_fp32=int((result[:,:,2]!=all_runs['fp32'][:,:,2]).sum()))
        records.append(r)
        print(name,r['correct'],round(float(r['perplexity']),6),round(elapsed,2),flush=True)
        del model
    write(run/'quality.csv',records)
    paired=[]
    draws=np.random.default_rng(20261220).integers(0,512,(10000,512),dtype=np.int32)
    candidates=('cd_scalar','cd_mixed','cd_local','cd_guided') if confirm else ('activation','guided')
    controls=(('scalar','guided','cd_scalar','cd_mixed','fixed','diagonal','pair') if confirm else
              ('affine','peak_scalar','peak_mixed','scalar','polar','weight','activation'))
    if replicate:
        candidates=('cd_guided',)
        controls=('cd_scalar','search_scalar','pair')
    for candidate in candidates:
        for other in controls:
            if candidate==other:continue
            for j,metric in enumerate(('nats_per_target','accuracy')):
                diff=(all_runs[candidate][:,:,j]-all_runs[other][:,:,j]).mean(1)
                low,high=np.quantile(diff[draws].mean(1),[.025,.975])
                paired.append(dict(candidate=candidate,control=other,metric=metric,
                                   delta=diff.mean(),low=low,high=high))
    write(run/'paired.csv',paired)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    p.add_argument('run',type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--confirm',action='store_true')
    group.add_argument('--replicate',action='store_true')
    a=p.parse_args()
    evaluate(a.work,a.run,a.confirm,a.replicate)
