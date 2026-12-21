"""Count how often a retrained fit changes the old model's actual top choice."""
import tempfile
from pathlib import Path
import csv
import numpy as np
from study import OUT, CORPUS,SEEDS,C,verified,split_for,checksum,HERE
from paired import FITS
from evaluate import writes
import check_deploy as cpu
from grid_study import samples

def main():
    rows=[]
    OUT.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as work:
        lib=cpu.build(Path(work)/'reference.dylib')
        for s in SEEDS:
            _,_,test=samples(CORPUS,split_for(s))
            answer=test[C:]
            def top(label):
                record,archive,_,_=verified(label,s)
                scores=cpu.Runner(lib,2,archive).scores(test)
                assert checksum(scores)==record['logits_sha256']
                return scores.argmax(1)
            ref=top('base')
            for label in FITS[1:]:
                pred=top(label)
                rows.append(dict(fit=label,seed=s,total=len(answer),same=int((pred==ref).sum()),
                            improved=int(((pred==answer)&(ref!=answer)).sum()),
                            regressed=int(((pred!=answer)&(ref==answer)).sum())))
    writes(OUT/'agreement.csv',rows)
    for fit in FITS[1:]:
        data=[x for x in rows if x['fit']==fit]
        print(fit,'unchanged %',round(np.mean([x['same']/x['total'] for x in data])*100,3),
              'became right',sum(x['improved'] for x in data),'became wrong',sum(x['regressed'] for x in data))

if __name__=='__main__':
    main()
