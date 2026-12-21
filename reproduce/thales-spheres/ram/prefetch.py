"""SSD prefetch with no access to future generated tokens or model logits."""
import csv
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from study import OUT, ROOT, HERE, CORPUS, verified
from check_deploy import FLAGS
from grid_study import samples

def main():
    src=(ROOT/'deploy.cpp').read_text()
    kernel=src[src.index('template<bool tied,bool raw=false>\nvoid cached('):src.index('constexpr Step steps[]')]
    start=kernel.index('    const int16_t* p[Recent];')
    end=kernel.index('    for (int i=0;i<H;i+=8)',start)
    kernel=kernel[:start]+kernel[end:]
    kernel=kernel.replace('void cached(','void paged(').replace('    constexpr int width=',
             '    const int16_t* p[Recent];\n    state.fetch(history+Old,p,hot);\n    constexpr int width=')
    loop=src[src.index('    std::minstd_rand rng(seed);',src.index('extern "C" void continue_text(')):src.index('#ifndef DEPLOY_LIBRARY')]
    loop=loop.replace('f(*m,history,z);','f(m,history,z); std::memcpy(trace[j],z,sizeof(z));')
    code=kernel+'\nvoid sample_trace(const Model& m, Step f,const uint8_t* inputs,int length,uint8_t* out,uint32_t seed,int32_t trace[][V]) {\n    constexpr int count=1;\n'+loop
    _,archive,_,_=verified('base',801)
    _,train,_=samples(CORPUS,'suffix')
    OUT.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=OUT) as scratch:
        tmp=Path(scratch)
        (tmp/'step.inc').write_text(code)
        (tmp/'model.tz').write_bytes(archive)
        (tmp/'train').write_bytes(train.tobytes())
        subprocess.run([*FLAGS,'-I',ROOT,'-I',tmp,HERE/'prefetch.cpp','-o',tmp/'run'],check=True)
        result=subprocess.run([tmp/'run','model.tz','train'],cwd=tmp,text=True,stdout=subprocess.PIPE,check=True)
        rows=list(csv.DictReader(result.stdout.splitlines()))
        assert len(rows)==7*3*2
        (OUT/'prefetch.csv').write_text(result.stdout)
        for k in ('0','16','32'):
            for on in ('0','1'):
                selected=[r for r in rows if r['hot']==k and r['prefetch']==on]
                print(k,on,{n:round(float(np.median([float(x[n]) for x in selected])),1)
                 for n in ('ns_per_character','blocking_reads','aio_reads','used_predictions','still_pending','read_bytes','start_pages','end_pages')})

if __name__=='__main__':
    main()
