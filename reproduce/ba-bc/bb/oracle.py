"""Prepare native inputs and independent FP32 MLX checks for both ARM processors."""
from pathlib import Path
import numpy as np
from common import digest, write, panel
from runtime import from_cache
from quality import score
from layout import index
from evaluate import selected
from build import BASE, private_panel

def main():
    best = selected()
    methods = [BASE,'group3' if best!='group3' else 'full3',best]
    data = private_panel('fresh')[:8,:33]
    data.tofile('verify.u32')
    panel('bench')  # inspect the AX digest before timing
    rows = []
    paths = ['bench.u32','verify.u32']
    for name in methods:
        cache = 'cache/'+name
        path = cache+'.safetensors'
        sha = digest(path)
        index(name,sha)
        model = from_cache(name,promote=True)
        a = score(model,data)
        with open(name+'.ref','wb') as f:
            f.write(a[:,:,2].astype('<u4').tobytes())
            f.write(a[:,:,0].astype('<f4').tobytes())
        paths.extend([path,cache+'.idx',name+'.ref'])
        rows.append(dict(method=name,sha256=sha,targets=256,correct=int(a[:,:,1].sum()),
                         mean_nll=a[:,:,0].mean(),index_bytes=Path(cache+'.idx').stat().st_size))
    write('oracle.csv',rows)
    Path('methods.txt').write_text('\n'.join(methods)+'\n')
    Path('native.sha256').write_text(''.join(f'{digest(s)}  {s}\n' for s in paths+['methods.txt']))

if __name__ == '__main__':
    main()
