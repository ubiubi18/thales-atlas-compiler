"""Write private FP32 loss and prediction oracles from the MLX cache."""
from pathlib import Path
import numpy as np
from common import panel
from runtime import from_cache
from quality import score
from layout import METHODS

def main():
    data=panel('test')[:8,:33]
    data.tofile('verify.u32')
    for name in METHODS:
        model=from_cache(name,promote=True)
        a=score(model,data)
        with open(name+'.ref','wb') as f:
            f.write(a[:,:,2].astype('<u4').tobytes())
            f.write(a[:,:,0].astype('<f4').tobytes())
        print(name,int(a[:,:,1].sum()),a[:,:,0].mean())

if __name__=='__main__':main()
