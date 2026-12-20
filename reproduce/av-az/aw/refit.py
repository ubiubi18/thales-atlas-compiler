"""Optional provenance check for the two fixed tables, using the Qwen3 gate samples."""
import argparse, hashlib
from pathlib import Path
import numpy as np
from build import levels
from model import DIRECTIONS

def refit(inputs):
    digest=hashlib.sha256()
    rows=[]
    for layer in range(12,34,3):
        data=(inputs/f'gate_{layer}.bin').read_bytes()
        digest.update(data)
        bf=np.frombuffer(data,'<u2').reshape(12288,4096)
        rows.append((bf[192::384].astype('<u4')<<16).view('<f4'))
    if digest.hexdigest()!='b39561f7971b83172d4a57bb404b26f3c2bbba55da6c87ab069fac847fb6816e':
        raise ValueError('wrong source matrices')
    x=np.concatenate(rows).reshape(-1,256)
    x=x-x.mean(1,keepdims=True,dtype='f8').astype('f2').astype('f4')
    rms=np.sqrt((x*x).mean(1,keepdims=True,dtype='f8')).astype('f2').astype('f4')
    points=(x/rms).reshape(-1,2)
    bins=(np.rint(np.arctan2(points[:,1],points[:,0])*(16/np.pi)-.5).astype('i2')%32)
    projection=(points*DIRECTIONS[bins]).sum(1)
    result=[]
    for n,values in ((256,np.abs(points.ravel())),(128,projection)):
        weights=np.repeat((rms*rms).ravel(),n)
        def error(delta):
            centers=np.rint(values/delta-.5).clip(0,7)+.5
            return (weights*(values-centers*delta)**2).sum(dtype='f8')
        step=min(np.arange(16,151,dtype='f4')/np.float32(200),key=error)
        table=(np.arange(8,dtype='f4')+.5)*step
        for _ in range(50):
            q=np.searchsorted((table[1:]+table[:-1])*.5,values)
            table=(np.bincount(q,weights=weights*values)/np.bincount(q,weights=weights)).astype('f4')
        result.append(table)
    np.testing.assert_array_equal(np.asarray(result),levels())
    print('All 16 FP32 magnitudes match levels.csv')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',type=Path)
    refit(p.parse_args().inputs)
