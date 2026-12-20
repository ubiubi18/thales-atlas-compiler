"""Create the second held-out panel and an 8 KiB view into the draft input table."""
import struct
from pathlib import Path
import numpy as np
from prepare import INPUTS,digest

for k,v in INPUTS.items():
    if digest(k)!=v:raise ValueError('input digest')
freq=np.loadtxt('counts.txt',dtype='i4')
rows=np.fromfile('replicate.u16','<u2').reshape(512,64)
groups=[[],[]]
seen=set()
for i in np.random.default_rng(20261220).permutation(512):
    key=tuple(rows[i,:11])
    if key in seen:continue
    seen.add(key)
    groups[int((freq[rows[i,:11]]==0).any())].append(i)
ids=np.array([v[25:34] for v in groups]).T.ravel()[:17]
prompts=np.column_stack([np.ones(17,dtype='<u2'),rows[ids,:11]])
initial=np.fromfile('prompts.u16','<u2').reshape(17,12)
if set(map(tuple,initial))&set(map(tuple,prompts)):raise ValueError('overlap')
prompts.tofile('views.u16')
data=Path('short4096.head').read_bytes()
if struct.unpack('<8s4I',data[:24])!=(b'AYHEAD01',2,4096,288,4096):raise ValueError('shortlist')
ix=np.frombuffer(data[-8192:],'<u2')
if ix[-1]>=32000 or not np.all(ix[1:]>ix[:-1]):raise ValueError('IDs')
ix.tofile('tied.ids')
with open('views.sha256','w') as f:
    for name in ('tied.ids','views.u16'):print(digest(name),'',name,file=f)
