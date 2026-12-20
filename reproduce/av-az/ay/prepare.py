"""Pin the verifier and select private, frequency-stratified prompts from AW."""
from pathlib import Path
import hashlib, csv, subprocess
import numpy as np

MODEL='https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories110M.bin'
TARGET='515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24'
INPUTS={'counts.txt':'eb875d2d472defd00279da29499e5b035e64bd6a6b219e4bfb32deabf274d066',
        'original.bin':'cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a',
        'replicate.u16':'5b0356f4e9967fcb7b050fa1d67388182da5ec5e8946904f34535188461a97ab'}
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def select():
    for k,v in INPUTS.items():
        if digest(k)!=v:raise ValueError('different source '+k)
    rows=np.fromfile('replicate.u16','<u2').reshape(512,64)
    freq=np.loadtxt('counts.txt',dtype='i4')
    seen=set()
    groups=[[],[]]
    for i in np.random.default_rng(20261220).permutation(512):
        key=tuple(rows[i,:11])
        if key in seen:continue
        groups[int((freq[rows[i,:11]]==0).any())].append(i)
        seen.add(key)
    if min(map(len,groups))<25:raise ValueError('not enough distinct prompts')
    ids=np.array(groups[0][:25]+groups[1][:25]).reshape(2,25).T.ravel()
    chosen=rows[ids]
    prompts=np.column_stack([np.ones(17,dtype='<u2'),chosen[:17,:11]])
    prompts.tofile('prompts.u16')
    chosen[18:,:32].copy().tofile('probe.u16')
    chosen[18:26,:16].copy().tofile('oracle.u16')
    with open('inputs.csv','w',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['source','bytes','sha256'])
        for name in ('target.bin','draft.aw','prompts.u16','probe.u16','oracle.u16',*INPUTS):
            w.writerow([name,Path(name).stat().st_size,digest(name)])

if __name__=='__main__':
    target=Path('target.bin')
    if not target.is_file():
        subprocess.run(['curl','-fsSL','--retry','3','--max-time','1200',MODEL,'-o','target.part'],check=True)
        if digest('target.part')!=TARGET:raise ValueError('target checksum')
        Path('target.part').replace(target)
    if digest(target)!=TARGET:raise ValueError('target checksum')
    if Path('draft.aw').stat().st_size!=7895567:raise ValueError('expected AW packed draft')
    select()
