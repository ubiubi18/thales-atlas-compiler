"""Shared file checks and model-specific shape definitions for AX."""
import csv, hashlib
from pathlib import Path
import numpy as np

L,D,F,V,H=28,1024,3072,151936,128
G=64
NAMES=('plain','scaled','even','atlas')
PROJ={'self_attn.q_proj':(2048,D),'self_attn.k_proj':(D,D),
      'self_attn.v_proj':(D,D),'self_attn.o_proj':(D,2048),
      'mlp.gate_proj':(F,D),'mlp.up_proj':(F,D),'mlp.down_proj':(D,F)}
EMBED='model.embed_tokens'

def write(name,rows):
    with open(name,'w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)

def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def panel(name):
    with (Path(__file__).parent/'results/inputs.csv').open() as f:
        item=next(x for x in csv.DictReader(f) if x['panel']==name)
    path=Path(name+'.u32')
    if digest(path)!=item['sha256']:raise ValueError('input drift')
    return np.fromfile(path,'<u4').reshape(int(item['windows']),int(item['width']))
