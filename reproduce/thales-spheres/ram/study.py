"""Shared inputs and local output paths for the memory experiments."""
import hashlib
import json
import math
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("Run the study with Python assertions enabled (omit -O).")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORPUS = ROOT / 'data/shakespeare.txt'
OUT = ROOT / 'results/ram'
MODELS = OUT / 'models'
sys.path.insert(0, str(ROOT))

SEEDS = (801,802,803,1401,1402,1403,1404,1405)
FITS = ('base','d48','d40','d32','d16','d32q','d16q','q','d0')
V, H, C = 65,128,16

def split_for(seed):
    assert seed in SEEDS
    return 'suffix' if seed<1000 else 'prefix'

def path_for(label,seed):
    if label=='base':
        return ROOT/'results/grids'/f'grid_pos-{seed}'
    return MODELS/label/f'grid_pos-{seed}'

def assignment(label,train):
    import numpy as np
    # The cache budget fixes the number of learned vectors. Make the most
    # frequent symbols independent. A rare symbol is a row plus a column.
    order=np.argsort(-np.bincount(train,minlength=V),kind='stable')
    rank=np.argsort(order)
    hot=int(label[1:].rstrip('q')) if label.startswith('d') else V
    codes=rank.copy()
    delta=np.zeros(V,dtype=int)
    if hot<V:
        side=math.ceil(math.sqrt(V-hot))
        rows=math.ceil((V-hot)/side)
        tail=rank>=hot
        codes[tail]=hot+(rank[tail]-hot)%rows
        delta[tail]=(rank[tail]-hot)//rows
    return order,codes,delta,hot

def checksum(b):
    return hashlib.sha256(b).hexdigest()

def verified(label,seed):
    import compact, restore
    path=path_for(label,seed)
    row=json.loads(path.with_suffix('.json').read_text())
    archive=path.with_suffix('.tz').read_bytes()
    packet=compact.decode(archive)
    full=restore.expand(archive)
    assert row['seed']==seed and row['split']==split_for(seed)
    assert packet==path.with_suffix('.bin').read_bytes() and len(full)==110203
    for b,key in [(full,'dense_sha256'),(packet,'sha256'),(archive,'archive_sha256')]:
        assert checksum(b)==row[key]
    return row,archive,packet,full
