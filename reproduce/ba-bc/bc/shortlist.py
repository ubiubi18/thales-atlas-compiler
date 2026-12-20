"""Fit a sorted 8 KiB index to the Qwen3 vocabulary from validation data only."""
import csv
import numpy as np
import mlx.core as mx
from common import V, panel, digest, write
from panels import private_panel
from runtime import from_cache
from specialize import specialize

K = 4096

def read_model():
    with open('tied-choice.csv') as f:
        choice, = csv.DictReader(f)
    if digest('cache/tied.safetensors')!=choice['sha256']:
        raise ValueError('BB cache mismatch')
    model = from_cache('tied')
    specialize(model)
    return model

def encode(ids):
    ids = np.asarray(ids,dtype=np.int64)
    gaps = np.diff(ids,prepend=0)
    if len(ids)!=K or (ids<0).any() or (ids>=V).any() or (gaps[1:]<=0).any() or gaps.max()>65535:
        raise ValueError('IDs cannot be represented by this 8 KiB index')
    return gaps.astype('<u2')

def fit():
    data = np.vstack((panel('cal'),private_panel('extra')))
    model = read_model()
    predicted = []
    for row in data:
        z = model(mx.array(row[None,:]))[0]
        predicted.append(np.array(mx.argmax(z,axis=-1)))
    wins = np.bincount(np.concatenate(predicted),minlength=V)
    freq = np.bincount(data.ravel(),minlength=V)
    # First rank rows that actually win a query, then prefer input frequency.
    # A numeric ID breaks remaining ties, including zero-count rows.
    order = np.lexsort((np.arange(V),-freq,-wins))
    ids = np.sort(order[:K])
    packed = encode(ids)
    if not np.array_equal(np.cumsum(packed),ids) or packed.nbytes!=8192:
        raise ValueError('bad round trip')
    packed.tofile('index.u16')
    write('index.csv',[dict(positions=data.size,distinct_winners=int((wins>0).sum()),
            distinct_inputs=int((freq>0).sum()),rows=K,above_u16=int((ids>65535).sum()),
            largest_id=int(ids.max()),largest_gap=int(packed.max()),bytes=packed.nbytes,
            sha256=digest('index.u16'),target_sha256=digest('cache/tied.safetensors'))])

if __name__ == '__main__':
    fit()
