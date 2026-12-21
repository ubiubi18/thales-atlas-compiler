"""Diagnose radial constraints from the frozen, higher-precision reference weights."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from grid_design import book
from restore import START, expand

ROOT = Path(__file__).resolve().parent


def lower_bounds(radii):
    """Minimum squared radial error, even with unlimited directions and real radii."""
    r = np.sort(radii.ravel())
    n = len(r)
    sums = np.cumsum(r)
    sum_sq = r @ r
    one = sums[-1]**2/n
    # In 1D an optimum for two centres has a single boundary in sorted order.
    k = np.arange(1,n)
    two = sums[:-1]**2/k + (sums[-1] - sums[:-1])**2/(n-k)
    cut = int(two.argmax()) + 1
    return dict(one_radius=float(r.mean()), two_radii=[float(r[:cut].mean()), float(r[cut:].mean())],
                one_rmse=float(np.sqrt((sum_sq-one)/(3*n))),
                two_rmse=float(np.sqrt((sum_sq-two.max())/(3*n))))


def audit(folder):
    saved = ROOT/'recorded'
    digests = {x['model']:x['source_sha256'] for x in json.loads((saved/'compact.json').read_bytes())}
    with (saved/'per-seed.csv').open() as f:
        rows = list(csv.DictReader(f))

    def triples(model):
        blocks = []
        for row in rows:
            if row['model'] != model:
                continue
            path = folder / ('replication' if row['split'] == 'prefix' else '')
            name = row['checkpoint']
            data = (path/(name+'.bin')).read_bytes()
            if sha256(data).hexdigest() != digests[name]:
                raise ValueError(f'Checkpoint differs from the original study: {name}')
            w = np.frombuffer(expand(data), 'i1', 128*16*48, START)
            blocks.append(w.reshape(128,16,16,3)[:,-4:])
        assert len(blocks) == 8
        return np.stack(blocks).astype(np.float64)

    reference = triples('recent4')
    r = np.linalg.norm(reference, axis=-1)
    old = np.linalg.norm(triples('radial2'), axis=-1)
    cartesian = np.linalg.norm(triples('grid332'), axis=-1)
    assert set(np.unique(old)) == {36,108}
    report = dict(triples=r.size, per_position=r.size//4,
                  median_norm=np.median(r,axis=(0,1,3)).tolist(),
                  grid_median=np.median(cartesian,axis=(0,1,3)).tolist(),
                  old_outer=(old == 108).sum(axis=(0,1,3)).tolist(),
                  ideal=lower_bounds(r), projection_rmse={},
                  per_model_ideal=[lower_bounds(x) for x in r])
    # Best signs match the input. Brute force all positive shapes in each slot.
    for name in ('radial2','redistributed','one129','two63','grid16','grid18','one_pos','two_pos','grid_pos'):
        errors = []
        for j, shapes in enumerate(book(name)):
            v = np.abs(reference[:,:,j]).reshape(-1,3)
            d = ((v[:,None,:] - shapes[None,:,:])**2).sum(axis=-1)
            errors.append(d.min(axis=1))
        report['projection_rmse'][name] = float(np.sqrt(np.mean(errors)/3))
        if name == 'grid16':
            by_model = np.stack(errors).reshape(4,len(r),-1)
            for record, rmse in zip(report['per_model_ideal'],np.sqrt(by_model.mean((0,2))/3)):
                record['grid16_rmse'] = float(rmse)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Original results with mixed, radial2 and grid332 packets')
    print(json.dumps(audit(parser.parse_args().folder), indent=2))
