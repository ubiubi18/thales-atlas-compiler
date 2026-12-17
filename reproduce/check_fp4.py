"""Run python reproduce/check_fp4.py . sample from the repository root."""
import ctypes as ct
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
import bench
import fp4


def weight_error(samples):
    """Requantize decoded MXFP4 pairs with one fitted scale per matrix and format."""
    errors = {grid: {'atlas': {}, 'int4': {}} for grid in ('40-100', '1-100')}
    energy = 0.0
    size = 0
    for name, codes, scales in samples:
        # A scale byte and a packed pair determine both weights. Fit on their histogram.
        ids = (scales.astype('u2')[:, :, None] << 8) | codes.reshape(*scales.shape, 16)
        histogram = np.bincount(ids.ravel())
        keys = np.flatnonzero(histogram)
        counts = histogram[keys]
        assert counts.sum() == codes.size
        levels = np.stack([fp4.E2M1[keys & 15], fp4.E2M1[(keys >> 4) & 15]], axis=1)
        pairs = np.ldexp(levels, (keys[:, None] >> 8) - 127)
        original = pairs.astype('f8')
        energy += float((counts[:, None] * original**2).sum())
        size += 2 * codes.size
        for grid, start in [('40-100', 40), ('1-100', 1)]:
            for kind in ('atlas', 'int4'):
                _, _, decoded = bench.fit_pairs(pairs, kind == 'atlas', range(start, 101), counts)
                diff = decoded - original
                errors[grid][kind][name] = float((counts[:, None] * diff**2).sum())
    summary = {}
    for grid, formats in errors.items():
        summary[grid] = {}
        for kind, by_matrix in formats.items():
            total = sum(by_matrix.values())
            summary[grid][kind] = dict(mse=total / size, relative_l2=(total / energy)**.5)
        summary[grid]['atlas_wins'] = sum(formats['atlas'][k] < formats['int4'][k]
                                          for k in formats['atlas'])
    return dict(weights=size, reference_energy=energy, squared_errors=errors, summary=summary)


if not __debug__:
    raise RuntimeError("Enable assertions")
data = Path(sys.argv[2])
manifest = json.loads(Path(__file__).with_name('source.json').read_text())
samples = []
for item in manifest:
    for key, sha in item['sha256'].items():
        if not key.endswith('.weight'):
            continue
        _, weights, scales = fp4.read_expert(data,key)
        assert hashlib.sha256(weights).hexdigest()==sha
        assert hashlib.sha256(scales).hexdigest()==item['sha256'][key[:-6]+'scale']
        samples.append((key,weights,scales))
assert len(samples)==9
with tempfile.TemporaryDirectory() as td:
    lib, meta = fp4.build(Path(td))
    fp4.parser_check(Path(td))
    reports = []
    for name,w,s in samples:
        reports.append(dict(tensor=name,**fp4.run(lib,w,s,5)))
    rng = np.random.default_rng(1284)
    keep = []
    methods = ['tiled_decode','tiled_lookup']
    if lib.has_direct():
        methods.append('row_decode')
    calls = {m:[] for m in methods}
    for _,w,s in samples:
        rows,groups = s.shape
        v = w.reshape(rows//64,64,groups,16).transpose(2,0,3,1).copy()
        factors = s.T.copy()
        x = rng.standard_normal(groups*32,dtype='f4')
        y = np.empty(rows,dtype='f4')
        keep.append((v,factors,x,y))
        ref = fp4.reference(w,s,x)
        for i,k in enumerate(methods):
            a,b = (w,s) if i==2 else (v,factors)
            args = (i,a.ctypes.data,b.ctypes.data,x.ctypes.data,y.ctypes.data,rows,groups)
            lib.project(*args)
            if i<2:
                assert y.tobytes()==ref.tobytes()
            calls[k].append(args)
    trial = {m:[] for m in methods}
    project = lib.project
    for _ in range(35):
        for key in rng.permutation(methods):
            batch = calls[key]
            t = time.thread_time_ns()
            for args in batch:
                project(*args)
            trial[key].append((time.thread_time_ns()-t)/1e6)
    print(json.dumps(dict(metadata=meta,rows=reports,sweeps_ms=trial,
                          weight_error=weight_error(samples)),indent=2))
