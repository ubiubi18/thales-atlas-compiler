"""python -B verify_vnni.py REPO SAMPLE_DIR [int8|int16]

Compare FP4 lookup with INT8 or INT16 VNNI. Use signed, doubled FP4 weights
for an independent dot-product reference. No extra libraries are compiled.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import tempfile
import time
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('repository', type=Path)
parser.add_argument('samples', type=Path)
parser.add_argument('precision', nargs='?', choices=('int8', 'int16'), default='int8')
opts = parser.parse_args()
if not __debug__:
    parser.error('Enable assertions')
repo = opts.repository.resolve()
samples = opts.samples
sys.path.insert(0,str(repo))
sys.dont_write_bytecode = True
import fp4

BITS = 16 if opts.precision == 'int16' else 8
DOT = f'dot{BITS}'
MODE = 4 if BITS == 16 else 3
LIMIT = (1 << (BITS - 1)) - 1


def prepare(w,s,lookup,dot):
    rows,groups = s.shape
    x = np.empty(groups*32,dtype='f4')
    factors = s.T.copy()
    np.testing.assert_array_equal(factors.T,s)
    buffers, calls = {}, {}
    for label, fn in [('lookup',lookup),(DOT,dot)]:
        start = time.perf_counter_ns()
        if label == 'lookup':
            tile = w.reshape(rows//64,64,groups,16).transpose(2,0,3,1).copy()
            inverse = tile.transpose(1,3,0,2)
        else:
            tile = w.reshape(rows//16,16,groups,4,4).transpose(2,0,3,1,4).copy()
            inverse = tile.transpose(1,3,0,2,4)
        pack_ms = (time.perf_counter_ns()-start)/1e6
        np.testing.assert_array_equal(inverse.reshape(w.shape),w)
        y = np.empty(rows,dtype='f4')
        args = (tile.ctypes.data,factors.ctypes.data,x.ctypes.data,y.ctypes.data,rows,groups)
        calls[label] = (fn, ((1 if label=='lookup' else MODE),)+args, y, pack_ms)
        buffers[label] = tile
    return x,calls,(buffers,factors)


def test(w,s,lookup,dot,rng,probe=False):
    x,calls,hold = prepare(w,s,lookup,dot)
    times = {key:[] for key in calls}
    errors = []
    order = list(calls)
    for i in range(5):
        rng.standard_normal(out=x,dtype='f4')
        if probe:
            if i==0: x.fill(0)
            if i==1: x[::2]=0
            if i==2: x[1::2]=0
            if i==3: x[:32]=np.linspace(-LIMIT,LIMIT,32)
            if i==4: x[:32]=0
        ref = fp4.reference(w,s,x)
        qref = fp4.reference_vnni(w,s,x,BITS)
        for key,(fn,args,y,_) in calls.items():
            y.fill(np.nan)
            fn(*args)
            expected = ref if key=='lookup' else qref
            assert np.isfinite(y).all()
            np.testing.assert_array_equal(y.view('u4'),expected.view('u4'))
        if probe:
            continue
        diff = qref.astype('f8')-ref
        errors.append(dict(squared_error=float(diff@diff),ref_energy=float(np.square(ref.astype('f8')).sum())))
        trials = {key:[] for key in calls}
        for rep in range(16):
            if rep%2==0:
                rng.shuffle(order)
            for key in (order if rep%2==0 else reversed(order)):
                fn,args,y,_ = calls[key]
                start = time.thread_time_ns()
                fn(*args)
                trials[key].append((time.thread_time_ns()-start)/1e6)
        for key in times:
            times[key].append(median(trials[key]))
    return dict(times_ms=times,code_reorder_ms={key:calls[key][-1] for key in calls},errors=errors)


def main(tmp):
    lib, meta = fp4.build(tmp)
    assert lib.has_direct()
    assert lib.has_vnni(), 'VNNI unavailable'
    meta['activation_bits'] = BITS
    dot = lib.project
    checks = {name:digest for part in json.loads(Path(__file__).with_name('source.json').read_text())
              for name,digest in part['sha256'].items()}
    assert len(checks)==18
    # All packed bytes in distinct output lanes. Probe each nibble separately,
    # including round-to-nearest ties, a zero block and the extreme E8M0 scale 0.
    codes = np.repeat(np.arange(256,dtype='u1')[:,None],16,axis=1)
    scales = np.full((256,1),127,dtype='u1')
    x,calls,hold = prepare(codes,scales,lib.project,dot)
    for act in (np.eye(32,dtype='f4')[0],np.eye(32,dtype='f4')[1],
                np.resize(np.array([LIMIT,-LIMIT,0.5,-0.5,1.5,-1.5],dtype='f4'),32)):
        x[:] = act
        for key,(fn,args,y,_) in calls.items():
            y.fill(np.nan)
            fn(*args)
            expected = fp4.reference(codes,scales,x) if key=='lookup' else fp4.reference_vnni(codes,scales,x,BITS)
            np.testing.assert_array_equal(y.view('u4'),expected.view('u4'))
    probe = np.tile(np.arange(256,dtype='u1'),8).reshape(64,32)
    exps = np.full((64,2),127,dtype='u1')
    exps[0]=0
    test(probe,exps,lib.project,dot,np.random.default_rng(42),True)
    if BITS == 16:
        # A zero vector and a nonzero vector require separate activation scales.
        pair = np.stack([np.zeros_like(x), x])
        packed, factors = hold
        out = np.full((2, len(codes)), np.nan, dtype='f4')
        lib.project_pair16(1, packed[DOT].ctypes.data, factors.ctypes.data, pair.ctypes.data,
                           out.ctypes.data, len(codes), 1)
        for vector, actual in zip(pair, out):
            expected = fp4.reference_vnni(codes, scales, vector, 16)
            np.testing.assert_array_equal(actual.view('u4'), expected.view('u4'))
    data = {}
    rng = np.random.default_rng(20261216)
    for layer,expert in [(0,0),(19,7),(39,23)]:
        for i in (1,2,3):
            key = f'layers.{layer}.ffn.experts.{expert}.w{i}.weight'
            _,w,s = fp4.read_expert(samples,key)
            assert hashlib.sha256(w).hexdigest()==checks[key]
            assert hashlib.sha256(s).hexdigest()==checks[key[:-6]+"scale"]
            data[key] = test(w,s,lib.project,dot,rng)
    lookup,quantized = [np.array([v['times_ms'][k] for v in data.values()]) for k in ('lookup',DOT)]
    energy,err = [sum(e[k] for v in data.values() for e in v['errors']) for k in ('ref_energy','squared_error')]
    assert len(data)==9 and lookup.size==45
    result = dict(verified_tensors=len(checks), verified_byte_codes=len(codes),
                  lookup_ms=float(np.median(lookup)),
                  median_paired_speedup=float(np.median(lookup/quantized)),
                  n_pairs=lookup.size, pooled_relative_output_l2=(err/energy)**.5)
    result[f'{DOT}_ms'] = float(np.median(quantized))
    result[f'{DOT}_wins'] = int((quantized < lookup).sum())
    # Keep both layouts resident and rotate through the nine complete projections.
    # Change activation inputs before each paired sweep, outside the timed section.
    sweeps = {key:[] for key in ('lookup',DOT)}
    cases = []
    rng = np.random.default_rng(1284)
    for name in data:
        _,w,s = fp4.read_expert(samples,name)
        x,calls,hold = prepare(w,s,lib.project,dot)
        rng.standard_normal(out=x,dtype='f4')
        for key,(fn,args,y,_) in calls.items():
            fn(*args)
            expected = fp4.reference(w,s,x) if key=='lookup' else fp4.reference_vnni(w,s,x,BITS)
            np.testing.assert_array_equal(y.view('u4'),expected.view('u4'))
        cases.append((x,calls,hold))
    order = list(sweeps)
    for i in range(60):
        for x,_,_ in cases:
            rng.standard_normal(out=x,dtype='f4')
        if i%2==0:
            rng.shuffle(order)
        for key in order if i%2==0 else reversed(order):
            batch = [c[1][key][:2] for c in cases]
            start = time.thread_time_ns()
            for fn,args in batch:
                fn(*args)
            sweeps[key].append((time.thread_time_ns()-start)/1e6)
    a,b = [np.asarray(sweeps[k]) for k in ('lookup',DOT)]
    result.update(sweep_lookup_ms=median(a), median_paired_sweep_speedup=float(np.median(a/b)),
                  n_sweeps=len(a))
    result[f'sweep_{DOT}_ms'] = median(b)
    result[f'{DOT}_sweep_wins'] = int((a > b).sum())
    for key in sweeps:
        result[f'median_{key}_code_repack_ms'] = median(v['code_reorder_ms'][key] for v in data.values())
    report = dict(metadata=meta, results=result, sweeps_ms=sweeps,
                  vector_errors={k:v["errors"] for k,v in data.items()})
    if BITS == 16:
        matrices = [(tiles[DOT], factors) for _, _, (tiles, factors) in cases]
        report['pair16'] = fp4.benchmark_pair16(lib, matrices, 60)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        main(Path(td))
