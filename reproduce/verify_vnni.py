"""python -B verify_vnni.py REPO SAMPLE_DIR

Compare integrated project modes 1 and 3. Use signed, doubled FP4 weights
for an independent dot-product reference. No extra libraries are compiled.
"""
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
import tempfile
import time
import numpy as np

if len(sys.argv)!=3 or not __debug__:
    raise SystemExit(__doc__)
repo = Path(sys.argv[1]).resolve()
samples = Path(sys.argv[2])
sys.path.insert(0,str(repo))
sys.dont_write_bytecode = True
import fp4

LUT = np.array([0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12],dtype='i4')


def reference8(w,s,x):
    """Integer oracle using signed doubled weights, no zero-point correction."""
    out = np.zeros(len(w),dtype='f4')
    scale = np.ldexp(np.ones_like(s,dtype='f4'),s.astype('i2')-127)
    for g,act in enumerate(x.reshape(-1,32)):
        step = np.max(np.abs(act))/np.float32(127)
        if not step:
            step = np.float32(1)
        q = np.rint(act/step).astype('i4')
        b = w[:,g*16:(g+1)*16]
        dots = LUT[b&15]@q[::2] + LUT[b>>4]@q[1::2]
        out += (dots.astype('f4')*(step*np.float32(.5)))*scale[:,g]
    return out


def prepare(w,s,lookup,dot):
    rows,groups = s.shape
    x = np.empty(groups*32,dtype='f4')
    factors = s.T.copy()
    np.testing.assert_array_equal(factors.T,s)
    buffers, calls = [], {}
    for label, fn in [('lookup',lookup),('dot8',dot)]:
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
        calls[label] = (fn, ((1 if label=='lookup' else 3),)+args, y, pack_ms)
        buffers.append(tile)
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
            if i==3: x[:32]=np.linspace(-127,127,32)
            if i==4: x[:32]=0
        ref = fp4.reference(w,s,x)
        qref = reference8(w,s,x)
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
    if hasattr(lib, "has_vnni"):
        assert lib.has_vnni(), "VNNI unavailable"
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
                np.resize(np.array([127.,-127.,0.5,-0.5,1.5,-1.5],dtype='f4'),32)):
        x[:] = act
        for key,(fn,args,y,_) in calls.items():
            y.fill(np.nan)
            fn(*args)
            expected = fp4.reference(codes,scales,x) if key=='lookup' else reference8(codes,scales,x)
            np.testing.assert_array_equal(y.view('u4'),expected.view('u4'))
    probe = np.tile(np.arange(256,dtype='u1'),8).reshape(64,32)
    exps = np.full((64,2),127,dtype='u1')
    exps[0]=0
    test(probe,exps,lib.project,dot,np.random.default_rng(42),True)
    data = {}
    rng = np.random.default_rng(20261216)
    for layer,expert in [(0,0),(19,7),(39,23)]:
        for i in (1,2,3):
            key = f'layers.{layer}.ffn.experts.{expert}.w{i}.weight'
            _,w,s = fp4.read_expert(samples,key)
            assert hashlib.sha256(w).hexdigest()==checks[key]
            assert hashlib.sha256(s).hexdigest()==checks[key[:-6]+"scale"]
            data[key] = test(w,s,lib.project,dot,rng)
    lookup,dot8 = [np.array([v['times_ms'][k] for v in data.values()]) for k in ('lookup','dot8')]
    energy,err = [sum(e[k] for v in data.values() for e in v['errors']) for k in ('ref_energy','squared_error')]
    assert len(data)==9 and lookup.size==45
    result = dict(verified_tensors=len(checks),verified_byte_codes=len(codes),lookup_ms=float(np.median(lookup)),dot8_ms=float(np.median(dot8)),
                  median_paired_speedup=float(np.median(lookup/dot8)),dot8_wins=int((dot8<lookup).sum()),
                  n_pairs=lookup.size,pooled_relative_output_l2=(err/energy)**.5)
    # Keep both layouts resident and rotate through the nine complete projections.
    # Change activation inputs before each paired sweep, outside the timed section.
    sweeps = {key:[] for key in ('lookup','dot8')}
    cases = []
    rng = np.random.default_rng(1284)
    for name in data:
        _,w,s = fp4.read_expert(samples,name)
        x,calls,hold = prepare(w,s,lib.project,dot)
        rng.standard_normal(out=x,dtype='f4')
        for key,(fn,args,y,_) in calls.items():
            fn(*args)
            expected = fp4.reference(w,s,x) if key=='lookup' else reference8(w,s,x)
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
    a,b = [np.asarray(sweeps[k]) for k in ('lookup','dot8')]
    result.update(sweep_lookup_ms=median(a),sweep_dot8_ms=median(b),
                  median_paired_sweep_speedup=float(np.median(a/b)),
                  dot8_sweep_wins=int((a>b).sum()),n_sweeps=len(a))
    result.update(median_lookup_code_repack_ms=median(v["code_reorder_ms"]["lookup"] for v in data.values()),
                  median_dot8_code_repack_ms=median(v["code_reorder_ms"]["dot8"] for v in data.values()))
    print(json.dumps(dict(metadata=meta,results=result,sweeps_ms=sweeps,
                          vector_errors={k:v["errors"] for k,v in data.items()}),indent=2))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        main(Path(td))
