"""Run python reproduce/compare.py . from the repository root to compare the kernels."""
import ctypes as ct
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np
from threadpoolctl import threadpool_limits

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))
sys.dont_write_bytecode = True
import bench

base = bench.DIRS
angle = np.arange(16) * np.pi / 8
even = np.stack([np.cos(angle), np.sin(angle)]).astype('f4')
even[np.abs(even) < 1e-10] = 0
formats = {'int4': (1,base), 'polar': (2,base), 'uniform': (2,even)}
X,y = bench.load_digits(return_X_y=True)
_,X,_,y = bench.train_test_split(X.astype('f4')/16, y, test_size=.2, stratify=y,
                                 random_state=bench.SEED)
X = np.ascontiguousarray(X)
with np.load(repo/'weights.npz') as data:
    weights, biases = data['weights'], data['biases']
opts = ['-std=c++17','-O3','-ffp-contract=off','-fno-fast-math','-fPIC','-shared','-march=native']


def packed(w):
    result = {}
    try:
        for name,(mode,dirs) in formats.items():
            bench.DIRS = dirs
            packet,layers = bench.pack4(w,mode==2,True)
            result[name] = np.frombuffer(packet,'u1'),layers
    finally:
        bench.DIRS = base
    return result


def compare(fn, calls, repeats, rng):
    samples = {k:[] for k in calls}
    for _ in range(3):
        for args in calls.values():
            fn(*args)
    order = list(calls)
    for i in range(repeats):
        if i%2 == 0:
            rng.shuffle(order)
        for k in order if i%2==0 else reversed(order):
            args = calls[k]
            start = time.thread_time_ns()
            fn(*args)
            samples[k].append((time.thread_time_ns()-start)/1e6)
    return samples


def run(tmp, portable):
    path = tmp / ('portable.so' if portable else 'native.so')
    flags = opts + (['-DATLAS_PORTABLE'] if portable else [])
    subprocess.run([os.environ.get('CXX','c++'),*flags,str(repo/'kernels.cpp'),'-o',str(path)],check=True)
    lib = ct.CDLL(str(path))
    lib.stream_layer.argtypes = [ct.c_int]+[ct.c_void_p]*4
    lib.stream_layer.restype = None
    lib.infer.argtypes = [ct.c_int]+[ct.c_void_p]*5+[ct.c_int]
    lib.infer.restype = None
    rng = np.random.default_rng(42)
    trials = []
    for w,b in zip(weights,biases):
        data = packed(w)
        out = np.empty((len(X),10),dtype='f4')
        calls, stats = {}, {}
        for name,(mode,dirs) in formats.items():
            packet,layers = data[name]
            args = (mode,packet.ctypes.data,b.ctypes.data,dirs.ctypes.data,
                    X.ctypes.data,out.ctypes.data,len(X))
            lib.infer(*args)
            ref = bench.reference(layers,b,X)
            np.testing.assert_allclose(out,ref,rtol=2e-5,atol=2e-5)
            np.testing.assert_array_equal(out.argmax(axis=1),ref.argmax(axis=1))
            recon = np.concatenate([t.ravel() for t in layers])
            stats[name] = dict(correct=int((out.argmax(axis=1)==y).sum()),
                               error=float(np.linalg.norm(recon-w)/np.linalg.norm(w)))
            if name != 'uniform':
                calls[name] = args
        trials.append(dict(stats=stats,ms=compare(lib.infer,calls,32,rng)))

    # Same resampled tile, weights and activations as bench.stream_test.
    data = packed(weights[0])
    r = np.random.default_rng(bench.SEED)
    sample = r.integers(2048,size=(32,4096))
    x = r.standard_normal(16384,dtype='f4')
    summed = x.reshape(256,64).sum(axis=0,dtype='f8')
    out = np.empty(4096,dtype='f4')
    calls, buffers = {}, {}
    for name in ('int4','polar'):
        mode,dirs = formats[name]
        packet,layers = data[name]
        codes = packet[8:2056][sample]
        full = buffers[name] = np.empty(4+codes.size*256,dtype='u1')
        full[:4] = packet[:4]
        full[4:].reshape(256,*codes.shape)[:] = codes
        args = (mode,full.ctypes.data,dirs.ctypes.data,x.ctypes.data,out.ctypes.data)
        lib.stream_layer(*args)
        pairs = layers[0].reshape(32,2,64).transpose(0,2,1).reshape(-1,2)
        tile = pairs[sample].transpose(0,2,1).reshape(64,4096).copy()
        np.testing.assert_allclose(out,summed@tile,rtol=.001,atol=.003)
        calls[name] = args
    large = compare(lib.stream_layer,calls,60,rng)
    return dict(flags=flags, explicit_avx512=bool(lib.vector_lookup()), digits=trials, large_ms=large)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as td, threadpool_limits(limits=1):
        output = dict(machine=platform.machine(), compiler=subprocess.check_output(
            [os.environ.get('CXX','c++'),'--version'],text=True).splitlines()[0],
            native=run(Path(td),False), portable=run(Path(td),True))
    for variant in ['native','portable']:
        runs = output[variant]
        for name in formats:
            print(variant,name,sum(t['stats'][name]['correct'] for t in runs['digits']),
                  'of 1800, mean rel L2',np.mean([t['stats'][name]['error'] for t in runs['digits']]),file=sys.stderr)
        for case in ['digits','large']:
            a,b = [np.concatenate([t['ms'][key] for t in runs['digits']]) if case=='digits'
                   else np.asarray(runs['large_ms'][key]) for key in ['int4','polar']]
            print(variant,case,'ms INT4/polar',np.median(a),np.median(b),
                  'median paired ratio',np.median(a/b),'polar wins',sum(a>b),'of',len(a),file=sys.stderr)
    print(json.dumps(output,indent=2))
