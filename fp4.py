"""MXFP4 expert projection benchmark. Python 3, NumPy, C++17. Inputs stay read-only."""

import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess
import tempfile
import time

import numpy as np


def read_expert(model, requested):
    """Read only one raw DeepSeek expert matrix and its matching scale tensor."""
    files = sorted(model.glob("*.safetensors")) if model.is_dir() else [model]
    for path in files:
        with path.open('rb') as f:
            size = int.from_bytes(f.read(8), 'little')
            if not 2 <= size <= 100_000_000:
                raise ValueError(f'Invalid safetensors header in {path.name}')
            header = json.loads(f.read(size))
            base = f.tell()
            for name in sorted(header):
                if requested is not None and name != requested:
                    continue
                if not re.search(r'\.experts\.\d+\.[^.]+\.weight$', name):
                    continue
                info = header[name]
                if info['dtype'] != 'I8' or len(info['shape']) != 2:
                    continue
                rows, stride = info['shape']
                if not (
                    0 < rows <= 65536
                    and rows % 64 == 0
                    and 0 < stride <= 65536
                    and stride % 16 == 0
                    and rows * stride <= 128 * 1024**2
                ):
                    raise ValueError('Expected MXFP4 shape divisible by 64 outputs, 32 inputs')
                prefix = name[: -len('weight')]
                si = next(
                    (
                        header[prefix + s]
                        for s in ('scale', 'weight_scale_inv')
                        if prefix + s in header
                    ),
                    None,
                )
                if not si or si['dtype'] != 'F8_E8M0' or si['shape'] != [rows, stride // 16]:
                    raise ValueError('Expected a matching E8M0 block-32 scale in the same shard')

                def load(meta):
                    start, end = meta['data_offsets']
                    count = rows * meta['shape'][1]
                    if not (
                        0 <= start < end
                        and end - start == count
                        and base + end <= os.fstat(f.fileno()).st_size
                    ):
                        raise ValueError('Invalid or truncated tensor')
                    f.seek(base + start)
                    return np.fromfile(f, 'u1', count=count).reshape(meta['shape'])

                w, s = load(info), load(si)
                if np.any(s == 255):
                    raise ValueError('E8M0 reserved NaN scale')
                return name, w, s
    raise ValueError('No matching I8 routed expert found')


def parser_check(tmp):
    name = 'layers.0.ffn.experts.0.w1.weight'
    f = tmp / 'example.safetensors'
    w = np.arange(64 * 16, dtype='u1').reshape(64, 16)
    s = np.arange(64, dtype='u1').reshape(64, 1)
    for suffix in ('scale', 'weight_scale_inv'):
        header = {
            name: dict(dtype='I8', shape=w.shape, data_offsets=[0, w.size]),
            name[:-6]
            + suffix: dict(dtype='F8_E8M0', shape=s.shape, data_offsets=[w.size, w.size + s.size]),
        }
        data = json.dumps(header).encode()
        data += b' ' * (-len(data) % 8)
        f.write_bytes(len(data).to_bytes(8, 'little') + data + w.tobytes() + s.tobytes())
        key, weights, scales = read_expert(f, name)
        assert key == name and np.array_equal(weights, w) and np.array_equal(scales, s)
    for ending in (b'\xff', b''):
        f.write_bytes(f.read_bytes()[:-1] + ending)
        try:
            read_expert(f, None)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid scale or truncated tensor accepted')


def build(tmp, portable=False):
    arch = platform.machine()
    flags = ['-std=c++17', '-O3', '-ffp-contract=off', '-fno-fast-math', '-fPIC', '-shared']
    if arch in ('x86_64', 'AMD64'):
        flags.append('-march=native')
    elif arch in ('arm64', 'aarch64'):
        flags.append('-mcpu=native')
    if portable:
        flags.append('-DFP4_PORTABLE')
    cxx = os.environ.get('CXX', 'c++')
    lib = tmp / 'mx.so'
    subprocess.run([cxx, *flags, str(Path(__file__).with_suffix('.cpp')), '-o', str(lib)], check=True)
    obj = ct.CDLL(str(lib))
    obj.project.argtypes = [ct.c_int] + [ct.c_void_p] * 4 + [ct.c_int] * 2
    obj.project.restype = None
    compiler = subprocess.check_output([cxx, '--version'], text=True).splitlines()[0]
    return obj, dict(architecture=arch, compiler=compiler, flags=flags, avx512=bool(obj.has_direct()))


def reference(w, s, x):
    # Independent row-major oracle, matching the precise pair, group, then row order.
    base = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype='f4')
    lut = np.r_[base, -base]
    lut[8] = 0.0
    exp = np.ldexp(np.ones_like(s, dtype='f4'), s.astype('i2') - 127)
    ref = np.zeros(len(w), dtype='f4')
    for g, act in enumerate(x.reshape(-1, 32)):
        q = w[:, 16 * g : 16 * g + 16]
        pairs = lut[q & 15] * act[::2] + lut[q >> 4] * act[1::2]
        group = np.cumsum(pairs, axis=1, dtype='f4')[:, -1]
        ref += group * exp[:, g]
    if not np.all(np.isfinite(ref)):
        raise ValueError('Nonfinite output from reference')
    return ref


def run(obj, w, s, nrounds):
    """Reorder once, check three paths, then time only the projection on each vector."""
    rng = np.random.default_rng(20261216)
    rows, groups = s.shape
    x = np.empty(groups * 32, dtype='f4')
    y = np.empty(rows, dtype='f4')
    begin = time.perf_counter_ns()
    v = w.reshape(rows // 64, 64, groups, 16).transpose(2, 0, 3, 1).copy()
    scales = s.T.copy()
    layout_ms = (time.perf_counter_ns() - begin) / 1e6
    np.testing.assert_array_equal(v.transpose(1, 3, 0, 2).reshape(w.shape), w)
    np.testing.assert_array_equal(scales.T, s)
    modes = ['tiled_decode', 'tiled_lookup']
    if obj.has_direct():
        modes.append('row_decode')
    fn = obj.project
    args = {}
    for i, mode in enumerate(modes):
        data, factors = (w, s) if i == 2 else (v, scales)
        args[mode] = (
            i,
            data.ctypes.data,
            factors.ctypes.data,
            x.ctypes.data,
            y.ctypes.data,
            rows,
            groups,
        )
    diff = {m: 0.0 for m in modes}
    times = {m: [] for m in modes}
    for _ in range(max(nrounds, 1)):
        rng.standard_normal(out=x, dtype='f4')
        ref = reference(w, s, x)
        for mode in modes:
            y.fill(np.nan)
            fn(*args[mode])
            error = float(np.max(np.abs(y - ref)))
            if mode == 'row_decode':
                # Different order of reduction. Compare relative to peak response.
                assert error <= 1e-5 * float(np.abs(ref).max()) + 1e-9
            else:
                assert ref.tobytes() == y.tobytes(), (mode, error)
            diff[mode] = max(diff[mode], error)
        if not nrounds:
            return
        batch = {m: [] for m in modes}
        for _ in range(15):
            for i in rng.permutation(len(modes)):
                key = modes[i]
                argv = args[key]
                start = time.thread_time_ns()
                fn(*argv)
                batch[key].append((time.thread_time_ns() - start) / 1e6)
        for key in modes:
            times[key].append(median(batch[key]))
    paired = [a / b for a, b in zip(times['tiled_decode'], times['tiled_lookup'])]
    return dict(
        shape=[rows, groups * 32],
        payload_bytes=w.nbytes + s.nbytes,
        vectors_checked=nrounds,
        calls_per_trial=15,
        code_sha256=hashlib.sha256(w).hexdigest(),
        scale_sha256=hashlib.sha256(s).hexdigest(),
        repack_ms=layout_ms,
        max_abs_error=diff,
        trial_medians_ms=times,
        median_ms={k: median(t) for k, t in times.items()},
        paired_speedup=paired,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, help='Local shard or checkpoint directory')
    parser.add_argument('--tensor', help='Full tensor name of an expert .weight')
    parser.add_argument('--portable', action='store_true', help='Disable explicit AVX-512 kernels')
    opts = parser.parse_args()
    if not __debug__ or opts.tensor and not opts.model:
        parser.error('Enable assertions and use --tensor only with --model')
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        parser_check(tmp)
        obj, metadata = build(tmp, opts.portable)
        # One block per row, spanning all 256 byte codes. Include the exceptional scale 0.
        probe = np.tile(np.arange(256, dtype='u1'), 4).reshape(64, 16)
        scales = np.full((64, 1), 127, dtype='u1')
        scales[0] = 0
        run(obj, probe, scales, 0)
        if opts.model:
            name, w, s = read_expert(opts.model, opts.tensor)
        else:
            name = 'synthetic'
            rng = np.random.default_rng(12345)
            w = rng.integers(0, 256, (2304, 2560), dtype='u1')
            s = rng.integers(111, 127, (2304, 160), dtype='u1')
        print(json.dumps(dict(metadata=metadata, tensor=name, **run(obj, w, s, 5)), indent=2))


if __name__ == '__main__':
    main()
