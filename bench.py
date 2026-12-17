"""Run CPU inference from five frozen models using the same two dense layers."""
import argparse
import ctypes as ct
import hashlib
import json
import os
import platform
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from statistics import mean, median

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
SEED = 20261216
HALF = np.array([(1, 0), (12, 5), (1, 1), (5, 12), (0, 1),
                 (-5, 12), (-1, 1), (-12, 5)], dtype=np.float64)
HALF /= np.linalg.norm(HALF, axis=1, keepdims=True)
DIRS = np.ascontiguousarray(np.vstack([HALF, -HALF]).T, dtype='<f4')


def encode(raw, width, k):
    """Fixed 7 uses the TAC2 exponent mode. Ranked 9 is a separate lab format."""
    blocks, offsets = [], [0]
    shift = 8 * width - 9
    sign = 1 << shift
    for start in range(0, len(raw), 1024):
        words = np.frombuffer(raw[start:start+1024], '<u%d' % width).tolist()
        exps = [(w >> shift) & 255 for w in words]
        ranks = {e: i for i, (e, _) in enumerate(Counter(exps).most_common(k))}
        rest = b''.join((((w >> 8) & sign) | (w & (sign - 1))).to_bytes(width-1, 'little')
                        for w in words)
        bits = pos = 0
        literals = bytearray()
        for e in exps:
            r = ranks.get(e, k)
            if k == 7:
                bits |= r << pos
                pos += 3
                if r == 7:
                    literals.append(e)
            elif r == 9:
                bits |= (63 | (e << 6)) << pos
                pos += 14
            else:
                level, digit = divmod(r, 3)
                bits |= (((digit + 1) << (2 * level)) - 1) << pos
                pos += 2 * (level + 1)
        tags = bits.to_bytes((pos + 7) // 8, 'little')
        block = bytes([254 if width == 2 else 255]) + bytes(ranks).ljust(k, b'\0')
        blocks.append(block + tags + literals + rest)
        offsets.append(offsets[-1] + len(blocks[-1]))
    header = struct.pack('<4sQB', b'TAC2' if k == 7 else b'AX09', len(raw), 0)
    return header + struct.pack(f'<{len(offsets)}Q', *offsets) + b''.join(blocks)


def restore(data, width, k):
    """Independent bit-by-bit reference for the generated packets."""
    magic, size, mode = struct.unpack_from('<4sQB', data)
    assert (magic, mode) == (b'TAC2' if k == 7 else b'AX09', 0)
    count = (size + 1023) // 1024
    offsets = struct.unpack_from(f'<{count+1}Q', data, 13)
    payload = data[13 + 8 * len(offsets):]
    assert offsets[0] == 0 and offsets[-1] == len(payload)
    out = bytearray()
    for i in range(count):
        b = payload[offsets[i]:offsets[i+1]]
        assert b[0] == (254 if width == 2 else 255)
        n = min(1024, size - i*1024) // width
        pos = (1 + k) * 8
        lit = 1 + k + (3 * n + 7) // 8
        base = len(b) - n * (width - 1)

        def take(nbits):
            nonlocal pos
            v = 0
            for j in range(nbits):
                v |= ((b[pos // 8] >> (pos % 8)) & 1) << j
                pos += 1
            return v

        for j in range(n):
            if k == 7:
                code = take(3)
                e = b[lit] if code == 7 else b[1+code]
                lit += int(code == 7)
            else:
                for tier in range(3):
                    digit = take(2)
                    if digit != 3:
                        e = b[1 + tier * 3 + digit]
                        break
                else:
                    e = take(8)
            start = base + j * (width - 1)
            v = int.from_bytes(b[start:start+width-1], 'little')
            shift = 8 * width - 9
            value = (v >> shift) << (shift+8) | (e << shift) | (v % (1 << shift))
            out.extend(value.to_bytes(width, 'little'))
        assert (lit if k == 7 else (pos + 7) // 8) == base
    return bytes(out)


def matrices(w):
    return w[:4096].reshape(64, 64), w[4096:].reshape(64, 10)


def fit_pairs(pairs, polar, percents, counts=None):
    """Fit one scale per matrix. Repeated pairs may be passed once with their counts."""
    if polar:
        dots = pairs @ DIRS
        index = dots.argmax(axis=-1)
        unit = DIRS.T[index]
        projection = dots.max(axis=-1, keepdims=True)
        base = np.linalg.norm(pairs, axis=-1).max() / 15
    else:
        base = np.abs(pairs).max() / 7
    best_error = float('inf')
    for percent in percents:
        scale = np.float32(base * np.float32(percent / 100))
        if polar:
            q = np.clip(np.rint(projection / scale), 0, 15)
            recon = q * scale * unit
            code = (q[..., 0].astype('u1') << 4) | index.astype('u1')
        else:
            q = np.clip(np.rint(pairs / scale), -7, 7)
            recon = q * scale
            packed = (q + 7).astype('u1')
            code = packed[..., 0] | (packed[..., 1] << 4)
        squared = np.square(recon - pairs)
        if counts is not None:
            squared = squared * counts[..., None]
        error = squared.sum(dtype=np.float64)
        if error < best_error:
            best_error, chosen, packet = error, scale, code
    lo, hi = packet & 15, packet >> 4
    if polar:
        decoded = hi[..., None].astype('f4') * chosen * DIRS.T[lo]
    else:
        decoded = (np.stack([lo, hi], axis=-1).astype('f4') - 7) * chosen
    return chosen, packet, decoded


def pack4(weights, polar, tune):
    """Fit on weights only. No examples, gradients, or changes to biases."""
    scales, codes, restored = [], [], []
    for m in matrices(weights):
        pairs = m.reshape(32, 2, -1).transpose(0, 2, 1).copy()
        percents = range(40, 101) if tune else [100]
        chosen, packet, decoded = fit_pairs(pairs, polar, percents)
        scales.append(chosen)
        codes.append(packet.tobytes())
        restored.append(decoded.transpose(0, 2, 1).reshape(m.shape))
    return struct.pack('<ff', *scales) + b''.join(codes), restored


def reference(layers, b, x):
    return np.maximum(x @ layers[0] + b[:64], 0) @ layers[1] + b[64:]


def trial(fn, w, b, x, y, seed):
    cases, scores, audit = {}, {}, {}
    bits = w.view('<u4')
    bf = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype('<u2')
    for name, array in [('fp32', w), ('bf16', bf)]:
        raw = array.tobytes()
        width = array.itemsize
        baseline = w if width == 4 else (bf.astype('<u4') << 16).view('<f4')
        audit[name] = hashlib.sha256(raw).hexdigest()
        cases[name] = (10 * width, raw, matrices(baseline))
        for k in (7, 9):
            packet = encode(raw, width, k)
            assert restore(packet, width, k) == raw
            cases[f'{name}_{k}'] = (10 * width + k, packet, matrices(baseline))
    for tune in [False, True]:
        for polar in [False, True]:
            name = ('polar' if polar else 'int4') + ('_fit' if tune else '_max')
            cases[name] = (1 + int(polar), *pack4(w, polar, tune))

    calls, times, results = {}, {}, {}
    for name, (mode, packet, layers) in cases.items():
        out = np.empty((len(x), 10), dtype='<f4')
        scores[name] = out
        calls[name] = (mode, packet, b.ctypes.data, DIRS.ctypes.data,
                       x.ctypes.data, out.ctypes.data, len(x))
        fn(*calls[name])
        ref = reference(layers, b, x)
        np.testing.assert_allclose(out, ref, rtol=2e-5, atol=2e-5)
        pred = out.argmax(axis=1)
        np.testing.assert_array_equal(pred, ref.argmax(axis=1))
        if mode > 10:
            assert out.tobytes() == scores[name.split('_')[0]].tobytes()
        results[name] = dict(weight_bytes=len(packet), model_bytes=len(packet) + b.nbytes,
                             direction_table_bytes=DIRS.nbytes if mode == 2 else 0,
                             correct=int((pred == y).sum()),
                             changed_vs_fp32=int((pred != scores['fp32'].argmax(axis=1)).sum()))
        times[name] = []

    # Rotate execution order. Each call processes 360 independent examples one by one.
    names = list(calls)
    for i in range(11):
        for name in names[i % len(names):] + names[:i % len(names)]:
            start = time.thread_time_ns()
            fn(*calls[name])
            times[name].append((time.thread_time_ns() - start) / len(x) / 1000)
    for name in results:
        results[name]['us'] = round(median(times[name]), 5)
    return dict(seed=seed, hashes=audit, runs=results)


def stream_test(lib, w):
    """Stress memory traffic. Replicate a resampled tile in memory, never in the kernel."""
    fn = lib.stream_layer
    fn.argtypes = [ct.c_int] + [ct.c_void_p]*4
    fn.restype = None
    rng = np.random.default_rng(SEED)
    sample = rng.integers(2048, size=(32, 4096))
    x = rng.standard_normal(16384, dtype='f4')
    summed = x.reshape(256, 64).sum(axis=0, dtype='f8')
    out = np.empty(4096, dtype='f4')

    def expand(m):
        pairs = m.reshape(32, 2, 64).transpose(0, 2, 1).reshape(-1, 2)
        return pairs[sample].transpose(0, 2, 1).reshape(64, 4096).copy()

    def measure(mode, full, expected):
        args = (mode, full.ctypes.data, DIRS.ctypes.data, x.ctypes.data, out.ctypes.data)
        fn(*args)
        np.testing.assert_allclose(out, expected, rtol=0.001, atol=0.003)
        if mode == 20:
            baseline[:] = out
        if mode in (27, 29):
            assert baseline.tobytes() == out.tobytes()
        times = []
        for _ in range(7):
            start = time.thread_time_ns()
            fn(*args)
            times.append((time.thread_time_ns() - start) / 1e6)
        return dict(weight_bytes=full.nbytes, shared_table_bytes=128 if mode == 2 else 0,
                    median_cpu_ms=round(median(times), 4), samples_ms=[round(t, 4) for t in times])

    def repeat_packet(tile, k):
        packed = encode(tile.tobytes(), 2, k)
        assert restore(packed, 2, k) == tile.tobytes()
        n = tile.nbytes // 1024
        old = np.frombuffer(packed, '<u8', count=n+1, offset=13)
        payload = packed[13 + 8*(n+1):]
        lengths = np.tile(np.diff(old), 256)
        offsets = np.empty(len(lengths)+1, dtype='<u8')
        offsets[0] = 0
        np.cumsum(lengths, out=offsets[1:])
        prefix = struct.pack('<4sQB', packed[:4], tile.nbytes * 256, 0) + offsets.tobytes()
        full = np.empty(len(prefix) + 256*len(payload), dtype='u1')
        full[:len(prefix)] = np.frombuffer(prefix, 'u1')
        full[len(prefix):].reshape(256, -1)[:] = np.frombuffer(payload, 'u1')
        return full

    tile = expand(matrices(w)[0])
    bits = tile.view('<u4')
    bf = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype('<u2')
    ref = summed @ (bf.astype('<u4') << 16).view('<f4')
    baseline = np.empty_like(out)
    result = {'fp32': measure(40, np.tile(tile, (256,1)), summed @ tile),
              'bf16': measure(20, np.tile(bf, (256,1)), ref)}
    for k in (7, 9):
        result[f'bf16_{k}'] = measure(20+k, repeat_packet(bf, k), ref)
    for polar in (False, True):
        packet, layers = pack4(w, polar, True)
        codes = np.frombuffer(packet, 'u1', count=2048, offset=8)[sample]
        full = np.empty(4 + codes.size * 256, dtype='u1')
        full[:4] = np.frombuffer(packet, 'u1', count=4)
        full[4:].reshape(256, *codes.shape)[:] = codes
        result['polar_fit' if polar else 'int4_fit'] = measure(
            1 + int(polar), full, summed @ expand(layers[0]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--large', action='store_true', help='also time a synthetic 64 Mi-weight layer')
    parser.add_argument('--portable', action='store_true', help='disable explicit AVX-512 kernels')
    options = parser.parse_args()
    if sys.byteorder != 'little' or not __debug__:
        raise RuntimeError('Run with assertions enabled on a little-endian CPU')
    x, y = load_digits(return_X_y=True)
    _, x, _, y = train_test_split(x.astype('f4') / 16, y, stratify=y,
                                  test_size=0.2, random_state=SEED)
    x = np.ascontiguousarray(x)
    with np.load(HERE / 'weights.npz', allow_pickle=False) as data:
        w, b = [np.ascontiguousarray(data[k], dtype='<f4') for k in ('weights', 'biases')]
    assert w.shape == (5, 4736) and b.shape == (5, 74) and x.shape == (360, 64)
    flags = ['-std=c++17', '-O3', '-ffp-contract=off', '-fno-fast-math', '-fPIC', '-shared']
    if platform.machine() in ('x86_64', 'AMD64'):
        flags.append('-march=native')
    elif platform.machine() in ('arm64', 'aarch64'):
        flags.append('-mcpu=native')
    if options.portable:
        flags.append('-DATLAS_PORTABLE')
    cxx = os.environ.get('CXX', 'c++')
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / 'kernels.so'
        subprocess.run([cxx, *flags, str(HERE / 'kernels.cpp'), '-o', str(lib)], check=True)
        library = ct.CDLL(str(lib))
        fn = library.infer
        fn.argtypes = [ct.c_int, ct.c_char_p] + [ct.c_void_p]*4 + [ct.c_int]
        fn.restype = None
        trials = [trial(fn, wi, bi, x, y, SEED+i) for i, (wi, bi) in enumerate(zip(w,b))]
        large = stream_test(library, w[0]) if options.large else None
    table = {}
    for name in trials[0]['runs']:
        rs = [t['runs'][name] for t in trials]
        table[name] = {
            'weight_bytes_mean': mean(r['weight_bytes'] for r in rs),
            'model_bytes_mean_with_bias': mean(r['model_bytes'] for r in rs),
            'shared_table_bytes': rs[0]['direction_table_bytes'],
            'accuracy_percent': round(mean(r['correct'] for r in rs)/len(y)*100, 4),
            'top1_changes_vs_fp32': sum(r['changed_vs_fp32'] for r in rs),
            'median_us_per_example': median(r['us'] for r in rs)}
    report = dict(machine=platform.machine(), explicit_avx512=bool(library.vector_lookup()),
        compiler=subprocess.check_output(
        [cxx, '--version'], text=True).splitlines()[0], flags=flags, numpy=np.__version__,
        examples_per_model=len(y), split_seed=SEED, trials=trials, summary=table,
        synthetic_16384x4096=large)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
