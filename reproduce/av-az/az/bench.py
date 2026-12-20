"""Time complete warm file loads to two CPU byte strings, one matrix at a time."""
from pathlib import Path
from time import perf_counter_ns as clock
from importlib import metadata, util
import argparse
import csv
import ctypes as ct
import hashlib
import os
import struct
import zstandard as zstd

ROOT = Path('packets')
INDEX_SIZE = 68
HEADER = struct.Struct('<4sHHII')
# File suffix and native decoder method (see decode.cpp).
METHODS = {
    'raw': ('raw', None), 'zstd3': ('zst', None), 'ptwm': ('ptwm', None),
    'wrap_ref': ('wrap', 0), 'wrap_crc': ('wrap', 1), 'wrap_single': ('wrap', 2),
    'wrap_split': ('wrap', 3), 'wrap_four': ('wrap', 5), 'wrap_4x2': ('wrap', 6),
    'tab_4x2': ('tab', 6),
}


FOLLOWUP = {
    'ptwm': ('ptwm', None), 'wrap_ref': ('wrap', 0), 'wrap_split': ('wrap', 3),
    'wrap_4x2': ('wrap', 6), 'small_split': ('wrap', 3), 'small_4x2': ('wrap', 6),
    'loop_split': ('wrap', 3), 'combined_split': ('wrap', 3),
}


def binding(name):
    native = ct.CDLL('./' + name + '.so').load_tab1
    native.argtypes = [ct.c_char_p, ct.c_size_t, ct.c_void_p, ct.c_size_t,
                       ct.c_int, ct.c_void_p, ct.c_size_t]
    native.restype = ct.c_int
    return native


def bindings(followup):
    if (metadata.version('ptwm'), zstd.__version__) != ('1.1.0', '0.25.0'):
        raise ValueError('PTWM 1.1.0 and zstandard 0.25.0 required')
    if os.environ.get('RAYON_NUM_THREADS') != '2':
        raise ValueError('set RAYON_NUM_THREADS=2')
    # The wheel's public Python package imports torch. Load just the pinned
    # native binding on both hosts so the Pi needs no PyTorch installation.
    path, = metadata.distribution('ptwm').locate_file('ptwm').glob('_core*.so')
    spec = util.spec_from_file_location('_core', path)
    core = util.module_from_spec(spec)
    spec.loader.exec_module(core)
    libs = {'wrap': binding('tab1')}
    if followup:
        for key in ('small', 'loop', 'combined'):
            libs[key] = binding(key)
    methods = FOLLOWUP if followup else METHODS
    by_name = {m: libs.get(m.split('_')[0], libs['wrap']) for m in methods}
    return core.decode_model, by_name, zstd.ZstdDecompressor(), methods


def validate(row, i):
    paths = {ext: ROOT / f'{i:02}.{ext}' for ext in ('raw', 'zst', 'ptwm', 'tab', 'wrap', 'idx')}
    if int(row['index']) != i:
        raise ValueError('packet order')
    for ext, path in paths.items():
        if ext == 'idx':
            continue
        data = path.read_bytes()
        if len(data) != int(row[ext]) or hashlib.sha256(data).hexdigest() != row[ext + '_sha256']:
            raise ValueError(f'packet digest mismatch for {i} {ext}')
    return paths


def run_matrix(i, row, tools, keys, trials):
    ptwm, libraries, zreader, methods = tools
    paths = validate(row, i)
    rows, stride = int(row['rows']), int(row['stride'])
    cut = rows * stride
    size = int(row['raw'])
    if size != cut + cut // 16 or size != 6266880:
        raise ValueError('matrix dimensions')
    name = row['name']
    scale = name[:-6] + 'scale'
    ref = paths['raw'].read_bytes()
    expected = ref[:cut], ref[cut:]

    t = clock()
    packet = paths['tab'].read_bytes()
    idx = ct.create_string_buffer(INDEX_SIZE)
    buffer = ct.create_string_buffer(size)
    if libraries['wrap_ref'](packet, len(packet), buffer, size, 4, idx, INDEX_SIZE):
        raise ValueError('index build failed')
    paths['idx'].write_bytes(idx.raw)
    build_ns = clock() - t
    if buffer.raw != ref:
        raise ValueError('index build output')
    keys.append(dict(index=i, bytes=INDEX_SIZE, sha256=hashlib.sha256(idx.raw).hexdigest(),
                     build_ns=build_ns))
    del idx, packet, buffer, ref

    def recover(method):
        ext, mode = methods[method]
        data = paths[ext].read_bytes()
        index = paths['idx'].read_bytes() if mode is not None and mode >= 3 else None
        read = clock()
        if ext == 'raw':
            result = data
        elif ext == 'zst':
            result = zreader.decompress(data)
        elif ext == 'ptwm':
            planes = dict(ptwm(data, False))
            return (bytes(planes[name]), bytes(planes[scale])), read
        else:
            if ext == 'wrap':
                (key, payload), = ptwm(data, False)
                header = HEADER.unpack_from(payload)
                if key != name + '.tab1' or header != (b'TA01', 1, 32, rows, stride):
                    raise ValueError('bridge header')
                data = payload[HEADER.size:]
            buf = ct.create_string_buffer(size)
            if libraries[method](data, len(data), buf, size, mode, index,
                                 0 if index is None else len(index)):
                raise ValueError('TAB1 decode')
            result = buf.raw
        return (result[:cut], result[cut:]), read

    for method in methods:
        if recover(method)[0] != expected:
            raise ValueError(f'warm-up {i} {method}')

    # Each method visits every position nine times over 18 matrices.
    names = list(methods)
    order = ([0, 1, 9, 2, 8, 3, 7, 4, 6, 5] if len(names) == 10
             else [0, 1, 7, 2, 6, 3, 5, 4])
    for trial in range(len(names) // 2):
        offset = (2 * trial + i) % len(names)
        for pos, k in enumerate(order):
            method = names[(k + offset) % len(names)]
            start = clock()
            original, read = recover(method)
            end = clock()
            if original != expected:
                raise ValueError(f'sample {i} {method} {trial}')
            checked = clock()
            del original
            trials.append(dict(index=i, trial=trial, order=pos, method=method,
                               read_ns=read-start, total_ns=end-start, verify_ns=checked-end))
    print(i, name, 'OK', flush=True)


def save(path, records):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('host', choices=['m1', 'pi4'])
    parser.add_argument('--followup', action='store_true')
    args = parser.parse_args()
    host = args.host + ('-followup' if args.followup else '')
    tools = bindings(args.followup)
    with Path('packets.csv').open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 18:
        raise ValueError('expected 18 matrices')
    keys, trials = [], []
    for i, row in enumerate(rows):
        run_matrix(i, row, tools, keys, trials)
        save(Path(host + '-indices.csv'), keys)
        save(Path(host + '-loads.csv'), trials)


if __name__ == '__main__':
    main()
