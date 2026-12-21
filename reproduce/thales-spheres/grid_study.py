"""Paired experiments with fixed eight-bit sphere and Cartesian grids."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

import compact
import cuboids
import grid_design as design
import language as lm
import mixed
import scale_code
import six
from restore import expand

ROOT = Path(__file__).resolve().parent
OUT = lm.OUT / 'grids'
SPLITS = {'validation': (2441,2442,2443), 'suffix': lm.RUNS, 'prefix': tuple(range(1401,1406))}


def samples(corpus, split):
    alphabet, head, tail = lm.corpus(corpus)
    n = (len(head) + len(tail)) // 10
    if split == 'validation':
        train, test = head[n:8*n], head[8*n:]
    elif split == 'suffix':
        train, test = head, tail
    elif split == 'prefix':
        train, test = np.concatenate((head[n:], tail)), head[:n]
    else:
        raise ValueError(f'Unsupported split {split}')
    if len(set(train)) != lm.V:
        raise ValueError('Training block is missing characters')
    return alphabet, train, test


def packet_for(palette, alphabet, q):
    if palette.name in ('grid16', 'radial2'):
        mode = 7 if palette.name == 'grid16' else 4
        encoder = cuboids.Layered(mode)
        assert np.array_equal(encoder.book.astype(int)*4, palette.book)
        return encoder.encode(alphabet, q)[0]
    mode = next(k for k,v in scale_code.NAMES.items() if v == palette.name)
    encoder = six.Six(mode)
    assert np.array_equal(encoder.book, palette.book)
    return encoder.encode(alphabet, q)


def check_graph(q, test, reference):
    """Compare the training graph directly with the expanded score digest."""
    params = [torch.tensor(t, dtype=torch.float32)/scale for t,(scale,_,_) in zip(q, lm.LAYERS)]
    digest = sha256()
    windows = torch.tensor(test, dtype=torch.long).unfold(0, lm.C+1, 1)
    for batch in windows.split(2048):
        y = mixed.forward(params, batch[:,:lm.C], 2) * 2048
        assert torch.equal(y, y.round())
        digest.update(y.int().numpy().tobytes())
    assert digest.hexdigest() == reference


def experiment(job):
    corpus, dest, split, seed, label = job
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    alphabet, train, test = samples(corpus, split)
    name = label.removesuffix('_plain')
    palette = design.Grid(name, len(train), name == label)
    begin = time.perf_counter()
    q, history = mixed.fit(train, seed, 2, palette)
    seconds = time.perf_counter() - begin
    assert palette.step == lm.EPOCHS*palette.steps + 1
    full = mixed.expanded(q, 2)
    row = lm.score(test, full, 0)
    row.update(name=label, split=split, seed=seed, training_bpc=history, seconds=seconds,
               changes=palette.changes, train=len(train), test=len(test),
               book_sha256=lm.digest(palette.book.astype('u1').tobytes()))
    if split != 'validation':
        check_graph(q, test, row['logits_sha256'])
        dense = lm.encode(alphabet, full, 0)
        packet = packet_for(palette, alphabet, q)
        archive, blocks = compact.encode(packet)
        stem = dest / f'{label}-{seed}'
        stem.with_suffix('.bin').write_bytes(packet)
        stem.with_suffix('.tz').write_bytes(archive)
        disk = stem.with_suffix('.tz').read_bytes()
        assert len(packet) == 34427 and len(dense) == 110203
        assert compact.decode(disk) == packet == stem.with_suffix('.bin').read_bytes()
        assert expand(disk) == dense
        ids = np.frombuffer(packet, 'u1', 8192, 17529).reshape(lm.H,4,16)
        weights = q[1][:,192:].reshape(lm.H,4,16,3).astype(int)
        norm2 = (weights**2).sum(axis=-1)
        books = (palette.book**2).sum(axis=-1)
        counts = [[int((norm2[:,j] == r).sum()) for r in np.unique(books[j])] for j in range(4)]
        assert all(sum(a) == 2048 for a in counts)
        row.update(sha256=lm.digest(packet), dense_sha256=lm.digest(dense),
                   archive_sha256=lm.digest(disk), archive_bytes=len(disk), blocks=blocks,
                   active_codes=[len(np.unique(ids[:,j])) for j in range(4)],
                   layer_counts=counts)
    print(split, label, seed, round(row['bpc'], 6), row.get('archive_bytes', ''), flush=True)
    (dest / f'{label}-{seed}.json').write_text(json.dumps(row, indent=2)+'\n')
    return row


def validation_table(rows, path):
    with path.open('w',newline='') as f:
        keys = ('name','seed','bpc','correct','total','logits_sha256','book_sha256')
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(sorted(rows,key=lambda r:(r['name'],r['seed'])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, default=lm.SOURCE)
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--split', choices=SPLITS)
    parser.add_argument('--seed', type=int, help='Override the seeds for a single split')
    parser.add_argument('--models', nargs='+', help='Subset of the named designs')
    args = parser.parse_args()
    if args.seed is not None and not args.split:
        parser.error('--seed needs --split')
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if args.models:
        if len(set(args.models)) != len(args.models):
            parser.error('Each model should be listed once')
        allowed = design.CANDIDATES if args.split == 'validation' else design.FINAL
        unknown = set(args.models) - set(allowed) - {'grid16_plain', 'radial2_plain'}
        if unknown:
            parser.error(f'Unavailable models for this split: {sorted(unknown)}')
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = []
    for split in ([args.split] if args.split else ('suffix','prefix')):
        names = args.models or (design.CANDIDATES if split == 'validation' else design.FINAL)
        seeds = (args.seed,) if args.seed is not None else SPLITS[split]
        for i, seed in enumerate(seeds):
            for j in range(len(names)):
                label = names[(i + j) % len(names)]
                jobs.append((args.corpus, args.out, split, seed, label))
    if args.jobs == 1:
        rows = [experiment(job) for job in jobs]
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(experiment, jobs))
    if args.split == 'validation' and not args.models and args.seed is None:
        validation_table(rows, args.out/'validation.csv')


if __name__ == '__main__':
    main()
