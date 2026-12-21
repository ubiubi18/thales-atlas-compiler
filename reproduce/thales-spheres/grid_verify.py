"""Verify held-out scores, archive recovery and fast Apple Silicon inference."""
import argparse
import json
from pathlib import Path
import random
import subprocess
import tempfile

import numpy as np

import check_deploy as cpu
import compact
import grid_design as design
from grid_study import ROOT, OUT, SPLITS, samples
import language as lm
import scale_code
from restore import expand

TIMED = ('grid16', 'grid18', 'one129', 'two63', 'one_pos', 'two_pos', 'grid_pos') + design.FITTED


def check_tables(lib, directory, temp):
    assert (ROOT/'grid_tables.inc').read_text() == '\n'.join(design.native_tables())+'\n'
    # Reuse a single network and change only the table identifier and code bytes.
    data = (directory/'one129-801.bin').read_bytes()
    cpu.check_overflow(lib, data)
    path = temp/'corners.bin'
    for mode in range(1, max(scale_code.GRIDS)+1):
        if mode in scale_code.GRIDS:
            scale_code.check(mode)
        path.write_bytes(data[:4]+bytes([mode])+data[5:])
        cpu.check_corners(lib, path)
    for mode in (0, max(scale_code.GRIDS)+1, 255):
        invalid = data[:4]+bytes([mode])+data[5:]
        for load in (expand, lambda src: cpu.Runner(lib, 2, src)):
            try:
                load(invalid)
            except ValueError:
                continue
            raise AssertionError(f'Unsupported grid {mode} was accepted')


def check_model(lib, directory, name, seed, split, tokens, prompts):
    stem = directory/f'{name}-{seed}'
    row = json.loads(stem.with_suffix('.json').read_bytes())
    assert (row['name'],row['seed'],row['split']) == (name,seed,split)
    packet = stem.with_suffix('.bin').read_bytes()
    archive = stem.with_suffix('.tz').read_bytes()
    dense = expand(archive)
    assert len(packet) == 34427 and len(dense) == 110203 and compact.decode(archive) == packet
    assert len(archive) == row['archive_bytes'] and cpu.sha(archive) == row['archive_sha256']
    assert cpu.sha(packet) == row['sha256'] and cpu.sha(dense) == row['dense_sha256']
    assert row['checked'] == lm.V*(len(tokens)-lm.C)
    assert row['book_sha256'] == cpu.sha(design.book(name.removesuffix('_plain')).astype('u1'))
    # Compute the cache spans independently from the expanded network.
    e = np.frombuffer(dense, 'i1', lm.V*48, 8+lm.V).reshape(lm.V,48).astype(np.int32)
    w = np.frombuffer(dense, 'i1', lm.H*lm.C*48, cpu.START).reshape(lm.H,lm.C,48)
    factor = 4 if packet[4]<8 else 1
    assert np.all(w[:,-4:] % factor == 0)
    contributions = (w[:,-4:].astype(np.int32)//factor) @ e.T
    low, high = contributions.min(2), contributions.max(2)
    row.update(cache_min=int(low.min()), cache_max=int(high.max()),
               max_span=int((high-low).max()),
               centered_columns=int(np.count_nonzero((low < -32768) | (high > 32767))))
    assert row['max_span'] <= 65535
    plans = [cpu.Runner(lib, i, data) for i,data in enumerate((dense,packet,archive,dense))]
    for plan in plans:
        assert cpu.sha(plan.scores(tokens)) == row['logits_sha256'], (name,seed,plan.path)
    generated = np.empty((cpu.PROMPTS,cpu.STEPS), dtype='u1')
    for key in (0,75):
        outputs = []
        for plan in plans:
            plan.generate(prompts, generated, key)
            outputs.append(cpu.sha(generated))
        assert len(set(outputs)) == 1, (name,seed,key)
    # Compare in-memory installation from packet and archive on the same fit.
    direct = cpu.Runner(lib, 2, packet)
    loads = cpu.paired(random.Random(seed), [direct,plans[2]], lambda plan:plan.load(), repeats=21)
    row.update(packet_setup_ns=float(np.median(loads[:,0])), archive_setup_ns=float(np.median(loads[:,1])))
    return row, plans[2]


def verify(corpus, directory):
    checked = 0
    rng = random.Random(127)
    trials = {}
    rows = []
    with tempfile.TemporaryDirectory() as work:
        lib = cpu.build(Path(work)/'deploy.dylib')
        check_tables(lib, directory, Path(work))
        for split in ('suffix','prefix'):
            _, _, tokens = samples(corpus, split)
            prompts = np.stack([tokens[i:i+lm.C] for i in
                                np.linspace(0,len(tokens)-lm.C,cpu.PROMPTS,dtype=int)])
            for seed in SPLITS[split]:
                plans = {}
                for name in design.FINAL:
                    row, runner = check_model(lib, directory, name, seed, split, tokens, prompts)
                    checked += row['checked']
                    rows.append(row)
                    if name in TIMED:
                        plans[name] = runner
                # A shuffled order and its reverse per trial. Each model gets the
                # same contexts and sampler seed, with archive setup excluded.
                out = np.empty((cpu.PROMPTS,cpu.STEPS), dtype='u1')
                times = cpu.paired(rng, [plans[n] for n in TIMED],
                                   lambda m: m.generate(prompts,out,75), out.size)
                trials[str(seed)] = times.tolist()
                print(split, seed, len(plans), 'timed, checked', checked, flush=True)
    assert len({r['sha256'] for r in rows}) == len(rows) == 8*len(design.FINAL)
    report = dict(cpu=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
                  corpus_sha256=lm.SHA, scores=checked, models=len(rows),
                  paths=cpu.NAMES, fast_plan_bytes=lib.plan_size(2), sampled_order=TIMED,
                  ns_per_character=trials,
                  prompts=cpu.PROMPTS, length=cpu.STEPS, seed=75, trials=cpu.REPS)
    (directory/'native.json').write_text(json.dumps(report,indent=2)+'\n')
    (directory/'training.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, default=lm.SOURCE)
    parser.add_argument('--directory', type=Path, default=OUT)
    args = parser.parse_args()
    verify(args.corpus, args.directory)
