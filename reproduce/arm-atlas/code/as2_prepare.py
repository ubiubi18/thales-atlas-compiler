"""Prepare private AS2 fixtures after training and validation selection."""
import argparse
import csv
from hashlib import sha256
import math
from pathlib import Path
import torch
from torch.nn import functional as F
import as_model
import as2_model
from an_model import CTX, SEEDS, encode, floats
from an_train import RAW, corpus, store
from as_train import STEPS
from as2_train import CONTROL, WORK, ranking


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


@torch.no_grad()
def prepare(test):
    training = read(RAW/'as2-training.csv')
    choice = read(RAW/'as2-choice.csv')
    assert choice==[{k:str(v) for k,v in row.items()} for row in ranking(training)]
    rows = training+read(CONTROL)
    expected = {(int(r['seed']),r['mode']):r['sha256'] for r in rows if int(r['step'])==STEPS}
    probes = corpus('validation')[:2048].contiguous()
    (WORK/'validation.bin').write_bytes(probes.byte().numpy().tobytes())
    if test:
        source = corpus('test')
        windows = source.unfold(0,CTX+1,CTX)
        n = len(windows)*CTX
        assert n==1291968
        (WORK/'test.bin').write_bytes(source[:n+1].byte().numpy().tobytes())
    records = []
    for seed in SEEDS:
        for mode in ('q3',*as2_model.MODES):
            stem = WORK/f'{seed}-{mode}'
            if mode=='q3':
                data = (Path('private/as')/f'{seed}-q3.as01').read_bytes()
                decoder = as_model
            else:
                data = stem.with_suffix('.as02').read_bytes()
                decoder = as2_model
            assert sha256(data).hexdigest()==expected[seed,mode] and len(data)==as2_model.SIZE
            model = decoder.decode(data)
            if not test:
                if mode=='q3':
                    stem.with_suffix('.as01').write_bytes(data)
                stem.with_suffix('.atn').write_bytes(encode(model)[0])
                stem.with_suffix('.logits').write_bytes(floats(model(probes[:256].reshape(-1,CTX))))
                continue
            hits = 0
            loss = 0.
            for z in windows.split(64):
                logits = model(z[:,:-1]).flatten(0,1)
                target = z[:,1:].flatten()
                ce = F.cross_entropy(logits,target,reduction='none')
                assert torch.isfinite(ce).all()
                loss += ce.double().sum().item()
                hits += int((logits.argmax(-1)==target).sum())
            records.append(dict(seed=seed,mode=mode,bytes=len(data),positions=n,
                                bpb=loss/n/math.log(2),hits=hits,accuracy=hits/n))
        print('AS2',seed,'test scores' if test else 'validation fixtures',flush=True)
    if test:
        store(RAW/'as2-test.csv',records)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('use ordinary Python')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','test'])
    prepare(parser.parse_args().action=='test')
