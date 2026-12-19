"""Private PyTorch reference for complete Metal inference. Run after the AN experiment."""
import argparse
import csv
import hashlib
from pathlib import Path
import numpy as np
import torch
from an_model import SEEDS, unpack_model
from an_train import MODELS, RAW, STEPS, corpus, store

CASES = ((4, 64, 64), (64, 64, 64), (1, 32, 16), (32, 32, 16))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=['validation','test'])
    split = parser.parse_args().split
    directory = Path('private/ar') / split
    directory.mkdir(exist_ok=True, parents=True)
    records = Path(__file__).resolve().parents[1] / 'results/m1/an-training.csv'
    with records.open() as f:
        hashes = {(row['mode'], int(row['seed'])): row['sha256']
                  for row in csv.DictReader(f) if int(row['step']) == STEPS}
    blocks = corpus(split).unfold(0, 64, 64)
    available = np.arange(len(blocks))
    if split == 'test':
        # The development pilot used a different draw from this split.
        pilot = np.random.default_rng(71831).choice(len(blocks), 64, replace=False)
        available = np.setdiff1d(available,pilot)
    indices = np.random.default_rng(81013 if split=='validation' else 81017).choice(available,64,replace=False)
    windows = blocks[indices].clone()
    rows = []
    for mode in ('thales2', 'even2'):
        for seed in SEEDS:
            data = (MODELS / f'{seed}-{mode}.atn').read_bytes()
            signature = hashlib.sha256(data).hexdigest()
            assert signature == hashes[mode, seed]
            model = unpack_model(data)
            for batch, steps, given in CASES:
                ids = windows[:batch, :given].clone()
                while ids.shape[1] < steps:
                    new = model(ids)[:, -1].argmax(-1, keepdim=True)
                    ids = torch.cat((ids, new), dim=1)
                logits = model(ids)
                assert torch.isfinite(logits).all()
                if given < steps:
                    assert torch.equal(ids[:, given:], logits[:, given-1:-1].argmax(-1))
                # Separate prefix bytes from all reference-only values.
                prompt = ids[:, :given].T.numpy().astype('u1').tobytes()
                answer = ids.T.numpy().astype('u1').tobytes()
                scores = logits.transpose(0, 1).numpy().astype('<f4').tobytes()
                path = directory / f'{seed}-{mode}-{batch}.bin'
                path.write_bytes(prompt + answer + scores)
                rows.append(dict(split=split, mode=mode, seed=seed, batch=batch, steps=steps, given=given,
                                 model_sha256=signature, prompt_sha256=hashlib.sha256(prompt).hexdigest(),
                                 reference_sha256=hashlib.sha256(answer+scores).hexdigest()))
    store(RAW / f'ar-{split}-inputs.csv', rows)
    print('Prepared 40 private PyTorch references from 10 verified AN checkpoints.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('use ordinary Python with assertions enabled')
    main()
