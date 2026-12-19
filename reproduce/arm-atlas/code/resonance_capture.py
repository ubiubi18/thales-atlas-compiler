"""Capture the eight integer return vectors on disjoint WikiText windows, before CPU gains."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch

from am_bank_data import fixed, gain
from am_data import evaluator, input_codes, load_layers
from am_spec import FRACTION, accumulation_width, gain_fraction
from an_model import SEEDS
from an_train import RAW, corpus, store
from board_data import MAPS

PRIVATE = Path('private/resonance')
MODES = ('thales17', 'even17', 'dense8')


def digest(data):
    return hashlib.sha256(data.tobytes()).hexdigest()


def capture_function(layer, mode, collected):
    _, codes, scale, directions = layer
    compute, _ = evaluator(mode, codes, scale, directions)
    gains = gain(mode, scale).double()
    shift = gain_fraction(mode) + FRACTION.get(mode, 0)
    bound = 1 << (accumulation_width(mode) - 1)

    def forward(x):
        inputs, xs = input_codes(x)
        raw = compute(inputs).double()
        integers = raw.to(torch.int32)
        assert torch.equal(integers.double(), raw)
        assert int(integers.min()) >= -bound and int(integers.max()) < bound
        collected.append(integers)
        return (raw * gains).float() * (2.**-shift) * xs
    return forward


@torch.no_grad()
def capture(mode, seed, windows):
    net, layers = load_layers(seed, mode)
    for layer in layers:
        layer[0].forward = fixed(mode, *layer[1:])[1]
    first_split = next(iter(windows))
    reference = net(windows[first_split][:8])
    collected = []
    for layer in layers:
        layer[0].forward = capture_function(layer, mode, collected)
    for split, inputs in windows.items():
        batches = []
        for batch in inputs.split(8):
            collected.clear()
            logits = net(batch)
            if not batches and split == first_split:
                assert torch.equal(logits, reference)
            assert [v.shape[-1] for v in collected] == [n for _, n in MAPS]
            batches.append(torch.cat(collected, dim=-1))
        yield split, torch.cat(batches).numpy().astype('<i4', copy=False)


def spectra(values, split, seed, mode):
    offset = 0
    for i, (_, rows) in enumerate(MAPS):
        x = values[:, :, offset:offset+rows].astype(np.float64)
        offset += rows
        x -= x.mean(axis=1, keepdims=True)
        power = np.square(np.abs(np.fft.rfft(x, axis=1))).sum(axis=(0, 2))[1:]
        power[:-1] *= 2  # Positive frequencies represent both halves except Nyquist.
        power /= power.sum()
        yield dict(mode=mode, seed=seed, split=split, matrix=i,
                   **{f'bin{k+1}': f'{v:.10f}' for k, v in enumerate(power)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--followup', action='store_true', help='use a second, disjoint test sample')
    followup = parser.parse_args().followup
    PRIVATE.mkdir(parents=True, exist_ok=True)
    windows = {}
    for split, count, key in [('validation', 64, 5721), ('test', 128, 5722)]:
        chunks = corpus(split).unfold(0, 64, 64)
        rows = np.random.default_rng(key).choice(len(chunks), count, replace=False)
        windows[split] = chunks[torch.from_numpy(rows)]
    if followup:
        # Exclude every original test block. Keep the same trained models and validation data.
        remaining = np.setdiff1d(np.arange(len(chunks)), rows)
        selected = np.random.default_rng(6722).choice(remaining, 128, replace=False)
        assert not np.intersect1d(rows, selected).size
        windows = {'replication': chunks[torch.from_numpy(selected)]}
    rng = np.random.default_rng(6723 if followup else 5723)
    orders = np.stack([rng.permutation(64) for _ in range(128)])
    manifest, energy = [], []
    for mode in MODES:
        for seed in SEEDS:
            for split, values in capture(mode, seed, windows):
                tests = [(split, values)]
                if split != 'validation':
                    tests.append(('permuted' if followup else 'shuffled',
                                  values[np.arange(len(values))[:, None], orders]))
                if followup:
                    file = PRIVATE/f'{mode}-{seed}-validation.i32'
                    mean = np.fromfile(file, dtype='<i4').reshape(64, 64, 896).mean(axis=0)
                    energy.extend(spectra(values-mean, 'position_adjusted', seed, mode))
                for label, x in tests:
                    assert x.shape == (len(windows[split]), 64, 896)
                    file = PRIVATE/f'{mode}-{seed}-{label}.i32'
                    with file.open('xb') as f:
                        x.tofile(f)
                    manifest.append(dict(mode=mode, seed=seed, split=label, windows=len(x),
                                         positions=len(x)*64, integers=x.size, width=accumulation_width(mode),
                                         source_windows_sha256=digest(windows[split].numpy().astype('u1')),
                                         integer_sha256=digest(x)))
                    energy.extend(spectra(x, label, seed, mode))
            print(mode, seed, 'captured', flush=True)
    name = 'resonance-followup' if followup else 'resonance'
    store(RAW/f'{name}-inputs.csv', manifest)
    store(RAW/f'{name}-energy.csv', energy)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Use ordinary Python with assertions enabled')
    main()
