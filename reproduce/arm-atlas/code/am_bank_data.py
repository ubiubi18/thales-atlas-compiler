"""Whole linear-layer replay for the resident-weight engines. Keep vectors private."""
import argparse
import json
import torch
from am_data import input_codes, load_layers, evaluator, make_case
from am_spec import BANKS, FRACTION, LANES, VECTORS, gain_fraction
from an_model import SEEDS
from an_train import RAW, corpus, score, store


def source(name):
    return 'dense4' if name == 'dense4_pack' else name


def gain(name, scales):
    packed = (scales*(1 << gain_fraction(name))).round()
    if packed.min() < 1 or packed.max() > 65535:
        raise ValueError('Weight scale is outside the chosen fixed-point format')
    if name == 'dense4_pack':
        assert torch.equal(scales, packed/(1 << gain_fraction(name)))
    return packed.int()


def fixed(name, codes, scales, picks):
    calculate, _ = evaluator(source(name), codes, scales, picks)
    # Exact integer subtotal and integer gain product stay below 2**53.
    factors = gain(name, scales).double()

    def subtotal(q):
        y = calculate(q).double()*factors
        return y.sum(-1) if name == 'dense4_pack' else y

    def forward(x):
        q, xs = input_codes(x)
        shift = gain_fraction(name)+FRACTION.get(name, 0)
        return subtotal(q).float()*(2.**-shift)*xs
    return subtotal, forward


def payload(name, params):
    """One word per pair of input positions and 16 output rows, in execution order."""
    weights, gains = [], []
    for _, codes, scale, ids in params:
        factors = gain(name, scale)
        for start in range(0, len(codes), LANES):
            rows = slice(start, start+LANES)
            cs = codes[rows].int()
            n = cs.shape[-1] if ids is not None else cs.shape[-1]//2
            steps = []
            for i in range(n):
                if ids is None:
                    code = cs[:, 2*i:2*i+2].flatten().tolist()
                    directions = None
                else:
                    code = cs[:, i].tolist()
                    directions = ids[rows, i].tolist()
                steps.append((0, 0, code, directions))
            weights.extend(p[2] for p in make_case(source(name), steps, False)['pairs'])
            s = factors[rows].reshape(LANES, -1).T.flatten().tolist()
            gains.extend(a | (b << 16) for a,b in zip(s[::2], s[1::2]))
    assert len(weights) == 2048 and len(gains) == (2048 if name == 'dense4_pack' else 448)
    return weights, gains


@torch.no_grad()
def vectors():
    VECTORS.mkdir(exist_ok=True, parents=True)
    words = corpus('test')[:64].reshape(1, 64)
    for name in BANKS:
        # All eight linear maps. Replay the individual captured inputs independently.
        net, params = load_layers(SEEDS[0], source(name))
        activations = []
        for mat, *_ in params:
            mat.register_forward_pre_hook(lambda module, args: activations.append(args[0]))
        net(words)
        weights, gains = payload(name, params)
        trials = []
        for token in (0, 17, 63):
            inputs, outputs = [], []
            for x, (mat, codes, scale, ids) in zip(activations, params):
                q = input_codes(x[0, token])[0]
                subtotal, _ = fixed(name, codes, scale, ids)
                outputs.extend(subtotal(q).long().tolist())
                v = q.int().tolist()
                pairs = [(a & 255) | ((b & 255) << 8) for a,b in zip(v[::2], v[1::2])]
                inputs.extend(pairs*(codes.shape[0]//LANES))
            assert len(inputs) == 2048 and len(outputs) == 896
            trials.append(dict(inputs=inputs, outputs=outputs))
        data = dict(weights=weights, gains=gains, trials=trials)
        (VECTORS/('bank_'+name+'.json')).write_text(json.dumps(data, separators=(',', ':')))
        print(name, len(weights), len(gains), 'words', flush=True)


@torch.no_grad()
def quality():
    rows = []
    test = corpus('test')
    for seed in SEEDS:
        for name in BANKS:
            net, params = load_layers(seed, source(name))
            levels = []
            for mat, codes, scales, ids in params:
                mat.forward = fixed(name, codes, scales, ids)[1]
                levels += gain(name, scales).flatten().tolist()
            record = score(net, test)
            rows.append(dict(mode=name, seed=seed, gain_fraction=gain_fraction(name),
                             lowest_gain=min(levels), highest_gain=max(levels), **record))
            print(name, seed, round(record['bpb'], 7), flush=True)
    store(RAW/'am-bank-quality.csv', rows)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions are required')
    arg = argparse.ArgumentParser()
    arg.add_argument('action', choices=('vectors', 'quality'))
    if arg.parse_args().action == 'vectors':
        vectors()
    else:
        quality()
