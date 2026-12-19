"""Private RTL vectors and whole-model fixed-point reference using the AN checkpoints."""
import argparse
import io
import json
import random
import struct
import numpy as np
import torch
import torch.nn.functional as F
from an_model import SEEDS, angles, encode, unpack, unpack_model
from an_train import MODELS, RAW, corpus, score, store
from an_quant import recover
from an_group16 import transform
from am_spec import FRACTION, LANES, LENGTH, VARIANTS, VECTORS


def input_codes(x):
    scale = x.abs().amax(-1, keepdim=True).clamp_min(1e-8)/127
    return (x/scale).round().clamp(-127, 127), scale


def load_layers(seed, mode):
    """Read actual integer codes and scales. Cross-check against AN's decoder."""
    if mode == 'dense4':
        data = (MODELS/f'{seed}-dense.g16').read_bytes()
        net = unpack_model(transform(data, True))
    elif mode == 'dense8':
        orig = unpack_model((MODELS/f'{seed}-dense.atn').read_bytes())
        data = encode(orig, 'q8')[0]
        net = unpack_model(data)
    else:
        variant = 'even2' if mode.startswith('even') else 'thales2'
        data = (MODELS/f'{seed}-{variant}.aq').read_bytes()
        net = unpack_model(recover(data))
    stream = io.BytesIO(data)
    magic, d, h, heads, ctx, kind, layers = struct.unpack('<4s6I', stream.read(28))
    assert (magic, d, h, heads, ctx, layers) == (b'AN01', 64, 128, 4, 64, 2)
    assert kind == {'dense4': 8, 'dense8': 4}.get(mode, 7)

    def arr(count, fmt='<f4'):
        buf = stream.read(count*np.dtype(fmt).itemsize)
        return torch.from_numpy(np.frombuffer(buf, dtype=fmt).copy()).float()

    if kind == 7:
        table = arr(16).reshape(8, 2)
        assert torch.equal(table, angles(mode.startswith('even')))
    stream.read(4*d*(256+ctx+1))
    params = []
    for layer in net.blocks:
        stream.read(d*8)
        for mat in layer.matrices():
            m, n = mat.weight().shape
            ids = None
            if kind == 7:
                size = m*n//2
                frames = unpack(stream.read(size//64), 2)
                picks = unpack(stream.read(size//8), 1)
                ids = (frames.repeat_interleave(LANES)+4*picks).reshape(n//2, m).T
                scales = arr(m)
                codes = arr(size, 'i1').reshape(n//2, m).T
                decoded = ((codes*scales[:, None])[:, :, None]*table[ids]).flatten(1)
            elif kind == 8:
                scales = arr(m*n//16, '<f2').reshape(m, n//16)
                codes = (unpack(stream.read(m*n//2), 4).reshape(m, n)-7).float()
                decoded = codes*scales.repeat_interleave(16, 1)
            else:
                scales = arr(m)
                codes = arr(m*n, 'i1').reshape(m, n)
                decoded = codes*scales[:, None]
            assert torch.equal(decoded, mat.weight())
            params.append((mat, codes, scales, ids))
    assert not stream.read(1)
    return net, params


def evaluator(mode, codes, scales, ids):
    """Integer sums are exact within the significand widths. Scale the output in FP32."""
    if mode in FRACTION:
        table = (angles(mode.startswith('even'))*16384).round()
        shift = 14-FRACTION[mode]
        if shift == 0:
            # At most 64*128*128*sqrt(2)*2**14. Double handles these sums exactly.
            linear = (codes[:, :, None]*table[ids]).flatten(1).double()
        else:
            # Sparse direction selector, flattened so a BLAS dot implements the sum.
            sparse = (codes[:, :, None]*F.one_hot(ids, 8)).flatten(1)
            if FRACTION[mode]:
                sparse = sparse.double()

    def calculate(q):
        if mode == 'dense4':
            # Group dot products remain exact in FP32, then use an external FP32 scale.
            p = q.unflatten(-1, (-1, 16))
            w = codes.unflatten(-1, (-1, 16))
            return torch.einsum('...gi,ogi->...og', p, w)
        if mode == 'dense8':
            return q@codes.T
        if not shift:
            return q.double()@linear.T
        p = q.unflatten(-1, (-1, 2))@table.T
        rounded = p.sign()*((p.abs()+(1 << (shift-1)))/(1 << shift)).floor()
        return rounded.flatten(-2).to(sparse.dtype)@sparse.T

    def forward(x):
        q, xs = input_codes(x)
        total = calculate(q).float()
        if mode == 'dense4':
            return (total*scales).sum(-1)*xs
        return total*(2.**-FRACTION.get(mode, 0))*scales*xs

    return calculate, forward


def make_case(mode, pairs, trained):
    # Scalar oracle starts with independent signed codes and directions, before packing.
    axis = (angles(mode.startswith('even'))*16384).round().int().tolist()
    expected = [0]*LANES
    packed = []
    for x, y, code, ids in pairs:
        bits = 4 if mode == 'dense4' else 8
        mask = (1 << bits)-1
        word = sum((val & mask) << (j*bits) for j, val in enumerate(code))
        if mode in FRACTION:
            frame = ids[0] % 4
            assert all(d % 4 == frame for d in ids)
            word |= frame << (9*LANES)
            word |= sum((v//4) << (8*LANES+i) for i, v in enumerate(ids))
        packed.append([x, y, word])
        for i in range(LANES):
            if mode in FRACTION:
                a, b = axis[ids[i]]
                dot = a*x+b*y
                divisor = 1 << (14-FRACTION[mode])
                mag = (abs(dot)+divisor//2)//divisor
                expected[i] += code[i]*(mag if dot >= 0 else -mag)
            else:
                expected[i] += x*code[i*2]+y*code[i*2+1]
    return dict(pairs=packed, expected=expected, trained=trained)


@torch.no_grad()
def vectors():
    VECTORS.mkdir(exist_ok=True, parents=True)
    words = corpus('test')[:64].reshape(1, 64)
    for mode in VARIANTS:
        cases = []
        for seed in SEEDS:
            net, params = load_layers(seed, mode)
            activations = []
            for mat, *_ in params:
                mat.register_forward_pre_hook(lambda module, args: activations.append(args[0]))
            net(words)
            assert len(activations) == 8
            for j, (mat, weights, scales, picks) in enumerate(params):
                q = input_codes(activations[j][0, (seed+7*j) % 64])[0]
                calculate, _ = evaluator(mode, weights, scales, picks)
                oracle = calculate(q)
                row = ((seed+j) % (weights.shape[0]//LANES))*LANES
                rows = slice(row, row+LANES)
                group = (seed+j) % (q.numel()//16) if mode == 'dense4' else 0
                start = group*8
                n = 8 if mode == 'dense4' else q.numel()//2
                pairs = []
                for i in range(start, start+n):
                    x, y = q[2*i:2*i+2].int().tolist()
                    if picks is None:
                        code = weights[rows, 2*i:2*i+2].flatten().int().tolist()
                        ids = None
                    else:
                        code = weights[rows, i].int().tolist()
                        ids = picks[rows, i].tolist()
                    pairs.append((x, y, code, ids))
                case = make_case(mode, pairs, True)
                check = oracle[rows, group] if mode == 'dense4' else oracle[rows]
                assert check.tolist() == case['expected']
                cases.append(case)
        # Worst-case long sums, consecutive one-pair frames, and unrelated random frames.
        size = LENGTH.get(mode, 64)
        directional = mode in FRACTION
        count = LANES if directional else 2*LANES
        bound = 8 if mode == 'dense4' else 128
        rng = random.Random(72)
        for k in range(16):
            sx, sy = (127 if k&1 else -128), (127 if k&2 else -128)
            code = [(-bound if i%4 < 2 else bound-1) for i in range(count)]
            ids = [(k//4)+4*(i%2) for i in range(LANES)]
            cases.append(make_case(mode, [(sx, sy, code, ids)]*size, False))
        for k in range(40):
            pairs = []
            for _ in range(1 if k < 8 else rng.randint(1, size)):
                x, y = rng.randrange(-128, 128), rng.randrange(-128, 128)
                frame = rng.randrange(4)
                ids = [frame+4*rng.randrange(2) for i in range(LANES)]
                code = [rng.randrange(-bound, bound) for i in range(count)]
                pairs.append((x, y, code, ids))
            cases.append(make_case(mode, pairs, False))
        (VECTORS/(mode+'.json')).write_text(json.dumps(cases, separators=(',', ':')))
        print(mode, len(cases), 'frames prepared', flush=True)


@torch.no_grad()
def quality():
    rows = []
    test = corpus('test')
    for seed in SEEDS:
        for mode in VARIANTS:
            net, params = load_layers(seed, mode)
            for mat, codes, scales, ids in params:
                mat.forward = evaluator(mode, codes, scales, ids)[1]
            record = score(net, test)
            rows.append(dict(mode=mode, seed=seed, **record))
            print(mode, seed, round(record['bpb'], 7), flush=True)
    store(RAW/'am-quality.csv', rows)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions are required')
    arg = argparse.ArgumentParser()
    arg.add_argument('action', choices=('vectors', 'quality'))
    if arg.parse_args().action == 'vectors':
        vectors()
    else:
        quality()
