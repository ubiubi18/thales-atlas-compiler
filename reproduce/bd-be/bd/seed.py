"""AX group selection and sequential layer selection on each larger model."""
import argparse
import time
import mlx.core as mx
import numpy as np
from mlx_lm.models.base import create_attention_mask
from common import G, NAMES, EMBED, panel, write
from convert import quantize
from runtime import from_cache
from select_blocks import loss
from shapes import L, PROJ, NORMS, FINAL, prefix, Source, Writer, Packed, schema


def capture(block, x, mask):
    calls, ops = {}, {}
    def tap(key, op):
        def call(a):
            calls[key] = a
            return op(a)
        return call
    for key in PROJ:
        kind, leaf = key.split('.')
        module = getattr(block, kind)
        ops[key] = getattr(module, leaf)
        setattr(module, leaf, tap(key, ops[key]))
    x = block(x, mask)
    mx.eval(x, calls)
    for key, shape in PROJ.items():
        kind, leaf = key.split('.')
        setattr(getattr(block, kind), leaf, ops[key])
        if ops[key].weight.shape != shape:
            raise ValueError(key)
    return x, {key:(ops[key].weight, calls[key]) for key in PROJ}


def encode(name, w, x, outputs, rows):
    # AX scores each group independently. Bound the candidate workspace.
    tile = max(G, (4_194_304//w.shape[0]//G)*G)
    chunks = []
    for first in range(0, w.shape[1], tile):
        sl = slice(first, first+tile)
        result, diagnostics = quantize(name, w[:,sl], x[...,sl])
        chunks.append(result)
        rows.extend(dict(first_channel=first, **r) for r in diagnostics)
    for m, dest in outputs.items():
        for key in chunks[0][m]:
            dest.put(key, mx.concatenate([s[m][key] for s in chunks], axis=1))


def seed():
    start = time.monotonic()
    source = Source()
    outputs = {m:Writer(m) for m in NAMES}
    emb = source.read(EMBED+'.weight')
    x = emb[mx.array(panel('cal'))]
    mx.eval(x)
    for k, v in zip(('weight', 'scales', 'biases'), mx.quantize(emb, group_size=G, bits=4), strict=True):
        for dest in outputs.values():
            dest.put(EMBED+'.'+k, v)
    del emb, v
    mask = create_attention_mask(x, None)
    stats = []
    for i in range(L):
        layer = source.layer(i)
        x, maps = capture(layer, x, mask)
        for k in NORMS:
            key = prefix(i)+k+'.weight'
            weight = source.read(key)
            for out in outputs.values():
                out.put(key, weight)
        for key, (w, values) in maps.items():
            encode(prefix(i)+key, w, values, outputs, stats)
        del layer, maps
        print('encoded', i+1, round(time.monotonic()-start,1), flush=True)
    for out in outputs.values():
        out.put(FINAL, source.read(FINAL))
    write('selection.csv', stats)
    write('seed-models.csv', [out.finish() for out in outputs.values()])


def guide(grid):
    start = time.monotonic()
    cal = panel('cal')
    inc, alt = from_cache('scaled'), from_cache(grid)
    current = loss(inc, cal)
    history, keep = [], set()
    for i in range(L):
        prev = inc.layers[i]
        inc.layers[i] = alt.layers[i]
        trial = loss(inc, cal)
        accept = current-trial > .0001
        history.append(dict(grid=grid, block=i, scaled=current, rotation=trial,
                            chosen=grid if accept else 'scaled'))
        if accept:
            keep.add(i)
            current = trial
        else:
            inc.layers[i] = prev
        if i%7 == 6 or i+1 == L:
            print(grid, i+1, round(current,5), len(keep), round(time.monotonic()-start,1), flush=True)
    del inc, alt, prev
    mx.clear_cache()
    a, b = Packed('scaled'), Packed(grid)
    writer = Writer(grid+'_guided')
    for key, _, _ in schema(True):
        swap = key.startswith('model.layers.') and int(key.split('.')[2]) in keep
        writer.put(key, (b if swap else a).read(key))
    write(grid+'-blocks.csv', history)
    write(grid+'-model.csv', [writer.finish(index=grid=='atlas')])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['seed', 'atlas', 'even'])
    stage = parser.parse_args().stage
    if stage == 'seed':
        seed()
    else:
        guide(stage)
