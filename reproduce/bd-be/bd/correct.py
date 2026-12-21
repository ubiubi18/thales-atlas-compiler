"""Transfer BB's locked three-sweep corrections to the two larger checkpoints."""
import argparse
import time
import numpy as np
import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from common import EMBED, V, panel, write
from build import prepare
from panels import private_panel
from rounding import unpack, pack, affine, refine, loss
from seed import capture
from shapes import Source, Writer, Packed, L, PROJ, NORMS, FINAL, prefix, D, schema

TILE = 2048


def reround(q0, scale, bias, ref, fit, probe, penalty):
    # The BB NEON routine visits channels in order. Only output rows are tiled.
    fixed = np.empty((q0.shape[1], q0.shape[0]//8), np.uint32)
    totals = np.zeros(7)
    for first in range(0, q0.shape[1], TILE):
        sl = slice(first, first+TILE)
        q, s, b, w = [np.ascontiguousarray(a[:,sl]) for a in (q0, scale, bias, ref)]
        for updated in refine(q, s, b, w, fit, 0, penalty, 3):
            pass
        fixed[sl] = pack(updated)
        before, after = [affine(c,s,b)-w for c in (q,updated)]
        totals += [np.count_nonzero(updated!=q), *loss(probe,before), *loss(probe,after),
                   np.sum(before*before,dtype=np.float64), np.sum(after*after,dtype=np.float64)]
    return fixed, totals


def record(source, key, penalty, count, totals):
    return dict(source=source, matrix=key, penalty=penalty, codes=count, changed=int(totals[0]),
                initial=totals[1], initial_diagonal=totals[2], probe=totals[3],
                probe_diagonal=totals[4], input_initial=totals[5], input_updated=totals[6])


def correct_linear(a, b, key, w, x, ncal):
    data = a.linear(key)
    parts = prepare(data, key, np.asarray(w,dtype='f'), x, ncal)
    fixed, totals = reround(*parts, .25)
    for name, value in data.items():
        b.put(name, fixed if name == key+'.weight' else value)
    return record(a.path.stem, key, .25, w.size, totals)


def correct_vocab(a, src, hidden, nfit):
    h = np.asarray(hidden.reshape(-1,D), dtype='f')
    fit, probe = [(z.T@z)/len(z) for z in (h[:nfit],h[nfit:])]
    words, scale, bias = [a.read(EMBED+'.'+k) for k in ('weight','scales','biases')]
    initial = src.read(EMBED+'.weight')
    fixed = np.empty_like(words)
    metrics = np.zeros(7)
    for i in range(0, V, TILE):
        sl = slice(i,i+TILE)
        s,b = [np.ascontiguousarray(v[sl].T,dtype='f') for v in (scale,bias)]
        w = np.ascontiguousarray(np.asarray(initial[sl],dtype='f').T)
        fixed[sl], changes = reround(unpack(words[sl]),s,b,w,fit,probe,2.)
        metrics += changes
    return fixed, record(a.path.stem, EMBED, 2., V*D, metrics)


def identity(base, other, allowed):
    if base.items != other.items or base.path.stat().st_size != other.path.stat().st_size:
        raise ValueError('layout or size changed')
    count = 0
    for key in base.items:
        if key in allowed:
            continue
        if not np.array_equal(base.read(key), other.read(key)):
            raise ValueError(key)
        count += 1
    return count


def main(grid):
    start = time.monotonic()
    label = {'atlas':'', 'even':'even_', 'plain':'plain-'}[grid]
    src = Source()
    a = Packed('plain' if grid=='plain' else grid+'_guided')
    b = Writer(label+'ridge3')
    for key in ('weight','scales','biases'):
        b.put(EMBED+'.'+key, a.read(EMBED+'.'+key))
    cal = np.vstack((panel('cal'),private_panel('extra')))
    tokens = np.vstack((cal,private_panel('probe')))
    x = src.read(EMBED+'.weight')[mx.array(tokens)]
    mx.eval(x)
    mask = create_attention_mask(x,None)
    logs = []
    for i in range(L):
        layer = src.layer(i)
        x,maps = capture(layer,x,mask)
        for k in NORMS:
            key = prefix(i)+k+'.weight'
            b.put(key, a.read(key))
        for key in PROJ:
            logs.append(correct_linear(a, b, prefix(i)+key, *maps[key], len(cal)))
        del layer, maps
        print(grid, i+1, round(time.monotonic()-start,1), flush=True)
    b.put(FINAL, a.read(FINAL))
    body = b.finish()
    base = Packed(b.name)
    allowed = {prefix(i)+key+'.weight' for i in range(L) for key in PROJ}
    body['preserved'] = identity(a,base,allowed)
    if grid == 'atlas':
        normed = mx.fast.rms_norm(x, src.read(FINAL), eps=1.e-6)
        fixed, row = correct_vocab(a,src,normed,cal.size)
        logs.append(row)
        np.save('vocab.npy',fixed)
    else:
        # Keep identical vocabulary codes across all three controls.
        fixed = np.load('vocab.npy',allow_pickle=False)
        atlas = Packed('atlas_guided')
        for part in ('weight','scales','biases'):
            if not np.array_equal(a.read(EMBED+'.'+part),atlas.read(EMBED+'.'+part)):
                raise ValueError('different vocabulary grids')
    writer = Writer(label+'tied')
    for k, _, _ in schema(grid!='plain'):
        writer.put(k, fixed if k==EMBED+'.weight' else base.read(k))
    tied = writer.finish(index=grid=='atlas')
    tied['preserved'] = identity(base,Packed(writer.name),{EMBED+'.weight'})
    write(grid+'-matrices.csv',logs)
    write(grid+'-corrected.csv',[body,tied])
    if grid=='atlas':
        write('tied-choice.csv',[dict(base=b.name,choice='every-2.0',
              file_bytes=tied['file_bytes'],sha256=tied['sha256'])])
    print('finished',grid,round(time.monotonic()-start,1), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grid',choices=['atlas','even','plain'])
    main(parser.parse_args().grid)
