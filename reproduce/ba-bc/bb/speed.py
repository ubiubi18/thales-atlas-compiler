"""Matched MLX comparisons using the AX adjacent-pair kernels on the M1 Max."""
from statistics import median, geometric_mean
import mlx.core as mx
from common import panel, write
from evaluate import load_model, selected, CONTROLS
from specialize import specialize, validate
from metal import generate, STEPS

def main():
    best = selected()
    devices = ('plain','atlas_guided',best)+tuple(n+'-'+best for n in CONTROLS)
    prompts = panel('bench')
    models,checks = {},[]
    for name in devices:
        models[name] = m = load_model(name)
        if name.startswith('plain'):
            continue
        rotations,aux = specialize(m)
        ref = load_model(name)
        for row in validate(ref,m,prompts[:3]):
            checks.append(dict(method=name,rotated_maps=rotations,frame_bytes=aux,**row))
        del ref
    write('metal-check.csv',checks)
    if any(r['unequal'] for r in checks):
        raise ValueError('specialization changed logits')
    rows = []
    order = [0,1,5,2,4,3]
    for i,img in enumerate(prompts):
        x = mx.array(img[None,:])
        mx.eval(x)
        seq = order if i<=12 else order[::-1]
        for j,k in enumerate(seq):
            name = devices[(k+max(i-1,0))%6]
            first,decode = generate(models[name],x)
            rows.append(dict(window=i,order=j,method=name,prompt=x.size,generated=STEPS,
                         first_ms=first,decode_ms=decode,total_ms=first+decode))
    write('metal-trials.csv',rows)
    def col(k,f):
        return [r[f] for r in rows if r['window'] and r['method']==k]
    summary = []
    for k in devices:
        if sorted(col(k,'order'))!=sorted(list(range(6))*4):
            raise ValueError('unbalanced trials')
        decode = col(k,'decode_ms')
        entry = dict(method=k,trials=len(decode),median_first_ms=median(col(k,'first_ms')),
                 median_decode_tps=median(1000*(STEPS-1)/v for v in decode),
                 median_total_ms=median(col(k,'total_ms')))
        for other in ('plain','atlas_guided'):
            ratios = [a/b for a,b in zip(col(other,'decode_ms'),decode,strict=True)]
            entry['vs_'+other] = geometric_mean(ratios)
            entry['wins_'+other] = sum(r>1 for r in ratios)
        summary.append(entry)
    write('metal-summary.csv',summary)

if __name__ == '__main__':
    main()
