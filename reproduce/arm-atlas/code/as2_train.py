"""Train the fixed-budget AS02 candidates. The test corpus is never opened here."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from statistics import mean
from time import perf_counter
import torch
import as2_model as atlas
from as_model import common, half, maps, moments
from as_train import original, optimize, schedule, STEPS
from an_model import SEEDS, unpack_model
from an_train import RAW, corpus, score, store

WORK = Path('private/as2')
CONTROL = Path(__file__).resolve().parents[1]/'results/m1/as-training.csv'


@torch.no_grad()
def verify(net,mode):
    payload = atlas.encode(net,mode)
    model = atlas.decode(payload)
    for i,(old,new) in enumerate(zip(common(net),common(model),strict=True)):
        if mode!='atlas3' and i<2:
            bits = 12+i
            scale,q = atlas.quant_rows(old,bits)
            value = (q-((1<<(bits-1))-1))*scale
        else:
            value = old if mode=='plain4' else half(old)
        assert torch.equal(value,new)
    for (_,_,old),(_,_,new) in zip(maps(net),maps(model),strict=True):
        assert torch.equal(old.weight(),new.weight())
    return payload,model


def fit(seed,mode,train,valid,payload,teacher,starts,covariance,control):
    name = f'{seed}-{mode}'
    output, record = WORK/(name+'.as02'), WORK/(name+'.csv')
    order = sha256(starts.numpy().tobytes()).hexdigest()
    parent = sha256(payload).hexdigest()
    assert order==control['order_sha256'] and parent==control['parent_sha256']
    if record.exists():
        with record.open() as f:
            saved = list(csv.DictReader(f))
        assert saved[-1]['sha256']==sha256(output.read_bytes()).hexdigest()
        assert saved[-1]['order_sha256']==order and int(saved[-1]['step'])==STEPS
        assert saved[-1]['parent_sha256']==parent and saved[-1]['mode']==mode
        return saved
    torch.manual_seed(seed)
    begin = perf_counter()
    net = atlas.convert(unpack_model(payload),mode,covariance)
    records = []

    def report(step):
        binary, model = verify(net,mode)
        result = score(model,valid[:65537])
        records.append(dict(seed=seed,mode=mode,step=step,bytes=len(binary),order_sha256=order,
                            parent_sha256=parent,sha256=sha256(binary).hexdigest(),
                            validation_bpb=result['bpb'],validation_hits=result['hits'],
                            seconds=perf_counter()-begin))
        return binary

    binary = optimize(net,teacher,train,starts,report)
    output.write_bytes(binary)
    store(record,records)
    print(name,len(binary),round(records[0]['validation_bpb'],5),'->',
          round(records[-1]['validation_bpb'],5),round(records[-1]['seconds'],1),'s',flush=True)
    return records


def ranking(records):
    # Compare both geometric methods on validation only. Keep the conventional
    # four-bit control independent of the choice and report all methods.
    candidates = []
    for mode in atlas.MODES:
        group = [r for r in records if r['mode']==mode and int(r['step'])==STEPS]
        assert sorted(int(r['seed']) for r in group)==list(SEEDS)
        candidates.append(dict(mode=mode,validation_bpb=mean(float(r['validation_bpb']) for r in group),
                               validation_hits=sum(int(r['validation_hits']) for r in group)))
    best = min((r for r in candidates if r['mode']!='plain4'),key=lambda r:r['validation_bpb'])
    for row in candidates:
        row['selected'] = int(row is best)
    return candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['check','train'])
    options = parser.parse_args()
    WORK.mkdir(exist_ok=True,parents=True)
    train = corpus('train')
    valid = corpus('validation')
    with CONTROL.open() as f:
        control = {int(r['seed']):r for r in csv.DictReader(f) if r['mode']=='q3' and int(r['step'])==STEPS}
    records = []
    for i,seed in enumerate(SEEDS):
        payload = original(seed)
        teacher = unpack_model(payload)
        starts,calibration = schedule(seed,train)
        covariance = moments(teacher,calibration)
        k = i%len(atlas.MODES)
        for mode in atlas.MODES[k:]+atlas.MODES[:k]:
            if options.action=='check':
                net = atlas.convert(unpack_model(payload),mode,covariance)
                x = calibration[:2]
                net(x).square().mean().backward()
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
                binary,model = verify(net,mode)
                y = x.clone()
                y[:,32:] = (y[:,32:]+1)%256
                with torch.no_grad():
                    assert torch.equal(model(x)[:,:32],model(y)[:,:32])
                print(mode,len(binary),'bytes, exact parameter recovery, finite gradients and causal output')
            else:
                records.extend(fit(seed,mode,train,valid,payload,teacher,starts,covariance,control[seed]))
        if options.action=='check':
            return
    store(RAW/'as2-training.csv',records)
    store(RAW/'as2-choice.csv',ranking(records))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('use ordinary Python')
    main()
