"""Fit and export AS01 checkpoints from the existing AN dense models. CPU only."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import math
import torch
from torch.nn import functional as F
import as_model as atlas
from an_model import SEEDS, CTX, unpack_model
from an_train import MODELS, RAW, BATCH, corpus, score, store

WORK = Path('private/as')
STEPS = 1536
TRAINING = Path(__file__).resolve().parents[1]/'results/m1/an-training.csv'


def original(seed):
    payload = (MODELS/f'{seed}-dense.atn').read_bytes()
    with TRAINING.open() as f:
        recorded = [r['sha256'] for r in csv.DictReader(f)
                    if int(r['seed'])==seed and r['mode']=='dense' and r['step']=='4096']
    assert recorded==[sha256(payload).hexdigest()]
    return payload


def verify(net,mode):
    payload = atlas.encode(net,mode)
    decoded = atlas.decode(payload)
    for old,new in zip(atlas.common(net),atlas.common(decoded),strict=True):
        assert torch.equal(atlas.half(old),new)
    for (_,_,old),(_,_,new) in zip(atlas.maps(net),atlas.maps(decoded),strict=True):
        assert torch.equal(old.weight(),new.weight()) and torch.isfinite(new.weight()).all()
    return payload,decoded


def schedule(seed,train):
    rng = torch.Generator().manual_seed(seed+61000)
    starts = torch.randint(len(train)-CTX,(STEPS,BATCH),generator=rng)
    # First 8192 training positions, never validation or test.
    calibration = train[starts[:8].reshape(-1,1)+torch.arange(CTX)]
    return starts, calibration


def optimize(net, teacher, train, starts, report):
    """Same optimizer, windows, distillation and reporting schedule for AS and AS2."""
    net.train()
    params, other = [],[]
    for key,p in net.named_parameters():
        (other if key.endswith(('log_scale','theta','table')) else params).append(p)
    opt = torch.optim.AdamW([dict(params=params,weight_decay=.01),dict(params=other,weight_decay=0.)],
                             lr=.001,betas=(.9,.98),foreach=True)
    report(0)
    offsets = torch.arange(CTX+1)
    for t in range(STEPS):
        factor = min((t+1)/96,1)*(.05+.95*(1+math.cos(math.pi*t/STEPS))*.5)
        for group,rate in zip(opt.param_groups,(.001,.004),strict=True):
            group['lr'] = factor*rate
        z = train[starts[t,:,None]+offsets]
        x = z[:,:-1]
        with torch.no_grad():
            targets = teacher(x).flatten(0,1).softmax(-1)
        opt.zero_grad(set_to_none=True)
        pred = net(x).flatten(0,1)
        logp = F.log_softmax(pred,dim=-1)
        loss = .5*F.nll_loss(logp,z[:,1:].flatten()) - .5*(targets*logp).sum(1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (t+1)%512==0:
            binary = report(t+1)
    return binary


def fit(seed,mode,train,valid,payload,teacher,starts,covariance):
    name = f'{seed}-{mode}'
    output, record = WORK/(name+'.as01'), WORK/(name+'.csv')
    order = sha256(starts.numpy().tobytes()).hexdigest()
    if record.exists():
        with record.open() as f:
            saved = list(csv.DictReader(f))
        assert saved[-1]['sha256']==sha256(output.read_bytes()).hexdigest()
        assert saved[-1]['order_sha256']==order and int(saved[-1]['step'])==STEPS
        return saved
    torch.manual_seed(seed)
    begin = perf_counter()
    net = atlas.convert(unpack_model(payload),mode,covariance)
    records = []
    def report(step):
        binary, model = verify(net,mode)
        result = score(model,valid[:65537])
        records.append(dict(seed=seed,mode=mode,step=step,bytes=len(binary),order_sha256=order,
                            parent_sha256=sha256(payload).hexdigest(),sha256=sha256(binary).hexdigest(),
                            validation_bpb=result['bpb'],validation_hits=result['hits'],
                            seconds=perf_counter()-begin))
        return binary
    binary = optimize(net,teacher,train,starts,report)
    output.write_bytes(binary)
    if mode in atlas.MODES[4:]:
        usage = []
        for i,(_,_,mod) in enumerate(atlas.maps(net)):
            a,b = mod.frame.T
            usage.append(dict(seed=seed,mode=mode,matrix=i,tiles=len(a),lanes=mod.index.numel(),
                              distinct_frames=(a*8+b).unique().numel(),
                              outside_fixed_pairs=int((b-a!=4).sum()),refitted_lanes=mod.changed,
                              mean_abs_dot=float((mod.axes()[a]*mod.axes()[b]).sum(1).abs().mean().detach())))
        store(WORK/(name+'-usage.csv'),usage)
    store(record,records)
    print(name,len(binary),round(records[0]['validation_bpb'],5),'->',
          round(records[-1]['validation_bpb'],5),round(records[-1]['seconds'],1),'s',flush=True)
    return records


def check(seed, payload, teacher, covariance, calibration):
    for mode in atlas.MODES:
        net = atlas.convert(unpack_model(payload),mode,covariance)
        x = calibration[:2]
        out = net(x)
        assert torch.isfinite(out).all()
        out.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        binary,decoded = verify(net,mode)
        y = x.clone()
        y[:,32:] = (y[:,32:]+1)%256
        with torch.no_grad():
            assert torch.equal(decoded(x)[:,:32],decoded(y)[:,:32])
            if mode=='dense':
                assert torch.equal(out,teacher(x))
        print(mode,len(binary),'bytes, exact parameter recovery, finite gradients and causal output')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['check','train'])
    options = parser.parse_args()
    WORK.mkdir(exist_ok=True,parents=True)
    train = corpus('train')
    valid = corpus('validation')
    records,usage = [],[]
    for i,seed in enumerate(SEEDS):
        payload = original(seed)
        teacher = unpack_model(payload)
        starts,calibration = schedule(seed,train)
        covariance = atlas.moments(teacher,calibration)
        if options.action=='check':
            check(seed,payload,teacher,covariance,calibration)
            return
        for mode in atlas.MODES[i:]+atlas.MODES[:i]:
            records.extend(fit(seed,mode,train,valid,payload,teacher,starts,covariance))
        for mode in atlas.MODES[4:]:
            with (WORK/f'{seed}-{mode}-usage.csv').open() as f:
                usage.extend(csv.DictReader(f))
    store(RAW/'as-training.csv',records)
    store(RAW/'as-usage.csv',usage)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('use ordinary Python')
    main()
