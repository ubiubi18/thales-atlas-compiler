"""Evaluate the frozen AS01 files and create private inputs for the two native decoders."""
import csv
from hashlib import sha256
import math
import torch
from torch.nn import functional as F
import as_model as atlas
from as_train import WORK, STEPS, original
from an_model import SEEDS, CTX, encode, unpack_model, floats
from an_train import RAW, corpus, store


@torch.no_grad()
def evaluate():
    with (RAW/'as-training.csv').open() as f:
        checksums = {(int(r['seed']),r['mode']):r['sha256']
                     for r in csv.DictReader(f) if int(r['step'])==STEPS}
    assert len(checksums)==len(atlas.MODES)*len(SEEDS)
    test = corpus('test')
    windows = test.unfold(0,CTX+1,CTX)
    probes = windows[:4,:CTX].contiguous()
    (WORK/'inputs.bin').write_bytes(probes.byte().numpy().tobytes())
    records = []
    for seed in SEEDS:
        models = {'parent':unpack_model(original(seed))}
        for mode in atlas.MODES:
            path = WORK/f'{seed}-{mode}'
            data = path.with_suffix('.as01').read_bytes()
            assert sha256(data).hexdigest()==checksums[seed,mode]
            model = atlas.decode(data)
            # These are private independent references for the direct CPU evaluation.
            path.with_suffix('.atn').write_bytes(encode(model)[0])
            path.with_suffix('.logits').write_bytes(floats(model(probes)))
            models[mode] = model
        totals = {mode:[0.,0,0,0.] for mode in models}
        for z in windows.split(64):
            x = z[:,:-1]
            target = z[:,1:].flatten()
            ref = models['parent'](x).flatten(0,1)
            ref_top = ref.argmax(-1)
            ref_log = F.log_softmax(ref,dim=-1)
            p = ref_log.exp()
            for mode,model in models.items():
                logits = ref if mode=='parent' else model(x).flatten(0,1)
                logq = F.log_softmax(logits,dim=-1)
                guess = logits.argmax(-1)
                row = totals[mode]
                row[0] += F.nll_loss(logq,target,reduction='none').double().sum().item()
                row[1] += int((guess==target).sum())
                row[2] += int((guess==ref_top).sum())
                row[3] += (p*(ref_log-logq)).sum(-1).double().sum().item()
        n = len(windows)*CTX
        for mode,(loss,hits,matches,kl) in totals.items():
            bpb = loss/(n*math.log(2))
            assert math.isfinite(bpb) and math.isfinite(kl)
            records.append(dict(seed=seed,mode=mode,bytes=atlas.SIZES.get(mode,345372),
                                positions=n,bpb=bpb,hits=hits,accuracy=hits/n,
                                same_top1=matches,agreement=matches/n,kl_bits=kl/(n*math.log(2))))
        print('AS',seed,'scored',n,'targets for each of',len(models),'models',flush=True)
    store(RAW/'as-test.csv',records)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('use ordinary Python')
    evaluate()
