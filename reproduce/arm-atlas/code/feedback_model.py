"""Prepare private host tensors. Separately verify closed-loop RTL traces with PyTorch."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from am_bank_data import fixed, source, payload
from am_data import load_layers
from am_spec import BANKS, VECTORS
from an_model import SEEDS
from an_train import store, RAW
import json

PRIVATE = Path('private/feedback')


@torch.no_grad()
def prepare():
    PRIVATE.mkdir(exist_ok=True,parents=True)
    for mode in BANKS:
        model, layers = load_layers(SEEDS[0],source(mode))
        # Verify compatibility with AM's resident payload. No captured inputs are exported.
        original = json.loads((VECTORS/('bank_'+mode+'.json')).read_bytes())
        weights,gains = payload(mode,layers)
        assert original['weights']==weights and original['gains']==gains
        (PRIVATE/(mode+'.json')).write_text(json.dumps(dict(weights=weights,gains=gains),separators=(',',':')))
        comps = {key:getattr(model,key).numpy() for key in ('tok','pos','gain')}
        for i,b in enumerate(model.blocks):
            comps[f'g1_{i}']=b.g1.numpy()
            comps[f'g2_{i}']=b.g2.numpy()
        np.savez(PRIVATE/(mode+'.npz'),**comps)
        print(mode,'host tensors and resident parameters ready')


def digest(arrays):
    h=hashlib.sha256()
    for data in arrays:
        h.update(data.tobytes())
    return h.hexdigest()


@torch.no_grad()
def verify(traces,output):
    records=[]
    for mode in BANKS:
        model, layers = load_layers(SEEDS[0],source(mode))
        with np.load(traces/(mode+'.npz'),allow_pickle=False) as t:
            inputs=t['inputs']
            host=t['logits']
            assert inputs.shape==(2,32) and host.shape==(2,32,256)
            assert np.isfinite(host).all()
            assert np.array_equal(inputs[:,16:],host[:,15:31,:].argmax(-1)), 'feedback did not come from logits'
            codes,totals=[],[]
            for i,(mat,weights,scales,ids) in enumerate(layers):
                target,mat.forward=fixed(mode,weights,scales,ids)
                q=t[f'x{i}']
                observed=t[f'y{i}']
                assert q.shape==(64,mat.weight().shape[1]) and q.dtype==np.int8
                predicted=target(torch.from_numpy(q).float()).long().numpy()
                assert np.array_equal(predicted,observed),(mode,i,'integer mismatch')
                codes.append(q)
                totals.append(observed)
            # Full causal reference, no intercepted matrix inputs. Re-evaluate the exact
            # sequence fed to the simulated engine, including its own chosen continuations.
            logits=model(torch.from_numpy(inputs).long()).numpy()
            assert np.isfinite(logits).all()
            errors=abs(logits.astype('f8')-host)
            same=logits.argmax(-1)==host.argmax(-1)
            rec=dict(mode=mode,seed=SEEDS[0],sequences=len(inputs),positions=inputs.size,
                     matrices=8*inputs.size,integer_values=sum(a.size for a in totals),integer_errors=0,
                     logits_checked=host.size,top1_matches=int(same.sum()),
                     feedback_inputs=32,feedback_matches=int(same[:,15:31].sum()),
                     max_abs_error=errors.max(),rmse=np.sqrt(np.mean(errors**2)),
                     input_sha256=digest([inputs]),activation_sha256=digest(codes),
                     integer_sha256=digest(totals),host_logits_sha256=digest([host]))
            records.append(rec)
            print(mode,rec['integer_values'],'integers exact, top-1',rec['top1_matches'],'/',inputs.size,
                  'max abs delta',round(float(rec['max_abs_error']),7),flush=True)
    store(output,records)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions are required')
    arg=argparse.ArgumentParser()
    arg.add_argument('action',choices=['prepare','verify'])
    arg.add_argument('--traces',type=Path,default=PRIVATE/'traces')
    arg.add_argument('--output',type=Path,default=RAW/'feedback-check.csv')
    opt=arg.parse_args()
    if opt.action=='prepare':
        prepare()
    else:
        verify(opt.traces,opt.output)
