"""New panel. Compare streamed greedy decoding, two draft views and one GPU submission chain."""
import csv
from time import perf_counter_ns
from statistics import median
import numpy as np
import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
from mlx_lm.models.base import create_attention_mask
from gpu import Predictor, run, forward, read_model, private_panel, write, STEPS, P, LAYERS

METHODS = ('sync','stream','full','index','chain_full','chain_index')
WINDOWS, REPEATS = 24, 4

def greedy(m,prompt,method):
    start = perf_counter_ns()
    cache = make_prompt_cache(m)
    def step(x):
        h = m.model(x,cache=cache)
        scores = m.model.embed_tokens.as_linear(h[:,-1,:])
        return mx.argmax(scores,axis=-1).reshape(1,1)
    token = step(prompt)
    reply = [int(token.item())]
    first = perf_counter_ns()
    pending = None
    for _ in range(1,STEPS):
        token = step(token)
        if method=='sync':
            reply.append(int(token.item()))
        else:
            mx.async_eval(token)
            if pending is not None:
                reply.append(int(pending.item()))
            pending = token
    if pending is not None:
        reply.append(int(pending.item()))
    end = perf_counter_ns()
    if len(reply)!=STEPS:
        raise ValueError('incomplete greedy stream')
    return np.array(reply,dtype='<u4'),dict(method=method,prompt=P,generated=STEPS,calls=STEPS,
        drafts=0,pairs=0,accepted=0,first_ms=(first-start)*1.e-6,total_ms=(end-start)*1.e-6)

def chained(m,draft,prompt,method):
    start = perf_counter_ns()
    cache = make_prompt_cache(m)
    features,output = forward(m,cache,prompt,True)
    prev = [v[0] for v in features]
    first = perf_counter_ns()
    calls,offers,accepted = 1,0,0
    restricted = method=='chain_index'
    while len(output)<STEPS:
        current = mx.array([output[-1]],dtype=mx.int32)
        pair = len(output)+1<STEPS
        if pair:
            # Leave the proposed ID on device as input to the verifier.
            query = draft.hidden(prev,current)
            ix = mx.argmax(draft.score(query,restricted))
            proposal = draft.ids[ix].astype(mx.int32) if restricted else ix.astype(mx.int32)
            x = mx.concatenate([current,proposal.reshape(1)])[None,:]
        else:
            x = current[None,:]
        a = m.model.embed_tokens(x)
        mask = create_attention_mask(a,cache[0])
        states = []
        for i,(layer,c) in enumerate(zip(m.layers,cache,strict=True),1):
            a = layer(a,mask,c)
            if i in LAYERS:
                states.append(a[0])
        z = m.model.norm(a[0])
        states.append(z)
        ids = mx.argmax(m.model.embed_tokens.as_linear(z),axis=-1)
        if pair:
            combined = mx.concatenate([ids.astype(mx.int32),proposal.reshape(1)])
        else:
            combined = ids
        mx.eval(combined,states)
        words = combined.tolist()
        calls += 1
        offers += int(pair)
        ok = pair and words[0]==words[2]
        accepted += int(ok)
        if pair and not ok and trim_prompt_cache(cache,1)!=1:
            raise ValueError('cache rollback')
        output.extend(words[:1+int(ok)])
        prev = [a[int(ok)] for a in states]
    end = perf_counter_ns()
    if calls+accepted!=STEPS or any(c.offset!=P+STEPS-1 for c in cache):
        raise ValueError('invalid history')
    return np.array(output,dtype='<u4'),dict(method=method,prompt=P,generated=STEPS,calls=calls,
        drafts=offers,pairs=offers,accepted=accepted,first_ms=(first-start)*1.e-6,total_ms=(end-start)*1.e-6)

def main():
    m = read_model()
    draft = Predictor(m)
    order = [0,1,5,2,4,3]
    samples = private_panel('speed')[22:22+WINDOWS+1]
    all_rows = []
    for rep in range(REPEATS):
        for i,prefix in enumerate(samples):
            if rep and not i:
                continue
            prompt = mx.array(prefix[None,:P])
            mx.eval(prompt)
            outputs,trials = {},[]
            sequence = order if rep%2==0 else order[::-1]
            for j,k in enumerate(sequence):
                name = METHODS[(k+max(i-1,0)+rep*2)%len(METHODS)]
                if name in ('sync','stream'):
                    reply,record = greedy(m,prompt,name)
                elif name.startswith('chain'):
                    reply,record = chained(m,draft,prompt,name)
                else:
                    reply,record = run(m,draft,prompt,name,0.)
                outputs[name] = reply
                trials.append(dict(repetition=rep,window=i,order=j,**record))
            for record in trials:
                delta = np.flatnonzero(outputs[record['method']]!=outputs['sync'])
                all_rows.append(dict(**record,changed=len(delta),first_difference=int(delta[0]) if len(delta) else -1))
        print('repeat',rep+1,'changes',sum(r['changed'] for r in all_rows),flush=True)
    write('stream-trials.csv',all_rows)
    summarize()

def summarize():
    with open('stream-trials.csv') as f:
        records = list(csv.DictReader(f))
    if len(records)!=len(METHODS)*(REPEATS*WINDOWS+1):
        raise ValueError('incomplete trials')
    draws = np.random.default_rng(20261222).integers(0,WINDOWS,size=(10000,WINDOWS))
    def column(k,key):
        series = [r for r in records if r['method']==k and int(r['window'])]
        if ([(int(r['repetition']),int(r['window'])) for r in series]!=
            [(j,i+1) for j in range(REPEATS) for i in range(WINDOWS)] or
            sorted(int(r['order']) for r in series)!=sorted(list(range(6))*(REPEATS*WINDOWS//6))):
            raise ValueError('unbalanced workload')
        return np.array([float(r[key]) for r in series]).reshape(REPEATS,WINDOWS)
    rows,paired = [],[]
    for k in METHODS:
        t = column(k,'total_ms')
        dif = column(k,'changed')
        rows.append(dict(method=k,trials=t.size,unique_prompts=WINDOWS,generated=t.size*STEPS,
                    aggregate_tps=t.size*STEPS*1000/t.sum(),median_total_ms=median(t.ravel()),
                    median_first_ms=median(column(k,'first_ms').ravel()),changed_tokens=int(dif.sum()),
                    changed_responses=int((dif>0).sum()),different_prompts=int((dif>0).any(0).sum())))
    pairs = [(m,'sync') for m in METHODS[1:]]+[(m,'stream') for m in METHODS[2:]]
    pairs.extend([('chain_index','index'),('chain_index','chain_full'),('index','full')])
    for name,control in pairs:
        t,c = column(name,'total_ms'),column(control,'total_ms')
        logs = np.log(c/t).mean(0)
        low,high = np.exp(np.quantile(logs[draws].mean(1),[.025,.975]))
        paired.append(dict(method=name,control=control,geomean=np.exp(logs.mean()),low=low,high=high,
                    prompts_won=int((logs>0).sum()),prompts=WINDOWS,wall_ratio=c.sum()/t.sum()))
    write('stream-summary.csv',rows)
    write('stream-paired.csv',paired)

if __name__ == '__main__':
    main()
