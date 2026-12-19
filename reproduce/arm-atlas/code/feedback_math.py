"""Shared CPU operations for the Amaranth and board-level feedback runs."""
import math
import numpy as np

PROMPTS = (b'The train left t', b'A small bird sat')


def norm(x,gain):
    # Fixed order on both host CPUs. Use FP32 activations with a double-precision reduction.
    rms=math.sqrt(math.fsum(float(v)**2 for v in x)/len(x)+1e-5)
    return x*np.float32(1/rms)*gain


def attend(qkv,cache):
    q,k,v=qkv.reshape(3,4,16)
    cache.append((k,v))
    keys,values=(np.stack(parts).astype('f8') for parts in zip(*cache))
    score=(keys*q).sum(-1)*.25
    prob=np.exp(score-score.max(0,keepdims=True))
    prob/=prob.sum(0,keepdims=True)
    return (values*prob[:,:,None]).sum(0).reshape(64).astype('f4')


def quantize(x):
    scale=np.float32(max(float(np.max(abs(x))),1e-8)/127)
    return np.rint(x/scale).clip(-127,127).astype('i1'),scale


async def run_sequence(host, seq, trace, matrix):
    """Feed each prediction back through the same causal host computation."""
    prompt=PROMPTS[seq]
    assert len(prompt)==16
    cache=[[],[]]
    elapsed=0
    for pos in range(32):
        step=seq*32+pos
        token=prompt[pos] if pos<len(prompt) else int(trace['logits'][seq,pos-1].argmax())
        trace['inputs'][seq,pos]=token
        h=host['tok'][token]+host['pos'][pos]
        for layer in (0,1):
            base=4*layer
            qkv,c=await matrix(norm(h,host[f'g1_{layer}']),step,base)
            elapsed+=c
            projected,c=await matrix(attend(qkv,cache[layer]),step,base+1)
            elapsed+=c
            h=h+projected
            wide,c=await matrix(norm(h,host[f'g2_{layer}']),step,base+2)
            elapsed+=c
            down,c=await matrix(np.maximum(wide,0),step,base+3)
            elapsed+=c
            h=h+down
        final=norm(h,host['gain'])
        trace['logits'][seq,pos]=(host['tok'].astype('f8')*final).sum(-1)
    assert all(len(k)==32 for k in cache)
    return elapsed
