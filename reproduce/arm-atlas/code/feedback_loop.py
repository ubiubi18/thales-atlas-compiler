"""Generate eight layer inputs in sequence. Only the simulator computes the linear maps."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from amaranth.sim import Simulator
from am_spec import BANKS, FRACTION, gain_fraction
from feedback_rtl import Reuse, MAPS, ROW_MODES, program, restore, write_csv

PRIVATE = Path('private/feedback')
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


def generate(mode, host_gain=False):
    with np.load(PRIVATE/(mode+'.npz'),allow_pickle=False) as archive:
        host=dict(archive)
    raw=(PRIVATE/(mode+'.json')).read_bytes()
    resident=json.loads(raw)
    assert set(resident)=={'weights','gains'}
    dut=Reuse(mode,host_gain=host_gain)
    b=dut.bank
    sim=Simulator(dut)
    sim.add_clock(1e-6)
    trace={'inputs':np.empty((2,32),dtype='u1'), 'logits':np.empty((2,32,256),dtype='<f4')}
    for i,(n,m) in enumerate(MAPS):
        trace[f'x{i}']=np.empty((64,n),dtype='i1')
        trace[f'y{i}']=np.empty((64,m),dtype='<i8')
    records=[]
    shift=FRACTION.get(mode,0)+gain_fraction(mode)

    async def bench(ctx):
        await program(ctx,b,resident)

        async def matrix(x,step,index):
            n,m=MAPS[index]
            assert x.shape==(n,) and ctx.get(dut.ready)==1
            scale=np.float32(max(float(np.max(abs(x))),1e-8)/127)
            q=np.rint(x/scale).clip(-127,127).astype('i1')
            trace[f'x{index}'][step]=q
            pairs=q.view('<u2')
            out=[]
            accepted=cycles=0
            while len(out)<m:
                send=accepted<len(pairs)
                ctx.set(dut.valid,int(send))
                if send:
                    ctx.set(dut.pair,int(pairs[accepted]))
                    assert ctx.get(dut.ready)==1
                    accepted+=1
                await ctx.tick()
                cycles+=1
                if ctx.get(b.ready_pair):
                    out.extend((ctx.get(b.lo),ctx.get(b.hi)))
                assert cycles<=n*m//32+64, 'missing output'
            assert accepted==n//2 and len(out)==m
            assert cycles==n*m//32+b.core.delay+(10 if host_gain else b.extra+13)
            if host_gain:
                offset = sum(rows for _, rows in MAPS[:index])
                out = restore(out,resident['gains'],offset)
            trace[f'y{index}'][step]=out
            # This value comes directly from the RTL output ports. The reference
            # implementation only runs later, in a different process.
            value=np.ldexp(np.asarray(out,dtype=np.float32),-shift)*scale
            return value,cycles

        for seq,prompt in enumerate(PROMPTS):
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
            pair_count=sum(n//2 for n,_ in MAPS)
            outputs=sum(m for _,m in MAPS)
            records.append(dict(mode=mode,sequence=seq,prompt_bytes=len(prompt),feedback_bytes=32-len(prompt),
                                positions=32,linear_calls=32*len(MAPS),cycles=elapsed,cycles_per_position=elapsed//32,
                                input_pairs_per_position=pair_count,outputs_per_position=outputs,
                                output_bits_per_position=outputs*len(b.lo),
                                model_payload_sha256=hashlib.sha256(raw).hexdigest(),
                                trajectory_sha256=hashlib.sha256(trace['inputs'][seq].tobytes()).hexdigest()))
            print(mode,seq,elapsed,'cycles for 32 steps',flush=True)

    sim.add_testbench(bench)
    sim.run()
    if host_gain:
        # Only after the entire trajectory is complete, check against the
        # on-chip-gain trajectory on this host. Compare even the FP32 bytes.
        with np.load(PRIVATE/'traces'/(mode+'.npz'),allow_pickle=False) as base:
            assert set(base.files)==set(trace)
            for key, array in trace.items():
                ref = base[key]
                assert array.shape==ref.shape and array.dtype==ref.dtype
                assert array.tobytes()==ref.tobytes(), (mode,key,'changed trajectory')
        for seq, row in enumerate(records):
            row['identical_integers'] = sum(a.shape[1]*32 for k,a in trace.items() if k.startswith('y'))
            row['identical_logits'] = trace['logits'][seq].size
            row['logits_sha256'] = hashlib.sha256(trace['logits'].tobytes()).hexdigest()
    else:
        (PRIVATE/'traces').mkdir(exist_ok=True,parents=True)
        np.savez(PRIVATE/'traces'/(mode+'.npz'),**trace)
    return records


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions are required')
    arg = argparse.ArgumentParser()
    arg.add_argument('--host-gain',action='store_true')
    host_gain = arg.parse_args().host_gain
    modes = ROW_MODES if host_gain else BANKS
    name = 'receiver-loop.csv' if host_gain else 'feedback-loop.csv'
    write_csv(name,[row for mode in modes for row in generate(mode,host_gain)])
