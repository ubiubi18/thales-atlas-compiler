"""Metal transfer test. Charge all synchronization and compare entire greedy sequences."""
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
from shortlist import read_model, private_panel, write
from oracle import load_predictor
from teacher import STEPS,P,LAYERS

# One SIMD group per shortlisted token. Read the original tied Q4 words in place.
rows = mx.fast.metal_kernel(name='bc_indexed_head',
    input_names=['x','codes','scales','biases','idx'],output_names=['result'],source="""
    uint t = thread_position_in_grid.x;
    uint slot = t >> 5;
    uint lane = t & 31;
    uint row = idx[slot];
    float sum = 0.0f;
    for (uint k=lane; k<128; k+=32) {
        uint q = codes[row*128+k];
        uint g = row*16+(k>>3);
        float s = float(scales[g]);
        float b = float(biases[g]);
        for(uint i=0; i<8; ++i) {
            sum += (s*float(q&15u)+b)*float(x[k*8+i]);
            q >>= 4;
        }
    }
    float total = simd_sum(sum);
    if(lane==0) result[slot]=total;
""")

class Predictor:
    def __init__(self,m):
        self.table = m.model.embed_tokens
        a = load_predictor('draft.bin')
        self.params = [mx.array(v,dtype=mx.float16 if j in (4,6) else mx.float32)
                       for j,v in enumerate(a)]
        self.ids = mx.array(np.cumsum(np.fromfile('learned.u16','<u2')).astype('<u4'))
        if self.ids.size!=4096:
            raise ValueError('index length')
        mx.eval(self.params,self.ids)

    def hidden(self,features,current):
        mean,inv,origin,scale,w1,b1,w2,b2 = self.params
        x = mx.concatenate([*features,self.table(current).reshape(-1)]).astype(mx.float32)
        a = mx.clip((x-mean)*inv,-6.,6.).astype(mx.float16)
        z = (a @ w1.T).astype(mx.float32)+b1
        z *= mx.rsqrt(mx.mean(z*z)+1.e-5)
        z = (z*mx.sigmoid(z)).astype(mx.float16)
        return origin+scale*((z @ w2.T).astype(mx.float32)+b2)

    def score(self,h,restricted):
        t = self.table
        if not restricted:
            return t.as_linear(h.astype(mx.float16)[None,:]).reshape(-1).astype(mx.float32)
        return rows(inputs=[h,t.weight,t.scales,t.biases,self.ids],
                    grid=(4096*32,1,1),threadgroup=(128,1,1),
                    output_shapes=[(4096,)],output_dtypes=[mx.float32])[0]

    def proposal(self,features,current,restricted,cut):
        h = self.hidden(features,current)
        z = self.score(h,restricted)
        i = mx.argmax(z)
        choice = self.ids[i].astype(mx.int32) if restricted else i.astype(mx.int32)
        if cut>0:
            other = mx.max(mx.where(mx.arange(z.size)==i,-mx.inf,z))
            choice = mx.where(z[i]-other>=cut,choice,-1)
        return int(choice.item())

    def check(self):
        # Independent dense reference for the same Q4 subset.
        t = self.table
        w = mx.dequantize(t.weight[self.ids],t.scales[self.ids].astype(mx.float32),
                            t.biases[self.ids].astype(mx.float32),group_size=64,bits=4)
        logs = []
        states = np.fromfile('examples.bin',np.uint8)
        if states.size!=16*20520:
            raise ValueError('example size')
        for j in range(16):
            h = mx.array(np.frombuffer(states,dtype='<f4',count=1024,offset=j*20520+16388))
            actual = self.score(h,True)
            ref = w@h
            err = mx.max(mx.abs(actual-ref)).item()
            mismatch = int((mx.argmax(actual)!=mx.argmax(ref)).item())
            if not err<.002 or mismatch:
                raise ValueError('Metal gather error')
            logs.append(dict(example=j,checked_logits=len(ref),max_error=err,top1_mismatch=mismatch))
        write('metal-check.csv',logs)

def forward(m,cache,tokens,first):
    x = m.model.embed_tokens(tokens)
    mask = create_attention_mask(x,cache[0])
    state = []
    for i,(layer,c) in enumerate(zip(m.layers,cache,strict=True),1):
        x = layer(x,mask,c)
        if i in LAYERS:
            state.append(x[0,-1:,:] if first else x[0])
    last = m.model.norm(x[0,-1:,:] if first else x[0])
    logits = m.model.embed_tokens.as_linear(last)
    ids = mx.argmax(logits,axis=-1)
    state.append(last)
    mx.eval(ids,state)
    return state,ids.tolist()

def run(m,predictor,prompt,mode,cut):
    start = perf_counter_ns()
    cache = make_prompt_cache(m)
    features,output = forward(m,cache,prompt,True)
    prev = [v[0] for v in features]
    first = perf_counter_ns()
    calls,offers,accepted,drafts = 1,0,0,0
    while len(output)<STEPS:
        proposal = -1
        current = mx.array([output[-1]])
        if mode!='exact' and len(output)+1<STEPS:
            drafts += 1
            proposal = predictor.proposal(prev,current,mode in ('index','gate'),cut if 'gate' in mode else 0.)
        x = mx.array([[output[-1],proposal]]) if proposal>=0 else current[None,:]
        state,top = forward(m,cache,x,False)
        calls += 1
        offers += proposal>=0
        ok = proposal>=0 and top[0]==proposal
        accepted += ok
        if proposal>=0 and not ok:
            if trim_prompt_cache(cache,1)!=1:
                raise ValueError('rollback failed')
        output.extend(top[:1+int(ok)])
        prev = [v[int(ok)] for v in state]
    end = perf_counter_ns()
    if calls+accepted!=STEPS or any(c.offset!=P+STEPS-1 for c in cache):
        raise ValueError('invalid history')
    return np.array(output,dtype='<u4'),dict(method=mode,prompt=P,generated=STEPS,calls=calls,
        drafts=drafts,pairs=offers,accepted=accepted,first_ms=(first-start)*1.e-6,total_ms=(end-start)*1.e-6)

def main():
    m = read_model()
    draft = Predictor(m)
    draft.check()
    cut = float(Path('policy.txt').read_text().split()[0])
    logs = []
    methods = ('exact','full','index','full_gate','gate')
    order = [0,1,4,2,3]
    for i,row in enumerate(private_panel('speed')[:21]):
        prompt = mx.array(row[None,:P])
        mx.eval(prompt)
        trials,answers = [],{}
        for j,k in enumerate(order if i<=10 else order[::-1]):
            name = methods[(k+max(i-1,0))%len(methods)]
            output,metrics = run(m,draft,prompt,name,cut)
            answers[name] = output
            trials.append(dict(window=i,order=j,**metrics))
        for record in trials:
            delta = np.flatnonzero(answers['exact']!=answers[record['method']])
            logs.append(dict(**record,changed=len(delta),first_difference=int(delta[0]) if len(delta) else -1))
        if i%5==0:
            print('Metal window',i,'changes',sum(v['changed'] for v in logs),flush=True)
    write('metal-trials.csv',logs)

if __name__ == '__main__':
    main()
