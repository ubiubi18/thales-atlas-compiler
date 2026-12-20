"""Capture private feature sequences from the complete BB teacher with MLX."""
import time
from pathlib import Path
import numpy as np
import mlx.core as mx
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
from shortlist import read_model, private_panel, write, digest
from inputs import DATA, fetch, FILES, verify
from common import D, V

LAYERS = (4,16,26)
P, STEPS = 12, 32
WINDOWS, BATCH = 4096, 64
TRAIN = 'e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7'

def inputs():
    file = Path('wiki-train.parquet')
    fetch(file,DATA+'train-00000-of-00001.parquet',TRAIN)
    verify(Path('original/tokenizer.json'),FILES['tokenizer.json'])
    enc = Tokenizer.from_file('original/tokenizer.json')
    text = '\n'.join(pq.read_table(file)['text'].to_pylist())
    stream = np.asarray(enc.encode(text,add_special_tokens=False).ids,dtype='<u4')
    # Never select the same prompt as a development or evaluation request.
    forbidden = {x[:P].tobytes() for k in ('develop','speed') for x in private_panel(k)}
    prompts = []
    for i in range(0,len(stream)-P+1,512):
        p = stream[i:i+P]
        if p.tobytes() in forbidden:
            continue
        prompts.append(p)
        forbidden.add(p.tobytes())
        if len(prompts)==WINDOWS:
            break
    if len(prompts)!=WINDOWS:
        raise ValueError('insufficient distinct prompts')
    return np.stack(prompts)

def block(m,cache,tokens):
    z = m.model.embed_tokens(tokens)
    mask = create_attention_mask(z,cache[0])
    features = []
    for i,(layer,c) in enumerate(zip(m.layers,cache,strict=True),1):
        z = layer(z,mask,c)
        if i in LAYERS:
            features.append(z[:,-1,:])
    last = m.model.norm(z[:,-1,:])
    features.append(last)
    state = mx.stack(features,axis=1).astype(mx.float16)
    return state,last

def capture(m,prompt):
    cache = make_prompt_cache(m)
    row = mx.array(prompt)
    x,unused = block(m,cache,row[:,:-1])
    mx.eval(x)
    states = [np.array(x)]
    ids = [row[:,-1:]]
    for _ in range(STEPS):
        x,h = block(m,cache,ids[-1])
        next_id = mx.argmax(m.model.embed_tokens.as_linear(h),axis=-1)[:,None]
        mx.eval(x,next_id)
        states.append(np.array(x))
        ids.append(next_id)
    return np.stack(states,axis=1),np.asarray(mx.concatenate(ids,axis=1),dtype='<u4')

def main():
    timer = time.monotonic()
    prompts = inputs()
    m = read_model()
    logs = []
    for name,p in [('train',prompts),('development',private_panel('develop')[:,:P])]:
        path = Path(name+'.f16')
        ids = []
        p.tofile(name+'-prompts.u32')
        with path.open('wb') as out:
            for i in range(0,len(p),BATCH):
                z,x = capture(m,p[i:i+BATCH])
                if z.shape!=(len(x),STEPS+1,len(LAYERS)+1,D) or not np.isfinite(z).all() or x.max()>=V:
                    raise ValueError('invalid teacher arrays')
                z.tofile(out)
                ids.append(x)
                if i%(BATCH*4)==0:
                    print(name,i+len(x),round(time.monotonic()-timer,1),'s',flush=True)
        np.vstack(ids).tofile(name+'.u32')
        logs.append(dict(split=name,windows=len(p),prompt=P,generated=STEPS,
                     prompt_sha256=digest(name+'-prompts.u32'),state_sha256=digest(path),
                     sequence_sha256=digest(name+'.u32')))
    write('teacher.csv',logs)

if __name__ == '__main__':
    main()
