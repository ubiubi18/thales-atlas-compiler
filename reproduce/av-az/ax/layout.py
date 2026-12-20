"""Verify the frozen MLX cache and index its offsets for the portable CPU reader."""
import csv, hashlib, json, struct
from pathlib import Path

# No framework needed on the second device.
METHODS=('plain','scaled','atlas_guided')
D,F,V,L=1024,3072,151936,28
PROJ={'self_attn.q_proj':(2048,D),'self_attn.k_proj':(D,D),
      'self_attn.v_proj':(D,D),'self_attn.o_proj':(D,2048),
      'mlp.gate_proj':(F,D),'mlp.up_proj':(F,D),'mlp.down_proj':(D,F)}

def index(name,sha):
    path=Path(f'cache/{name}.safetensors')
    size=path.stat().st_size
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=sha:raise ValueError('checksum')
        f.seek(0)
        n,=struct.unpack('<Q',f.read(8))
        if not 0<n<1_000_000:raise ValueError('header')
        raw=json.loads(f.read(n))
    raw.pop('__metadata__',None)
    offsets=[]
    regions=[]
    def take(key,dtype,*shape):
        entry=raw.pop(key)
        if entry['dtype']!=dtype or entry['shape']!=list(shape):raise ValueError(key)
        a,b=entry['data_offsets']
        length=int(dtype[1:])//8
        for dim in shape:length*=dim
        if not (0<=a<b<=size-8-n and b-a==length):raise ValueError(key)
        offsets.append(a+n+8)
        regions.append((a,b))
    def linear(key,rows,cols,rotation):
        take(key+'.weight','U32',rows,cols//8)
        for part in ('scales','biases'):take(key+'.'+part,'F16',rows,cols//64)
        if rotation:
            take(key+'.theta','F32',1,cols//2)
            take(key+'.pairs','I16',1,cols)
            take(key+'.channel_scales','F16',1,cols)
    linear('model.embed_tokens',V,D,False)
    for i in range(L):
        p=f'model.layers.{i}.'
        for part in ('input_layernorm','post_attention_layernorm'):take(p+part+'.weight','F16',D)
        for part in ('q_norm','k_norm'):take(p+'self_attn.'+part+'.weight','F16',128)
        for part,(r,c) in PROJ.items():linear(p+part,r,c,name!='plain')
    take('model.norm.weight','F16',D)
    end=0
    for a,b in sorted(regions):
        if a!=end:raise ValueError('overlap or gap')
        end=b
    if raw or end!=size-8-n:raise ValueError('unexpected tensors')
    with path.with_suffix('.idx').open('wb') as f:
        f.write(struct.pack('<8sQQQ',b'AXINDEX1',size,name!='plain',len(offsets)))
        f.write(struct.pack('<'+'Q'*len(offsets),*offsets))
    print(name,len(offsets),size,path.with_suffix('.idx').stat().st_size)

if __name__=='__main__':
    expected={}
    for file in ('runtime.csv','guided-runtime.csv'):
        with open(file) as f:expected.update({r['method']:r['sha256'] for r in csv.DictReader(f)})
    for name in METHODS:index(name,expected[name])
