import struct, hashlib, sys
from pathlib import Path

def parse(path):
    f=open(path,'rb')
    def rd(k):
        code='<'+k
        return struct.unpack(code,f.read(struct.calcsize(code)))[0]
    def string():
        return f.read(rd('Q'))
    def val(t):
        if t==8:return string()
        if t==9:
            x,n=rd("I"),rd("Q")
            return [val(x) for _ in range(n)]
        return rd('BbHhIif?xxQqd'[t])
    assert f.read(4)==b'GGUF' and rd('I')==3
    nt,nk=rd('Q'),rd('Q')
    data={}
    for _ in range(nk):
        k=string().decode()
        data[k]=val(rd('I'))
    items=[]
    for _ in range(nt):
        name=string().decode()
        dims=tuple(rd('Q') for _ in range(rd('I')))
        typ=rd('I');offset=rd('Q')
        items.append((offset,name,typ,dims))
    start=(f.tell()+31)//32*32

    f.close()
    return {name:(start+offset,typ,dims) for offset,name,typ,dims in items}

def tensors():
    for layer in range(6):
        prefix=f"blk.{layer}."
        for name in ['attn_norm','attn_q','attn_k','attn_v','attn_output',
                     'ffn_norm','ffn_gate','ffn_up','ffn_down']:
            yield prefix+name+'.weight'
    yield 'output_norm.weight'

def extract(path,out):
    info=parse(path)
    assert len(info)==57
    data=path.read_bytes()
    with out.open('wb') as f:
        for name in tensors():
            offset,typ,dims=info[name]
            count=1
            for d in dims:count*=d
            assert (typ==0 and dims==(288,)) or (len(dims)==2 and typ in (0,2,8))
            size={0:4*count,2:count//32*18,8:count//32*34}[typ]
            f.write(data[offset:offset+size])
    print(out,out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())

def check_original(gguf,bin_file):
    info=parse(gguf)
    data=gguf.read_bytes()
    raw=bin_file.read_bytes()
    pos=28
    mismatches=[]
    def check(name):
        nonlocal pos
        start,t,dims=info[name]
        assert t==0
        size=4
        for d in dims:size*=d
        if data[start:start+size]!=raw[pos:pos+size]:mismatches.append(name)
        pos+=size
    check('token_embd.weight')
    for name in ('attn_norm','attn_q','attn_k','attn_v','attn_output','ffn_norm','ffn_gate','ffn_down','ffn_up'):
        for i in range(6):check(f'blk.{i}.{name}.weight')
    check('output_norm.weight')
    assert pos+256*48*4==len(raw)
    print("FP32 mismatches",len(mismatches),mismatches[:4])
    assert not mismatches

if __name__=='__main__':
    gguf=Path(sys.argv[1])
    check_original(gguf/'stories15M.F32.gguf',Path(sys.argv[2]))
    for ext in ('Q8_0','Q4_0','F32'):
        extract(gguf/f'stories15M.{ext}.gguf',Path('cache')/ext)
