"""Follow-up. A symmetric four-bit dense control within 64 bytes of the two-axis Q8 file."""
from an_quant import *

def transform(data,decode=False):
    f=io.BytesIO(data)
    magic,d,h,heads,ctx,kind,layers=struct.unpack('<4s6I',f.read(28))
    assert magic==b'AN01' and (d,h,heads,ctx,layers)==(64,128,4,64,2)
    assert kind==(8 if decode else 0)
    out=bytearray(struct.pack('<4s6I',magic,d,h,heads,ctx,0 if decode else 8,layers))
    out.extend(f.read(4*d*(256+ctx+1)))
    for _ in range(layers):
        out.extend(f.read(8*d))
        for m,n in ((3*d,d),(d,d),(h,d),(d,h)):
            size=m*n
            if decode:
                scales=np.frombuffer(f.read(size//8),dtype='<f2').astype('f4')[:,None]
                ids=unpack(f.read(size//2),4).numpy().reshape(-1,16)
                assert ids.max()<=14
                out.extend(((ids.astype('f4')-7)*scales).astype('<f4').tobytes())
            else:
                x=torch.from_numpy(np.frombuffer(f.read(size*4),dtype='<f4').copy().reshape(-1,16))
                ids,scales=quant_rows(x,7)
                out.extend(scales.numpy().astype('<f2').tobytes())
                out.extend(pack(ids.long()+7,4))
    assert not f.read(1)
    return bytes(out)

@torch.no_grad()
def main():
    test=corpus('test')
    rows=[]
    for seed in SEEDS:
        p=MODELS/f'{seed}-dense.atn'
        q=p.with_suffix('.g16')
        q.write_bytes(transform(p.read_bytes()))
        assert q.stat().st_size==124188
        net=unpack_model(transform(q.read_bytes(),True))
        info=score(net,test)
        rows.append(dict(seed=seed,mode="dense_q4_g16",bytes=q.stat().st_size,**info))
        print(seed,info['bpb'],flush=True)
    store(RAW/'an-g16.csv',rows)
if __name__=='__main__':main()
