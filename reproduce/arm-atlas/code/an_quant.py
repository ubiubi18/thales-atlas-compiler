"""Additional storage controls. Quantization applies only to the same eight linear maps."""
import io,struct
from an_train import *

def quant_rows(w,limit):
    scales=w.abs().amax(1,keepdim=True).clamp_min(1e-8)/limit
    codes=(w/scales).round().clamp(-limit,limit).to(torch.int8)
    return codes,scales

def encode_rows(data):
    src=io.BytesIO(data)
    head=struct.unpack('<4s6I',src.read(28))
    magic,d,h,heads,ctx,kind,layers=head
    assert (magic,d,h,heads,ctx,layers)==(b'AN01',64,128,4,64,2) and kind in (0,1,2)
    header=struct.pack('<4s6I',magic,d,h,heads,ctx,kind+5,layers)
    out=bytearray(header)
    out.extend(src.read(4*(d*(256+ctx+1)+(16 if kind else 0))))
    for _ in range(layers):
        out.extend(src.read(8*d))
        for m,n in ((3*d,d),(d,d),(h,d),(d,h)):
            k=m*n//2
            if kind:
                count=k*3//8 if kind==1 else k//64+k//8
                out.extend(src.read(count))
                values=torch.from_numpy(np.frombuffer(src.read(4*k),dtype='<f4').copy().reshape(n//2,m).T)
                codes,scales=quant_rows(values,127)
                out.extend(floats(scales));out.extend(codes.T.contiguous().numpy().tobytes())
            else:
                values=torch.from_numpy(np.frombuffer(src.read(m*n*4),dtype='<f4').copy().reshape(m,n))
                codes,scales=quant_rows(values,7)
                out.extend(floats(scales));out.extend(pack(codes.long()+7,4))
    assert not src.read(1)
    return bytes(out)

def recover(data):
    src=io.BytesIO(data)
    magic,d,h,heads,ctx,tag,layers=struct.unpack('<4s6I',src.read(28))
    kind=tag-5
    assert kind in (0,1,2)
    out=bytearray(struct.pack('<4s6I',magic,d,h,heads,ctx,kind,layers))
    out.extend(src.read(4*(d*(256+ctx+1)+(16 if kind else 0))))
    for _ in range(layers):
        out.extend(src.read(8*d))
        for m,n in ((3*d,d),(d,d),(h,d),(d,h)):
            k=m*n//2
            if kind:out.extend(src.read(k*3//8 if kind==1 else k//64+k//8))
            scales=np.frombuffer(src.read(m*4),dtype='<f4')
            if kind:
                q=np.frombuffer(src.read(k),dtype='i1').reshape(n//2,m)
                values=q.astype('<f4')*scales[None,:]
            else:
                q=unpack(src.read(k),4).reshape(m,n).numpy()-7
                values=q.astype('<f4')*scales[:,None]
            out.extend(values.tobytes())
    assert not src.read(1)
    return bytes(out)

@torch.no_grad()
def main():
    test=corpus('test')
    rows=[]
    for seed in SEEDS:
        for mode in ('dense','thales8','even8','thales2','even2'):
            src=MODELS/f'{seed}-{mode}.atn'
            packed=encode_rows(src.read_bytes())
            dst=src.with_suffix('.aq')
            dst.write_bytes(packed)
            restored=unpack_model(recover(dst.read_bytes()))
            results=score(restored,test)
            label='dense_q4' if mode=='dense' else mode+'_q8'
            rows.append(dict(seed=seed,mode=label,bytes=len(packed),**results))
            print(seed,label,len(packed),round(results['bpb'],5),flush=True)
    store(RAW/'an-quant.csv',rows)
if __name__=='__main__':main()
