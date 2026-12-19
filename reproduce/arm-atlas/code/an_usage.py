"""Count actual distinct projection choices in the packed models without training or test data."""
import csv, struct, io
from pathlib import Path
from statistics import median

def codes(f,n,width):
    result=[]
    word=bits=0
    for _ in range(n):
        while bits<width:
            word|=f.read(1)[0]<<bits;bits+=8
        result.append(word&((1<<width)-1));word>>=width;bits-=width
    assert bits==0
    return result

def count(path):
    f=io.BytesIO(path.read_bytes())
    magic,d,h,heads,ctx,kind,layers=struct.unpack('<4s6I',f.read(28))
    assert magic==b'AN01' and kind in (1,2)
    f.seek(4*(16+d*(256+ctx+1)),1)
    groups=[];positions=[];pairs=0
    for _ in range(layers):
        f.seek(8*d,1)
        for m,n in ((3*d,d),(d,d),(h,d),(d,h)):
            size=m*n//2
            if kind==1:
                indices=codes(f,size,3)
            else:
                frames=codes(f,size//16,2)
                indices=[frames[i//16]+4*b for i,b in enumerate(codes(f,size,1))]
            groups.extend(len(set(indices[i:i+16])) for i in range(0,size,16))
            positions.extend(len(set(indices[i:i+m])) for i in range(0,size,m))
            pairs+=size
            f.seek(4*size,1)
    assert f.tell()==path.stat().st_size
    return dict(pairs=pairs,groups=len(groups),positions=len(positions),
                per_group=sum(groups)/len(groups),per_position=sum(positions)/len(positions),
                avg_uses_local=pairs/sum(groups),avg_uses_global=pairs/sum(positions))

if __name__=='__main__':
    rows=[dict(seed=s,mode=m,**count(Path(f'private/models/{s}-{m}.atn')))
          for s in (101,211,307,419,523) for m in ('thales8','even8','thales2','even2')]
    with open('raw/an-usage.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        w.writeheader();w.writerows(rows)
