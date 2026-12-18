"""Read only input embeddings and separate output heads from pinned public checkpoints."""
from pathlib import Path
import concurrent.futures
import json
import struct
import hashlib
import subprocess
import re
import sys

cache=Path('cache')
def fetch(url,offset,length,path):
    final=offset+length-1
    tmp=path.with_suffix('.partial')
    hdr=path.with_suffix('.headers')
    try:
        subprocess.run(['curl','-fsSL','--retry','2','--connect-timeout','20','--max-time','900',
                        '--max-filesize',str(length),'--range',f'{offset}-{final}',url,
                        '-D',str(hdr),'-o',str(tmp)],check=True)
        ranges=re.findall(br'(?i)content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)',hdr.read_bytes())
        assert ranges and tuple(map(int,ranges[-1][:2]))==(offset,final) and tmp.stat().st_size==length
        tmp.rename(path)
    finally:
        hdr.unlink(missing_ok=True)

def get(model):
    key=model['repo'].split('/')[1]
    url="https://huggingface.co/{repo}/resolve/{rev}/{file}".format(**model)
    meta=cache/(key+'.prefix')
    if not meta.exists():fetch(url,0,65536,meta)
    info=meta.read_bytes()
    if model['file'].endswith('.bin'):
        d,_,_,_,_,v,_=struct.unpack_from('<7i',info)
        assert v>0
        tables=[('input',28,(v,d),'F32')]
    else:
        n=struct.unpack_from('<Q',info)[0]
        if n>len(info)-8:
            assert n<5000000
            fetch(url,0,n+8,meta);info=meta.read_bytes()
        header=json.loads(info[8:n+8])
        tables=[]
        for role,name in [('input','model.embed_tokens.weight'),('output','lm_head.weight')]:
            if name not in header and role=='output':continue
            tensor=header[name]
            start,end=tensor['data_offsets'];rows,d=tensor['shape'];typecode=tensor['dtype']
            assert end-start==rows*d*dict(F32=4,F16=2,BF16=2)[typecode]
            tables.append((role,n+8+start,(rows,d),typecode))
    records=[]
    for role,offset,(v,d),typ in tables:
        size=v*d*dict(F32=4,F16=2,BF16=2)[typ]
        path=cache/f"{key}-{role}.tensor"
        print(key,role,v,d,typ,offset,size,flush=True)
        if not path.exists():fetch(url,offset,size,path)
        assert path.stat().st_size==size
        sha=hashlib.sha256()
        with path.open('rb') as src:
            for chunk in iter(lambda:src.read(1024**2),b''):sha.update(chunk)
        records.append(dict(model=key,role=role,filename=path.name,offset=offset,length=size,rows=v,width=d,dtype=typ,sha256=sha.hexdigest()))
        (cache/f"{key}.json").write_text(json.dumps(records,indent=2))
        print(key,role,'verified range',sha.hexdigest()[:12],flush=True)
    return records

if __name__=='__main__':
    models=json.loads(Path('src/checkpoints.json').read_text())
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        records=[item for sub in pool.map(get,models) for item in sub]
    Path('results/embeddings.json').write_text(json.dumps(records,indent=2)+'\n')
