"""Materialize disjoint TinyStories panels locally. No texts or tokens go into Git."""
from pathlib import Path
import argparse, csv, hashlib, json, subprocess, sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'hybrid/src'))
from vocab import vocab

MODEL='https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/'
TOK='https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin'
MODEL_SHA='cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a'
TOKEN_SHA='50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361'
DATA='https://datasets-server.huggingface.co/rows?dataset=roneneldan%2FTinyStories&config=default'

def get(url,path,digest=None):
    if not path.exists():
        temp=path.with_suffix(path.suffix+'.part')
        subprocess.run(['curl','-fsSL','--retry','3','--max-time','360',url,'-o',str(temp)],check=True)
        if digest and hashlib.sha256(temp.read_bytes()).hexdigest()!=digest:
            raise ValueError('failed checksum for '+path.name)
        temp.replace(path)
    if digest and hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('unexpected input '+path.name)
    return path

def build(root,confirm,replicate):
    root.mkdir(exist_ok=True,parents=True)
    get(MODEL+'stories15M.bin',root/'original.bin',MODEL_SHA)
    _,encode=vocab(get(TOK,root/'tokenizer.bin',TOKEN_SHA).read_bytes())
    seen=set()
    if confirm or replicate:
        for name in (['cal','eval','confirm'] if replicate else ['cal','eval']):
            seen.update(map(tuple,np.fromfile(root/(name+'.u16'),'<u2').reshape(-1,64)))
        if len(seen)!=(1088 if replicate else 576):raise ValueError('primary panels required')
    filename='replicate.csv' if replicate else 'confirm.csv' if confirm else 'panels.csv'
    with (root/filename).open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['panel','split','offset','last_row','stories','tokens','sha256_uint16le'])
        panels=([('replicate','validation',3800,512)] if replicate else
                [('confirm','validation',2400,512)] if confirm else
                [('cal','train',0,64),('eval','validation',1200,512)])
        for key,split,start,count in panels:
            selected=[]
            for offset in range(start,start+1500,100):
                url=DATA+f'&split={split}&offset={offset}&length=100'
                rows=json.loads(get(url,root/f'{split}-{offset}.json').read_bytes())['rows']
                if len(rows)!=100: raise ValueError('unexpected response')
                for i,row in enumerate(rows):
                    if row['row_idx']!=i+offset:raise ValueError('row ID')
                    text=row['row']['text']
                    if not text.isascii():continue
                    # Bound tokenizer work using a fixed 600-character input.
                    ids=tuple(encode(text[:600])[:64])
                    if len(ids)!=64 or ids in seen:continue
                    selected.append(ids)
                    seen.add(ids)
                    if len(selected)==count:break
                print(key,offset,len(selected),flush=True)
                if len(selected)==count:break
            if len(selected)!=count:raise ValueError('insufficient prefixes')
            buf=np.asarray(selected,dtype='<u2').tobytes()
            (root/(key+'.u16')).write_bytes(buf)
            writer.writerow([key,split,start,offset+i,count,64*count,hashlib.sha256(buf).hexdigest()])
    expected=Path(__file__).parent/'results'/filename
    if expected.read_bytes()!=(root/filename).read_bytes():
        raise ValueError('panel drift')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('work',type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--confirm',action='store_true')
    group.add_argument('--replicate',action='store_true')
    a=p.parse_args()
    build(a.work,a.confirm,a.replicate)
