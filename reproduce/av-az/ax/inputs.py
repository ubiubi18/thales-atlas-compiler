"""Fetch pinned external files and prepare private Qwen3 evaluation windows."""
from pathlib import Path
import csv, hashlib, subprocess
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

MODEL='https://huggingface.co/Qwen/Qwen3-0.6B-Base/resolve/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/'
DATA=('https://huggingface.co/datasets/Salesforce/wikitext/resolve/'
      'b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/')
FILES={
    'LICENSE':'6634c8cc3133b3848ec74b9f275acaaa1ea618ab',
    'config.json':'43c79dcb3766612b23cbed17d0a56ce63efe4e74',
    'generation_config.json':'cbbb3133034e192527e5321b4c679154e4819ab8',
    'model.safetensors':'cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba',
    'tokenizer.json':'443909a61d429dff23010e5bddd28ff530edda00',
    'tokenizer_config.json':'6a3829ee9491f36113e64df37573be81df0366f5',
}
WIKI={'validation':'204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c',
      'test':'5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'}

def verify(path,expected):
    # Hub metadata reports Git blob identifiers for small files and SHA-256 for LFS.
    with path.open('rb') as f:
        if len(expected)==40:
            value=hashlib.sha1(b'blob '+str(path.stat().st_size).encode()+b'\0'+f.read()).hexdigest()
        else:
            value=hashlib.file_digest(f,'sha256').hexdigest()
    if value!=expected:raise ValueError(f'wrong digest for {path.name}')

def fetch(path,url,expected):
    if not path.exists():
        temp=path.with_name(path.name+'.part')
        subprocess.run(['curl','-fsSL','--retry','3','--max-time','1800','-o',str(temp),url],check=True)
        verify(temp,expected)
        temp.replace(path)
    else:
        verify(path,expected)

def main():
    root=Path('original')
    root.mkdir(exist_ok=True)
    for name,value in FILES.items():fetch(root/name,MODEL+name,value)
    enc=Tokenizer.from_file(str(root/'tokenizer.json'))
    rows=[]
    for split,value in WIKI.items():
        path=Path(f'wiki-{split}.parquet')
        fetch(path,DATA+split+'-00000-of-00001.parquet',value)
        text='\n'.join(pq.read_table(path)['text'].to_pylist())
        tokens=np.array(enc.encode(text,add_special_tokens=False).ids,dtype='<u4')
        specs=([('cal',16,128,0),('check',32,129,70000)] if split=='validation'
               else [('test',128,129,0),('bench',25,24,185000)])
        for name,n,length,begin in specs:
            end=begin+n*1024
            if end>len(tokens) or tokens.max()>=151936:raise ValueError('token stream')
            arr=np.stack([tokens[i:i+length] for i in range(begin,end,1024)])
            if len(np.unique(arr,axis=0))!=n:raise ValueError('duplicate window')
            arr.tofile(name+'.u32')
            rows.append(dict(panel=name,split=split,first_offset=begin,stride=1024,windows=n,
                       width=length,sha256=hashlib.sha256(arr.tobytes()).hexdigest()))
    with open('inputs.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    recorded=Path(__file__).parent/'results/inputs.csv'
    if recorded.exists() and recorded.read_bytes()!=Path('inputs.csv').read_bytes():
        raise ValueError('input drift')

if __name__=='__main__':main()
