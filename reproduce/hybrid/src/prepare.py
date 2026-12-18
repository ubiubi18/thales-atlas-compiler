"""Prepare the stories15M calibration counts and held-out token IDs."""
import collections
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys

sources = {
    'stories15M.bin': ('https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories15M.bin',
                      'cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a'),
    'tokenizer.bin': ('https://raw.githubusercontent.com/karpathy/llama2.c/350e04fe35433e6d2941dce5a1f53308f87058eb/tokenizer.bin',
                      '50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361'),
    'validation.json': ('https://datasets-server.huggingface.co/rows?dataset=roneneldan%2FTinyStories&config=default&split=validation&offset=0&length=16',None)
}
def fetch():
    for name,(url,digest) in sources.items():
        path=Path(name)
        if not path.exists():
            if '--download' not in sys.argv:
                raise RuntimeError(f'{path} missing. Pass --download to retrieve public inputs.')
            subprocess.run(['curl','-fsSL','--max-time','180',url,'-o',name+'.part'],check=True)
            Path(name+'.part').rename(path)
        if digest and hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'Checksum mismatch for {name}')

def vocab():
    items=[]
    scores=[]
    with open('tokenizer.bin','rb') as src:
        src.read(4)
        for _ in range(32000):
            score,n=struct.unpack('<fi',src.read(8))
            items.append(src.read(n))
            scores.append(score)
    bytoken={tok:i for i,tok in enumerate(items)}
    def tokenize(text):
        original=b' '+text.encode('ascii')
        tokens=[bytoken.get(bytes([b]),b+3) for b in original]
        while True:
            best=-float('inf')
            where=None
            for i,(l,r) in enumerate(zip(tokens,tokens[1:])):
                ix=bytoken.get(items[l]+items[r])
                if ix is not None and scores[ix]>best:
                    best,where,value=scores[ix],i,ix
            if where is None:
                break
            tokens[where:where+2]=[value]
        assert b''.join(bytes([i-3]) if 3<=i<259 else items[i] for i in tokens)==original
        return tokens
    return items,tokenize


if '--compact' in sys.argv:
    sources.pop("validation.json")
    fetch()
    sys.exit(0)

url='https://datasets-server.huggingface.co/rows?dataset=roneneldan%2FTinyStories&config=default&split='
sources.update({'train.json':(url+'train&offset=0&length=100',None),'unseen.json':(url+'validation&offset=16&length=32',None)})
fetch()
_,tokenize=vocab()
def rows(name):
    return [r['row']['text'] for r in json.load(open(name))['rows']]
cal=[t for t in rows('train.json') if t.isascii()]
new=rows('unseen.json')
assert not set(new).intersection(cal+rows('validation.json'))
freq=collections.Counter()
for text in cal:
    freq.update(tokenize(text))
freq[1]+=len(cal)
data=[tokenize(text)[:64] for text in new]
assert len(data)==32 and all(len(r)==64 for r in data)
expected = {
    'holdout.txt': '4fd4baf56be81fdb2d28aecd966826cbcc9e5557d878447a7710616094fb49da',
    'counts.txt': 'eb875d2d472defd00279da29499e5b035e64bd6a6b219e4bfb32deabf274d066',
}
for path,contents in [('holdout.txt',''.join(' '.join(map(str,t))+'\n' for t in data)),
                      ('counts.txt',''.join(str(freq[i])+'\n' for i in range(32000)))]:
    Path(path).write_bytes(contents.encode())
    digest = hashlib.sha256(contents.encode()).hexdigest()
    if digest != expected[path]:
        raise RuntimeError(f"Unexpected data for {path}. Check the TinyStories split and tokenizer.")
    print(path, digest)
print('calibration stories',len(cal),'unique ids',len(freq),'tokens',sum(freq.values()))
