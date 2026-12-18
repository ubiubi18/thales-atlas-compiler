"""Generate greedy English continuations using local hybrid model files."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
from src.vocab import vocab

root=Path(__file__).resolve().parent
models={'A':'A-Packed','B':'B-Packed'}
parser=argparse.ArgumentParser()
parser.add_argument('prompt',nargs='?',default='One sunny day')
parser.add_argument('--model',choices=[*models,'all'],default='all')
args=parser.parse_args()
if not 1<=len(args.prompt)<=180 or not args.prompt.isascii() or not args.prompt.isprintable():
    parser.error('Please use a short English prompt with printable ASCII letters.')
for key,name in models.items():
    if args.model not in (key,'all'):
        continue
    path=root/'models'/(name+'.tac')
    with path.open('rb') as f:
        f.seek(-433869,os.SEEK_END)
        data=f.read()
    if hashlib.sha256(data).hexdigest()!='50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361':
        raise ValueError('Tokenizer checksum mismatch')
    book,encode=vocab(data)
    ids=encode(args.prompt)
    if len(ids)>54:
        parser.error('Please use a shorter prompt (at most 54 tokens).')
    response=subprocess.check_output([str(root/'compact'),str(path)],text=True,
        env={**os.environ,'VECLIB_MAXIMUM_THREADS':'1'},input=' '.join(map(str,ids)))
    tail=b''.join(bytes([i-3]) if 3<=i<259 else book[i] for i in map(int,response.split()))
    print(f'\n{name}  ·  {path.stat().st_size/1e6:.2f} MB')
    print(args.prompt+''.join(c for c in tail.decode('utf-8','replace') if c.isprintable() or c=='\n'))
