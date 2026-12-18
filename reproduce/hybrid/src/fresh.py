"""Generate 64 independent 64-token prefixes after the original evaluation split."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from vocab import vocab
path=Path('cache/extra.json')
if not path.exists():
    url='https://datasets-server.huggingface.co/rows?dataset=roneneldan%2FTinyStories&config=default&split=validation&offset=48&length=100'
    subprocess.run(['curl','-fsSL','--max-time','60',url,'-o',str(path)],check=True)
_,tokenize=vocab(Path(sys.argv[1]).read_bytes())
prior={tuple(map(int,t.split())) for t in Path(sys.argv[2]).read_text().splitlines()}
seen=set()
new=[]
indices=[]
for r in json.loads(path.read_bytes())['rows']:
    text=r['row']['text']
    if not text.isascii():
        continue
    ids=tuple(tokenize(text)[:64])
    if len(ids)!=64 or ids in seen or ids in prior:
        continue
    seen.add(ids)
    new.append(' '.join(map(str,ids)))
    indices.append(r['row_idx'])
    if len(new)==64:break
assert len(new)==64
payload=('\n'.join(new)+'\n').encode()
Path('cache/fresh.txt').write_bytes(payload)
print('fresh',hashlib.sha256(payload).hexdigest())
print('validation rows',*indices)
