"""Measure absolute Euclidean row sharing, exact duplicates and per-row Q8 duplicates."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
entries=[dict(model='stories15M',role='input',filename=sys.argv[1],offset=28,rows=32000,width=288,dtype='F32')]
for item in json.loads(Path('results/embeddings.json').read_text()):
    path=Path('cache')/item['filename']
    assert hashlib.file_digest(path.open('rb'),'sha256').hexdigest()==item['sha256']
    entries.append(dict(item,filename=str(path),offset=0))
with open('results/rows.csv','w') as f:
    print('model,role,dtype,rows,width,near_row_zero_inclusive,exact_redundant,greedy_redundant,q8_exact_redundant,zero_rows,median_norm,nearest_to_zero_index,greedy_saved_pct',file=f)
    for t in entries:
        args=[str(t[k]) for k in ('filename','offset','rows','width','dtype')]
        result=subprocess.check_output(['./rows',*args],text=True).strip()
        name=t['model'] if t['model']!='tinyllamas' else 'stories110M'
        print(name,t['role'],t['dtype'],result,sep=',',file=f,flush=True)
        print(name,t['role'],result,flush=True)
