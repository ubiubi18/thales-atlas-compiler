"""Cross-check near-row membership from raw FP32 files and price compact Q8 maps."""
from pathlib import Path
import math
import hashlib
import csv
import struct
import json
import sys
def near(path,offset,width):
    with open(path,'rb') as f:
        f.seek(offset)
        unpack=struct.Struct('<'+str(width)+'f')
        first=unpack.unpack(f.read(width*4))
        f.seek(offset)
        return {i for i in range(32000) if math.dist(first,unpack.unpack(f.read(width*4)))<1.e-4}
root=Path(sys.argv[1])
a=near(root/'stories15M.bin',28,288)
b=near('cache/tinyllamas-input.tensor',0,768)
assert len(a)==len(b)==16938
def digest(ids):
    return hashlib.sha256(b''.join(struct.pack('<H',i) for i in sorted(ids))).hexdigest()
summary={'intersection':len(a&b),'different_ids':len(a^b),'stories15M_group_sha256':digest(a),'stories110M_group_sha256':digest(b)}
for key,file in [('holdout',root/'holdout.txt'),('fresh',Path('cache/fresh.txt'))]:
    ids=list(map(int,file.read_text().split()))
    summary[key]={'targets':len(ids),'targets_in_group':sum(i in a for i in ids),'unique_ids':len(set(ids))}
summary['start_marker_in_group']=1 in a
Path('results/group_check.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary))
out=[]
for r in csv.DictReader(open('results/rows.csv')):
    n=int(r['rows']);d=int(r['width']);saved=int(r['greedy_redundant']);rowbytes=d+4
    idx=2 if n-saved<=65536 else 4
    dense=n*rowbytes
    mapped=(n-saved)*rowbytes+n*idx
    out.append(dict(model=r['model'],role=r['role'],dense_q8_bytes=dense,shared_q8_bytes=mapped,index_bytes=n*idx,saved_bytes=dense-mapped,net_pct=(dense-mapped)*100/dense))
with open('results/map_cost.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
