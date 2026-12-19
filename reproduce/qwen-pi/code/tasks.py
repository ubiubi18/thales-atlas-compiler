"""One-digit completion tasks, fixed before fitting. No reversed pair leakage."""
import random
from pathlib import Path

rng = random.Random(190612)
pool = [
    [(f"{a}+{b}=",a+b) for a in range(10) for b in range(a,10-a)],
    [(f"{a+b}-{b}=",a) for a in range(10) for b in range(1,10)],
    [(f"{a*b}/{b}=",a) for a in range(1,10) for b in range(2,10)],
    [(f"max({a},{b})=",b) if rng.getrandbits(1) else (f"max({b},{a})=",b)
        for a in range(10) for b in range(a+1,10)]
]
for items in pool:
    rng.shuffle(items)
    assert len(items) >= 24
for split, offset, count in [('train',0,16),('test',16,8)]:
    with Path(split+'.tsv').open('w') as f:
        for i in range(offset,offset+count):
            for task,items in enumerate(pool):
                prompt,label = items[i]
                print(task,prompt,label,sep='\t',file=f)
