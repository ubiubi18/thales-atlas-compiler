"""A six-word line-ending language model trained on the twelve supplied couplets.

One shared direction per active pair of cues, plus a two-word phrase feature.
The count rules and feature strengths are chosen for a transparent example.
No external packages, no hidden training text. Python 3.10+.
"""
import json, re, sys, struct
from collections import defaultdict
from pathlib import Path
from math import gcd, hypot
ROOT=Path(__file__).parent
WORDS=['sight','night','light','way','day','play']
PROMPTS=[
    ('The moon is up, the stars are bright.', 'I close my eyes and say good'),
    ('The moon is up, the stars are bright.', 'I reach across and dim the'),
    ('The moon is up, the stars are bright.', 'A little owl flies out of'),
    ('The sun is out. The clouds drift away.', 'We take our toys outside to'),
]
def words(s):return re.findall("[a-z]+",s.lower())
def features(first):
    tokens=words(first)
    return [sum(t in ['star','stars','moon'] for t in tokens),
            int(tokens[-1].endswith(('ight','ite'))),
            sum(t in ['sun','cloud','clouds'] for t in tokens),
            int(tokens[-1].endswith('ay'))]
def train():
    rows=[[0]*4 for _ in WORDS]; context=defaultdict(list)
    for line in (ROOT/'poems.tsv').read_text().splitlines():
        first,second=line.split('\t')
        z=features(first); last=words(second)
        k=WORDS.index(last[-1])
        for j,c in enumerate(z):rows[k][j]+=(3 if j%2==0 else 4)*c
        context[' '.join(last[-3:-1])].append(k)
    # A two-word phrase that appears immediately before an ending adds 25.
    routes=[]
    for row in rows:
        active=[j for j in (0,2) if row[j] or row[j+1]]
        if len(active)!=1:raise ValueError('This teaching corpus uses one family per ending')
        j=active[0]; a,b=row[j:j+2]
        size=gcd(a,b)
        direction=[a//size,b//size]
        routes.append(dict(offset=j,pair=direction,copies=size,length=hypot(a,b)))
    return dict(words=WORDS,weights=rows,context=dict(context),bonus=25,routes=routes)
def infer(m,first,second):
    z=features(first)
    phrase=' '.join(words(second)[-2:])
    learned=m['context'].get(phrase,[])
    direct=[sum(a*b for a,b in zip(w,z)) for w in m['weights']]
    cache={}; shared=[]
    for route in m['routes']:
        j=route['offset']
        a,b=route['pair']
        key=(j,a,b)
        # Keep whole numbers. (3x+4y)/5 times 5, 10 or 15 is exactly
        # (3x+4y) times 1, 2 or 3. The length 5 cancels out.
        if key not in cache:cache[key]=z[j]*a+z[j+1]*b
        shared.append(cache[key]*route['copies'])
    assert shared==direct
    bonus=[m['bonus'] if j in learned else 0 for j in range(len(WORDS))]
    score=[s+b for s,b in zip(shared,bonus)]
    # Add one count per word before normalizing so an unseen cue is well-defined.
    probs=[(s+1)/(sum(score)+len(score)) for s in score]
    top=WORDS[score.index(max(score))]
    return dict(first=first,second=second,cues=z,phrase=phrase,base=shared,bonus=bonus,
                scores=score,probabilities=probs,choice=top)
if __name__=='__main__':
    m=train()
    demo=[infer(m,*pair) for pair in PROMPTS]
    if len(sys.argv)==3:
        print(json.dumps(infer(m,*sys.argv[1:]),indent=2))
    else:
        for d in demo:
            print(d['first'],d['second'],d['choice'],d['scores'])
        gold=['sight','night','light','way','day','play']
        assert all(gold[d['scores'].index(max(d['scores']))]==d['choice'] for d in demo)
        assert [x['choice'] for x in demo]==['night','light','sight','play']
        assert [r['pair'] for r in m['routes']]==[[3,4]]*6
        (ROOT/'trained.json').write_text(json.dumps(dict(**m,demo=demo),indent=2)+'\n')
        rows=[n for row in m['weights'] for n in row]
        (ROOT/'weights.i32').write_bytes(struct.pack('<24i',*rows))
