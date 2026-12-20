"""Select a margin and copy length on the Mac development panel, without test prompts."""
from pathlib import Path
import csv
import numpy as np
from common import write

MARGINS = (0.,.25,.5,.75,1.,1.25,1.5,2.,2.5,3.,4.)
LENGTHS = (1,2,3,4,5)

def load(name):
    with open(name+'.csv') as f:
        return list(csv.DictReader(f))

def main():
    data = load('development')
    if [(int(r['window']),int(r['position'])) for r in data] != [(w,p) for w in range(24) for p in range(32)]:
        raise ValueError('incomplete development data')
    for host in ('m1','pi4'):
        checks = load(host+'-check')
        if len(checks)!=16 or any(int(r['unequal']) or int(r['changed']) for r in checks):
            raise ValueError('inexact verifier')
    def med(k):
        return float(np.median([float(r[k]) for r in data]))
    # Conservative constant charge for a two-position call relative to one.
    pair = 1.35
    single = med('target_ms')
    def evaluate(mode,margin,length):
        calls = offered = hits = copies = bodies = 0
        cost = 0.
        for w in range(24):
            p = 0
            while p<32:
                calls += 1
                r = data[w*32+p]
                offer = hit = False
                if p+1<32:
                    if length and int(r['copy_len'])>=length:
                        offer,hit = True,int(r['copy_hit'])==1
                        copies += 1
                    elif mode!='copy':
                        bodies += 1
                        cost += (med_draft+med_view)/single
                        offer = float(r['trained_margin']) >= margin
                        hit = offer and int(r['trained_hit'])==1
                cost += pair if offer else 1
                offered += int(offer)
                hits += int(hit)
                p += 1 + int(hit)
        return dict(mode=mode,margin=margin,minimum_suffix=length,calls=calls,offered=offered,
                    matched=hits,copied=copies,draft_calls=bodies,estimated_cost=cost)
    med_draft,med_view = med('draft_ms'),med('trained_ms')
    rows = [evaluate('gate',g,0) for g in MARGINS]
    rows.extend(evaluate('copy',0.,c) for c in LENGTHS)
    rows.extend(evaluate('mix',g,c) for g in MARGINS for c in LENGTHS)
    frozen = [min((r for r in rows if r['mode']==k),key=lambda r:r['estimated_cost'])
              for k in ('gate','copy','mix')]
    write('selection.csv',rows)
    write('frozen.csv',frozen)
    write('profile.csv',[dict(positions=len(data),base=int(sum(int(r['base_hit']) for r in data)),
          learned=int(sum(int(r['trained_hit']) for r in data)),full=int(sum(int(r['full_hit']) for r in data)),
          median_draft_ms=med_draft,median_learned_ms=med_view,median_full_ms=med('full_ms'),
          median_target_ms=single,pair_ratio=pair)])
    Path('policy.txt').write_text('{} {} {} {}\n'.format(frozen[0]['margin'],frozen[1]['minimum_suffix'],
                         frozen[2]['margin'],frozen[2]['minimum_suffix']))

if __name__ == '__main__':
    main()
