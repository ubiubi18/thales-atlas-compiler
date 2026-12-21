"""Fixed grids with 256 exact integer triples. No floating-point decoding."""
from functools import lru_cache
from pathlib import Path
from itertools import permutations
from math import gcd,isqrt
from layers import BASE,FIXED

NAMES={8:"outward",9:"six",10:"six18",11:"linear32",12:"power32",13:"rebalanced"}
# One shared set of integer constants for the Python and Apple Silicon readers.
GRIDS={14:"one129",15:"two63",16:"grid18",17:"one_pos",18:"two_pos",19:"grid_pos",
       20:"one_fit",21:"two_fit",22:"chord",23:"cart_fit",24:"chord_pos",25:"cart_fit_pos"}
NAMES.update(GRIDS)
AXES=tuple(permutations((1,2,3)))
ANGULAR=tuple(BASE[j] for j in (0,3,4,6,9,7,1,2,5,8,10,11))
GROUPS={
    9: (ANGULAR[:6],(2,4,6,8,10,12)),
    10: (tuple(permutations((2,3,6))),(1,2,3,6,12,18)),
    11: (AXES,(2,8,14,20,26,32)),
    12: (AXES,(1,2,4,8,16,32)),
    13: (ANGULAR,(2,4,6,8,10,12)),
}


def allocation(mode):
    return (1,2,3,6,8,12) if mode==13 else (5,5,5,5,6,6)


@lru_cache(maxsize=1)
def grid_tables():
    tables={}
    for line in Path(__file__).with_name("grid_tables.inc").read_text().splitlines():
        mode,pos,*xyz=map(int,line.rstrip(",").split(","))
        if mode not in GRIDS or pos not in range(5) or (mode,pos) in tables or len(xyz)!=96:
            raise ValueError("Invalid grid table")
        shapes=tuple(zip(xyz[::3],xyz[1::3],xyz[2::3]))
        if min(xyz)<1 or max(xyz)>127 or len(set(shapes))!=32:
            raise ValueError("Invalid grid coordinates")
        tables[mode,pos]=shapes
    return tables


def shapes(mode,position):
    if mode in GRIDS:
        tables=grid_tables()
        # Position 4 marks a table shared across the four recent slots.
        return tables[mode,4] if (mode,4) in tables else tables[mode,position]
    if mode==8:
        return [tuple(x*(4 if position<2 else 5) for x in xyz) for xyz in FIXED[5]]
    directions,steps=GROUPS[mode]
    return [tuple(v*k for v in vector) for k,n in zip(steps,allocation(mode))
            for vector in directions[:n]]


def words(mode,position):
    return [tuple(-t if sign&(4>>i) else t for i,t in enumerate(xyz))
            for xyz in shapes(mode,position) for sign in range(8)]


def check(mode):
    rows=[]
    for j in range(4):
        v=words(mode,j)
        lookup={triple:i for i,triple in enumerate(v)}
        assert len(lookup)==256 and max(abs(t) for x in v for t in x)<=127
        assert bytes(lookup[t] for t in v)==bytes(range(256))
        radii=sorted(set(sum(t*t for t in x) for x in v))
        if mode in GRIDS:
            expected={14:1,15:2,16:15,17:1,18:2,19:15,20:1,21:2,22:31,23:20,25:20}
            assert len(radii)==((32,32,32,28)[j] if mode==24 else expected[mode])
        else:
            assert len(radii)==(3 if mode==8 else 6)
        for a,b,c in v:
            r2=a*a+b*b+c*c
            assert a*a-r2+b*b+c*c==0
        rays=set(tuple(t//gcd(*x) for t in x) for x in v)
        rows.append(dict(squared_radii=radii,integer_radii=all(isqrt(x)**2==x for x in radii),
                         codes=len(v),directions=len(rays),example=v[75]))
    return rows


def normalized(data):
    # For the existing mixed packet reader, replace only the 8192 new codes by zero gains.
    if len(data)!=34427 or data[:4]!=b"TLY1" or data[4] not in NAMES:
        raise ValueError("Invalid scaled model")
    return b"TMX1\x02"+data[5:17529]+bytes([32,8,130])*6144+data[25721:]


def expand_packet(data):
    from restore import expand, START
    full=bytearray(expand(normalized(data)))
    tables=[[bytes(t&255 for t in xyz) for xyz in words(data[4],j)] for j in range(4)]
    for i,code in enumerate(data[17529:25721]):
        off=START+(i//64)*768+576+3*(i%64)
        full[off:off+3]=tables[(i//16)%4][code]
    return bytes(full)
