"""Exact concentric cuboids. A byte chooses a base, an outer scale, three stretches and three signs."""
import itertools
import json
from math import gcd, isqrt
from pathlib import Path

# Inner and outer choices per axis, then the common projection multiplier.
CONFIG = {1:(1,2,3), 2:(1,3,2), 3:(2,3,2)}
NAMES = ("", "double", "triple", "two-or-three", "radial2", "radial3", "axis3", "grid332")
MODES = range(1,len(NAMES))
# Twelve positive integer shapes fit the sphere of radius nine.
BASE = ((1,4,8),(1,8,4),(4,1,8),(4,8,1),(8,1,4),(8,4,1),
        (3,6,6),(6,3,6),(4,4,7),(4,7,4),(6,6,3),(7,4,4))
EXTRA = ((2,7,26),(2,26,7),(7,2,26),(7,26,2),(26,2,7),(26,7,2),(10,23,10),(10,10,23))
OUTER = tuple(tuple(3*t for t in xyz) for xyz in BASE)
FIXED = {
    4: BASE + OUTER + EXTRA,
    5: BASE[:10] + tuple(tuple(2*t for t in xyz) for xyz in BASE[:10]) + OUTER,
    6: tuple(itertools.product((9,18,27),repeat=3)),
    # Ordinary 3/3/2-bit Cartesian grid at the same byte rate as the layered codes.
    7: tuple(itertools.product((4,12,20,28),(4,12,20,28),(8,24))),
}


def corner(code, mode):
    if not 0 <= code < (216 if mode==6 else 256):
        raise ValueError("Expected a valid byte for this geometry")
    if mode in FIXED:
        return tuple(-t if code & (4>>i) else t for i,t in enumerate(FIXED[mode][code>>3]))
    lo, hi, outer = CONFIG[mode]
    scale = (5 if code & 128 else 3) * (outer if code & 64 else 1)
    return tuple((-1 if code & (1<<k) else 1) * scale *
                 (hi if code & (8<<k) else lo) for k in (2,1,0))


def book(mode):
    # All four recent positions use the same fixed shapes. No stored codebook.
    if mode in FIXED:
        return bytes(x for xyz in FIXED[mode] for x in xyz)
    return bytes(x for index in range(0,256,8) for x in corner(index, mode))


def recover(v, mode):
    """Infer the layer from magnitudes, without knowing the saved byte."""
    if mode in FIXED:
        shape = FIXED[mode].index(tuple(abs(t) for t in v))
        return (shape<<3) | sum((t<0)<<k for t,k in zip(v,(2,1,0)))
    lo, hi, outer = CONFIG[mode]
    if len(v)==3:
        for i,j in itertools.product(range(2),repeat=2):
            scale = (3+2*i)*outer**j
            if all(abs(t) in (lo*scale,hi*scale) for t in v):
                mask = sum((abs(t)==hi*scale)<<k for t,k in zip(v,(2,1,0)))
                sign = sum((t<0)<<k for t,k in zip(v,(2,1,0)))
                return (i<<7)|(j<<6)|(mask<<3)|sign
    raise ValueError("Triple outside this layered alphabet")


def direction(v):
    divisor = gcd(*v)
    return tuple(t//divisor for t in v)


def check(mode):
    count = 216 if mode==6 else 256
    words = [corner(i,mode) for i in range(count)]
    assert len(set(words))==count and max(abs(x) for v in words for x in v)<=31
    assert bytes(recover(w,mode) for w in words)==bytes(range(count))
    assert book(mode)==bytes(t for v in words[::8] for t in v)
    radii = [sum(t*t for t in w) for w in words]
    for i, (w, r2) in enumerate(zip(words,radii)):
        # (P-A) dot (P-B) for diameter endpoints (-sqrt(r2),0,0), (+sqrt(r2),0,0).
        a,b,c = w
        assert (a*a-r2)+b*b+c*c==0
        if mode in CONFIG and not i&64:
            assert words[i|64]==tuple(t*CONFIG[mode][2] for t in w)
        for k in (1,2,4):
            assert sum(t!=s for t,s in zip(w,words[i^k]))==1
    rays = {direction(w) for w in words}
    if mode in CONFIG:
        assert len(rays)==56
    if mode in (4,5):
        assert set(radii)==({81,729} if mode==4 else {81,324,729})
    if mode==5:
        for i in range(80):
            assert words[i+80]==tuple(2*t for t in words[i])
            assert words[i+160]==tuple(3*t for t in words[i])
    return dict(mode=NAMES[mode], factors=CONFIG.get(mode), codes=len(set(words)),reserved=256-count,
                directions=len(rays), squared_radii=sorted(set(radii)),
                integer_radius_codes=sum(isqrt(s)**2==s for s in radii),
                example_01001011=words[75],
                example_outer_partner=words[75^64] if mode in CONFIG else None)


if __name__=="__main__":
    result = [check(mode) for mode in MODES]
    out = Path(__file__).resolve().parent/"results"
    out.mkdir(exist_ok=True)
    (out/"layers.json").write_text(json.dumps(result,indent=2)+"\n")
    for item in result:
        print(item)
