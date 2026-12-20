"""Lossless 3D Thales codes. The main 127-diameter alphabet fits exactly one byte."""
from itertools import product
import json
from math import isqrt
from pathlib import Path


def cuboids(n):
    if n < 3 or n%2==0:
        raise ValueError("This format uses a positive odd diameter")
    result=[]
    for x in range(1,(n+1)//2):
        r=x*(n-x)
        for y in range(isqrt(r)+1):
            z=isqrt(r-y*y)
            # If y=0, combine the two axis pairs into one rotated square.
            if z and y*y+z*z==r:
                result.append((x,y,z))
    return result


def vertex(n, box, signs):
    """Twice the vector from the centre. Bits 2,1,0 flip three box edges."""
    x,y,z=box
    a,b,c=(1-2*((signs>>shift)&1) for shift in (2,1,0))
    if y:
        return (a*(n-2*x), 2*b*y, 2*c*z)
    return (a*(n-2*x), (b+c)*z, (b-c)*z)


def alphabet(n=127):
    return [vertex(n,b,s) for b in cuboids(n) for s in range(8)]


def thales_point(n,v):
    a,b,c=v
    return ((n+a)//2,b//2,c//2)


CODEBOOK=tuple(alphabet())
REVERSE={v:i for i,v in enumerate(CODEBOOK)}
assert len(REVERSE)==len(CODEBOOK)==256


def encode(triples):
    """Fail on any out-of-alphabet triple instead of silently quantizing it."""
    try:
        return bytes(REVERSE[tuple(v)] for v in triples)
    except KeyError as e:
        raise ValueError(f"No exact 8-bit sphere code for {e.args[0]}") from None


def decode(data):
    return [CODEBOOK[k] for k in data]


def check(n):
    # Independent enumeration by the two transverse coordinates, including signs.
    truth=set()
    radius=n//2
    for y,z in product(range(-radius,radius+1),repeat=2):
        rem=n*n-4*(y*y+z*z)
        if rem<=0 or (not y and not z):
            continue
        a=isqrt(rem)
        if a*a==rem:
            truth.update([(a,2*y,2*z),(-a,2*y,2*z)])
    boxes=cuboids(n)
    words=alphabet(n)
    assert len(words)==len(truth) and set(words)==truth
    lookup={w:i for i,w in enumerate(words)}
    for index,v in enumerate(words):
        x,y,z=thales_point(n,v)
        assert 0<x<n and y*y+z*z==x*(n-x)
        assert sum(t*t for t in v)==n*n and lookup[v]==index
    for k in range(0,len(words),8):
        edges=[tuple(a-b for a,b in zip(words[k+i],words[k])) for i in (4,2,1)]
        assert all(any(e) for e in edges)
        assert all(sum(a*b for a,b in zip(edges[i],edges[j]))==0
                   for i in range(3) for j in range(i))
    return dict(diameter=n,circle=sum(v[2]==0 for v in words),sphere=len(words),
                boxes=len(boxes),rotated=sum(y==0 for x,y,z in boxes),
                bits=(len(words)-1).bit_length(),exact_power_of_two=len(words).bit_count()==1)


if __name__=="__main__":
    results=Path(__file__).resolve().parent/"results"
    results.mkdir(exist_ok=True)
    records=[check(n) for n in (3,7,9,31,33,127,1025)]
    assert all(r["exact_power_of_two"] for r in records)
    assert [r["bits"] for r in records]==[3,4,5,6,7,8,11]
    assert encode(decode(bytes(range(256))))==bytes(range(256))
    try:
        encode([(0,0,0)])
    except ValueError:
        pass
    else:
        raise AssertionError("Off-sphere triple accepted")
    rows=["bits,box,signs,x,y,z,weight_a,weight_b,weight_c"]
    for i,v in enumerate(CODEBOOK):
        p=thales_point(127,v)
        rows.append(",".join(map(str,[f"{i:08b}",i>>3,f"{i&7:03b}",*p,*v])))
    (results/"sphere8.csv").write_text("\n".join(rows)+"\n")
    (results/"sphere.json").write_text(json.dumps(records,indent=2)+"\n")
    print(records)
    print(rows[76])
