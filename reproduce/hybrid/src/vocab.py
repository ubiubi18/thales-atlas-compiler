"""ASCII tokenization for the embedded TinyStories vocabulary."""
import struct
from io import BytesIO

def vocab(data):
    items=[]
    scores=[]
    with BytesIO(data) as src:
        src.read(4)
        for _ in range(32000):
            score,n=struct.unpack('<fi',src.read(8))
            items.append(src.read(n))
            scores.append(score)
    bytoken={tok:i for i,tok in enumerate(items)}
    def tokenize(text):
        original=b' '+text.encode('ascii')
        tokens=[bytoken.get(bytes([b]),b+3) for b in original]
        while True:
            best=-float('inf')
            where=None
            for i,(l,r) in enumerate(zip(tokens,tokens[1:])):
                ix=bytoken.get(items[l]+items[r])
                if ix is not None and scores[ix]>best:
                    best,where,value=scores[ix],i,ix
            if where is None:
                break
            tokens[where:where+2]=[value]
        assert b''.join(bytes([i-3]) if 3<=i<259 else items[i] for i in tokens)==original
        return tokens
    return items,tokenize
