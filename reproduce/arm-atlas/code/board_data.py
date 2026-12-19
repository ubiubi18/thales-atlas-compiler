"""Independent integer reference and test inputs. Uses only the Python standard library."""
import json
import random

MAPS = ((64,192), (64,64), (64,128), (128,64))*2
PATHS = ('original', 'reuse', 'receiver')
TARGETS = PATHS + ('packed',)
AXES = ((16384,0), (15124,6302), (11585,11585), (6302,15124))


def signed(x, bits):
    return (x ^ (1 << (bits-1))) - (1 << (bits-1))


def project(x):
    magnitude = (abs(x) + 32) // 64
    return -magnitude if x < 0 else magnitude


def reference(weights, gains, vectors):
    """Compute each four-quarter-turn projection with Python integers."""
    results = []
    offset = 0
    for (n, rows), vector in zip(MAPS, vectors, strict=True):
        assert len(vector) == n
        y = []
        for _ in range(rows//16):
            accum = [0]*16
            for j in range(0,n,2):
                x0, x1 = signed(vector[j],8), signed(vector[j+1],8)
                word = weights[offset]
                offset += 1
                a,b = AXES[word >> 144]
                directions = project(a*x0+b*x1), project(a*x1-b*x0)
                for k in range(16):
                    coefficient = signed((word >> (8*k)) & 255, 8)
                    accum[k] += coefficient * directions[(word >> (128+k)) & 1]
            y.extend(accum)
        results.extend(y)
    assert offset==len(weights)==2048 and len(gains)==len(results)==896
    return [v*g for v,g in zip(results,gains)]


def synthetic():
    # Entirely generated, including extreme signed bytes and unsigned gains.
    rng = random.Random(1837)
    weights = [rng.getrandbits(146) for _ in range(2048)]
    gains = [1,65535] + [rng.randrange(1,65536) for _ in range(894)]
    trials = []
    for trial in range(3):
        vec = []
        for n,_ in MAPS:
            if trial==0:
                x = bytes(rng.randrange(256) for _ in range(n))
            elif trial==1:
                x = bytes((128,127,255,1,0,127,128,255))*(n//8)
            else:
                x = bytes(n)
            vec.append(x)
        trials.append((vec,reference(weights,gains,vec)))
    return weights,gains,trials


def captured(path):
    """Read the three AM replays without exporting their contents."""
    data = json.loads(path.read_bytes())
    weights = data['weights']
    gains = [i for w in data['gains'] for i in (w & 65535, w >> 16)]
    assert len(weights)==2048 and all(0 <= w < 1<<146 for w in weights)
    assert len(gains)==896 and all(0 < g < 65536 for g in gains)
    trials = []
    for t in data['trials']:
        packed = b''.join(x.to_bytes(2,'little') for x in t['inputs'])
        vec,offset = [],0
        for n,rows in MAPS:
            x = packed[offset:offset+n]
            end = offset+n*(rows//16)
            assert packed[offset:end] == x*(rows//16)
            vec.append(x)
            offset = end
        assert offset==len(packed) and reference(weights,gains,vec)==t['outputs']
        trials.append((vec,t['outputs']))
    assert len(trials)==3
    return weights,gains,trials


def unpack(data, width, count):
    if len(data)*8 != count*width:
        raise ValueError('bad result length')
    values = []
    size = width//2
    mask = (1 << width)-1
    for start in range(0,len(data),size):
        group = int.from_bytes(data[start:start+size], 'little')
        values.extend(signed((group >> (k*width)) & mask, width) for k in range(4))
    return values


def unpack_packed(data, rows):
    """Decode one 30-bit matrix, including the original full-size fallback."""
    raw = rows*30//8
    groups = rows//16
    pos = (groups*5+7)//8
    if len(data)==raw:
        return unpack(data,30,rows)
    if len(data)<pos or len(data)>raw:
        raise ValueError('invalid packed response length')
    tags = int.from_bytes(data[:pos],'little')
    if tags >> (groups*5):
        raise ValueError('nonzero width padding')
    values = []
    for _ in range(groups):
        width = tags & 31
        tags >>= 5
        end = pos+2*width
        if not 1<=width<=30 or end>len(data):
            raise ValueError('invalid result width or truncated tile')
        group = int.from_bytes(data[pos:end],'little')
        mask = (1<<width)-1
        values.extend(signed((group >> (k*width)) & mask,width) for k in range(16))
        pos = end
    if pos!=len(data):
        raise ValueError('trailing response bytes')
    return values
