"""Fixed grids fitted to a synthetic weight distribution, with matched controls."""
from functools import lru_cache
from itertools import product

import numpy as np

from cuboids import shape_book


def points(radius):
    a,b = np.mgrid[1:128,1:128]
    c = np.sqrt(np.maximum(radius**2 - a*a - b*b, 0)).astype(int)
    ok = (c>0) & (c<=127) & (a*a+b*b+c*c == radius**2)
    return np.stack((a[ok],b[ok],c[ok]),axis=1)


@lru_cache(maxsize=1)
def chords():
    """Enumerate positive A-B vectors and retain both endpoints as witnesses."""
    shapes = points(117)
    flips = np.array(list(product((-1,1), repeat=3)))
    ends = (shapes[:,None,:]*flips).reshape(-1,3)
    diff = shapes[:,None,:] - ends
    i,j = np.nonzero(np.all((np.abs(diff)<=127) & (diff!=0), axis=-1))
    v = diff[i,j]
    pool, which = np.unique(abs(v), axis=0, return_index=True)
    orientation = np.sign(v[which])
    starts = shapes[i[which]] * orientation
    stops = ends[j[which]] * orientation
    assert np.array_equal(starts-stops, pool)
    assert np.all((starts**2).sum(1)==117**2) and np.all((stops**2).sum(1)==117**2)
    return pool, starts, stops


def cartesian(samples):
    x = samples.ravel()
    def levels(n):
        values = np.linspace(0,128,n,endpoint=False) + 64/n
        for _ in range(10):
            labels = np.abs(x[:,None]-values).argmin(axis=1)
            values = np.bincount(labels,weights=x) / np.bincount(labels)
        return values.round().astype(int)
    xy = levels(4)
    return np.array(list(product(xy,xy,levels(2))))


@lru_cache(maxsize=None)
def fitted(name):
    # The same seeded magnitudes for every geometry. The one- and two-centre
    # radial optima on this synthetic sample are 108.98 and 71.19 / 148.44.
    x = abs(np.random.default_rng(2026).standard_normal((4,4096,3)))
    x = np.minimum(x*np.array([45,65,84,108])[:,None,None],127)
    if not name.endswith('_pos'):
        x = x.reshape(1,-1,3)
    if name.startswith('cart_fit'):
        rows = [cartesian(sample) for sample in x]
    else:
        if name.startswith('chord'):
            pool = chords()[0]
        elif name == 'one_fit':
            pool = points(109)
        elif name == 'two_fit':
            pool = np.vstack((points(71),points(147)))
        else:
            raise ValueError(f'Unknown fitted grid {name}')
        rows = [shape_book(sample,pool) for sample in x]
    return np.stack(rows if len(rows)==4 else rows*4).astype(int)
