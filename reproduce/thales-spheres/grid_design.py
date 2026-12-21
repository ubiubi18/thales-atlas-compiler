"""Design integer sphere grids offline and stabilize the last two training epochs."""
from functools import lru_cache
from itertools import product
from math import ceil

import numpy as np
import torch

import cuboids
import language as lm
import layers


# Each positive coordinate triple admits eight signs. The entire vocabulary
# for one position therefore has 32 shapes, independent of the radius count.
SINGLE = ('one87', 'one108', 'one129')
DOUBLE = ('two57', 'two63', 'two75')
CARTESIAN = ('grid13', 'grid16', 'grid18')
POSITIONAL = ('one_pos', 'two_pos', 'grid_pos', 'two_split')
CHORD_CONTROLS = ('chord', 'cart_fit', 'chord_pos', 'cart_fit_pos')
FITTED = ('one_fit', 'two_fit') + CHORD_CONTROLS
CANDIDATES = SINGLE + DOUBLE + CARTESIAN + POSITIONAL + CHORD_CONTROLS


@lru_cache(maxsize=None)
def shell(radius, count):
    """Choose integer directions over the positive octant without seeing text."""
    a, b = np.mgrid[1:128, 1:128]
    c = np.sqrt(np.maximum(radius**2 - a*a - b*b, 0)).astype(int)
    ok = (c > 0) & (c <= 127) & (a*a + b*b + c*c == radius**2)
    pool = np.stack((a[ok], b[ok], c[ok]), axis=1)
    if len(pool) < count:
        raise ValueError(f'Only {len(pool)} integer shapes on radius {radius}')
    if len(pool) == count:
        return pool

    # Uniform height and a golden-angle sequence give equal-area targets.
    i = np.arange(4096) + .5
    z = i / len(i)
    rho = np.sqrt(1 - z*z)
    phi = np.pi/2 * (i * (5**.5 - 1)/2 % 1)
    targets = np.c_[rho*np.cos(phi), rho*np.sin(phi), z]
    dot = targets @ pool.astype(float).T
    # Greedy improvement in nearest cosine, followed by discrete Lloyd updates.
    best = np.zeros(len(i))
    indices = []
    for _ in range(count):
        j = np.maximum(dot - best[:, None], 0).sum(axis=0).argmax()
        indices.append(j)
        best = np.maximum(best, dot[:, j])
    for _ in range(10):
        labels = dot[:, indices].argmax(axis=1)
        update = [(targets[labels == k].sum(axis=0) @ pool.T).argmax() for k in range(count)]
        if indices == update:
            break
        indices = update
    if len(set(indices)) != count:
        raise ValueError('Two cells selected the same shape')
    return pool[indices]


def book(name):
    """Return all four position tables in actual int8 units."""
    def pair(inner, outer, n=10):
        return np.vstack((shell(inner, n), shell(outer, 32-n)))

    def grid(step):
        xy = np.arange(1, 8, 2) * step
        z = np.arange(2, 7, 4) * step
        return np.array(list(product(xy, xy, z)))

    if name in SINGLE:
        a = shell(int(name[3:]), 32)
    elif name in DOUBLE:
        a = pair(*{'two57':(57,129), 'two63':(63,141), 'two75':(75,153)}[name])
    elif name in CARTESIAN:
        a = grid(int(name[4:]))
    elif name == 'one_pos':
        a = np.stack([shell(r, 32) for r in (69,99,123,141)])
    elif name == 'two_pos':
        a = np.stack([pair(r, s) for r,s in ((45,99),(57,129),(75,141),(87,159))])
    elif name == 'grid_pos':
        a = np.stack([grid(s) for s in (10,14,16,18)])
    elif name == 'two_split':
        a = np.stack([pair(63, 141, n) for n in (20,13,9,6)])
    elif name in FITTED:
        from grid_fit import fitted
        a = fitted(name)
    elif name == 'radial2':
        a = 4 * np.asarray(layers.FIXED[4])
    elif name == 'redistributed':
        a = pair(36, 108, 12)
    else:
        raise ValueError(f'Unknown grid {name}')
    if a.ndim == 2:
        a = np.stack([a]*4)
    if a.shape != (4,32,3) or a.min() < 1 or a.max() > 127:
        raise ValueError('Invalid shape or signed byte range')
    return a


class Grid(cuboids.Palette):
    """Regularize changes to recent codes at training time only."""
    def __init__(self, name, n_train, stabilize=True):
        self.name = name
        self.book = book(name)
        self.centres = torch.tensor(self.book, dtype=torch.float32)
        self.cost = .5 * self.centres.square().sum(2)[:,None,:]
        self.steps = ceil((n_train - lm.C)/1024)
        self.stabilize = stabilize
        self.step = 0
        self.previous = None
        self.changes = []

    def calibrate(self, w):
        # The table remains fixed from the first update.
        pass

    def project(self, w):
        epoch = self.step / self.steps
        if self.stabilize and self.previous is not None:
            beta = min(.85, max(0, epoch - 3) * .65)
            w = w.lerp(self.previous, beta)
        # cuboids.Palette uses 1/64 units. Here a unit is 1/256.
        current = super().project(w*4) / 4
        if self.previous is not None and (self.step+1) % self.steps == 0:
            changed = (current != self.previous).reshape(lm.H,4,16,3).any(-1)
            self.changes.append(int(changed.sum()))
        self.previous = current
        self.step += 1
        return current


# Best mean validation loss within each shared family, plus the original
# Cartesian control, position-aware controls and training ablations.
FINAL = ('grid16', 'one129', 'two63', 'grid18', 'one_pos', 'two_pos', 'grid_pos',
         'radial2', 'one129_plain', 'two63_plain', 'grid18_plain', 'one_pos_plain') + FITTED


def native_tables():
    """Export integer constants once. Both decoders use the exact same bytes."""
    from scale_code import GRIDS
    for mode, name in GRIDS.items():
        a = book(name)
        rows = [(4, a[0])] if np.all(a == a[0]) else enumerate(a)
        for pos, row in rows:
            yield ','.join(map(str, (mode, pos, *row.ravel()))) + ','
