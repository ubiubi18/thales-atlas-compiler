"""Choose fresh prefixes after excluding every prior AY prompt and filter window."""
from pathlib import Path
import numpy as np
from prepare import INPUTS, digest

for name in ('counts.txt', 'replicate.u16'):
    if digest(name) != INPUTS[name]:
        raise ValueError('input digest')
freq = np.loadtxt('counts.txt', dtype='i4')
rows = np.fromfile('replicate.u16', '<u2').reshape(512, 64)
seen = set()
for filename in ('prompts.u16', 'views.u16'):
    seen.update(map(tuple, np.fromfile(filename, '<u2').reshape(17, 12)[:, 1:]))
seen.update(map(tuple, np.fromfile('probe.u16', '<u2').reshape(32, 32)[:, :11]))
groups = [[], []]
for i in np.random.default_rng(1285).permutation(len(rows)):
    key = tuple(rows[i, :11])
    if key not in seen:
        seen.add(key)
        groups[int((freq[rows[i, :11]] == 0).any())].append(i)
if min(map(len, groups)) < 18:
    raise ValueError('need 18 distinct prefixes per group')
chosen = np.asarray([g[:18] for g in groups]).T.ravel()
rows[chosen, :32].copy().tofile('weighting.u16')
Path('weighting.sha256').write_text(digest('weighting.u16') + '  weighting.u16\n')
