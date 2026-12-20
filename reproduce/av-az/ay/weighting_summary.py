"""Summarize the matched-budget five-factor test. No input tensors required."""
import csv
from pathlib import Path

root = Path(__file__).parent / 'results'
rows = []
outcomes = {}
for host in ('m1', 'pi4'):
    with (root / (host + '-weighting.csv')).open() as f:
        data = list(csv.DictReader(f))
    if len(data) != 36 * 6:
        raise ValueError('incomplete panel')
    for method in ('shared', 'fixed4096', 'half', 'half512', 'sum', 'sum512'):
        group = [r for r in data if r['method'] == method]
        if [int(r['window']) for r in group] != list(range(36)):
            raise ValueError('window order or count')
        for r in group:
            key = (method, int(r['window']))
            z = tuple(int(r[k]) for k in ('matched_shared', 'vs_fixed_gained', 'vs_fixed_lost'))
            if (int(r['positions']) != 32 or int(r['head_ns']) <= 0 or
                    any(x < 0 or x > 32 for x in z) or outcomes.setdefault(key, z) != z):
                raise ValueError('invalid observations or different counts across hosts')
        for part in ('all', 'common', 'rare'):
            selected = [r for r in group if part == 'all' or r['stratum'] == part]
            totals = {k: sum(int(r[k]) for r in selected)
                      for k in ('positions', 'matched_shared', 'vs_fixed_gained', 'vs_fixed_lost')}
            if totals['positions'] != (1152 if part == 'all' else 576):
                raise ValueError('stratum size')
            cost = sum(int(r['head_ns']) for r in selected)/totals['positions']/1000
            rows.append(dict(host=host, method=method, sample=part, **totals, mean_us=round(cost, 4)))

with (root / 'weighting.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
