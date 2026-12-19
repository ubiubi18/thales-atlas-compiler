"""Choose the warm cache layout using only the isolated vocabulary replay."""
import csv
from pathlib import Path
from statistics import median

BATCHES = (1,4,8)
METHODS = ('native','row','joint2','joint4','joint8','panel4')


def choose(rows):
    picks = {}
    assert len(rows) == 105
    for b in BATCHES:
        active = ('native','row','panel4') if b == 1 else METHODS
        values = {name:[] for name in active}
        for r in range(-1,6):
            current = [x for x in rows if int(x['batch'])==b and int(x['round'])==r]
            assert sorted(x['method'] for x in current) == sorted(active)
            assert [int(x['order']) for x in current] == list(range(len(active)))
            for x in current:
                assert int(x['checked_outputs']) == b * int(x['rows']) == b * 151936
                assert int(x['weight_bytes']) == 106962944 and float(x['seconds'])>0
                if r>=0:
                    values[x['method']].append(float(x['seconds']))
        # At four inputs joint8 falls back to joint4. At one both layouts are single-row.
        eligible = {1:['row','panel4'],4:['joint2','joint4','panel4'],
                    8:['joint2','joint4','joint8','panel4']}[b]
        picks[b] = min(eligible, key=lambda k: median(values[k]))
    return picks


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('use ordinary Python')
    with Path('raw/au-screen.csv').open() as f:
        print(*choose(list(csv.DictReader(f))).values())
