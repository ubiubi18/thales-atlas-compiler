"""Recompute the AZ tables from the released measurements. No model needed."""
import csv
from collections import Counter
from pathlib import Path
from statistics import median, geometric_mean

ROOT = Path(__file__).parent / 'results'
SUFFIX = dict(raw='raw', zstd3='zst', ptwm='ptwm', wrap_ref='wrap',
              wrap_crc='wrap', wrap_single='wrap', wrap_split='wrap',
              wrap_four='wrap', wrap_4x2='wrap', tab_4x2='tab')
INDEXED = {'wrap_split', 'wrap_four', 'wrap_4x2', 'tab_4x2'}
FOLLOWUP = ('ptwm', 'wrap_ref', 'wrap_split', 'wrap_4x2', 'small_split', 'small_4x2',
            'loop_split', 'combined_split')


def read(name):
    with (ROOT / (name + '.csv')).open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with (ROOT / (name + '.csv')).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def panel(prefix, methods, first):
    keys = read(prefix + '-indices')
    if len(first) != 18 or len(keys) != 18:
        raise ValueError('index count')
    for i, (a, b) in enumerate(zip(first, keys, strict=True)):
        if (int(b['index']) != i or int(b['bytes']) != 68 or int(b['build_ns']) <= 0
                or a['sha256'] != b['sha256']):
            raise ValueError('index mismatch')
    observed = read(prefix + '-loads')
    shape = {(i, j) for i in range(18) for j in range(len(methods)//2)}
    if len(observed) != len(methods)*len(shape):
        raise ValueError('incomplete observations')
    times = {}
    for m in methods:
        series = [r for r in observed if r['method'] == m]
        counts = Counter(int(r['order']) for r in series)
        if counts != {k: 9 for k in range(len(methods))}:
            raise ValueError('unbalanced design')
        samples = {(int(r['index']), int(r['trial'])): int(r['total_ns']) for r in series}
        if samples.keys() != shape:
            raise ValueError('mismatched trials')
        if any(not (0 < int(r['read_ns']) < int(r['total_ns']) and int(r['verify_ns']) > 0)
               for r in series):
            raise ValueError('invalid timings')
        times[m] = samples
    return keys, observed, times


def main():
    packets = read('packets')
    if [int(r['index']) for r in packets] != list(range(18)):
        raise ValueError('incomplete manifest')
    first = read('m1-indices')
    follow = []
    intervals = []
    summary = []
    for host in ('m1', 'pi4'):
        keys, observed, times = panel(host, SUFFIX, first)
        sizes = {}
        for m, suffix in SUFFIX.items():
            series = [r for r in observed if r['method'] == m]
            samples = times[m]
            sizes[m] = [int(p[suffix]) + (int(k['bytes']) if m in INDEXED else 0)
                        for p, k in zip(packets, keys, strict=True)]
            size = sum(sizes[m])
            summary.append(dict(host=host, method=m, bytes=size,
                                bits_per_value=round(8*size/212336640, 6),
                                median_read_ms=round(median(int(r['read_ns']) for r in series)/1e6, 6),
                                median_ms=round(median(samples.values())/1e6, 6),
                                mean_18_loads_s=round(sum(samples.values())/5e9, 6)))
        for base, test in [('wrap_ref', 'wrap_crc'), ('wrap_crc', 'wrap_single'),
                           ('wrap_single', 'wrap_four'), ('wrap_split', 'wrap_4x2'),
                           ('wrap_ref', 'wrap_4x2'), ('ptwm', 'wrap_4x2'),
                           ('zstd3', 'wrap_4x2'), ('raw', 'wrap_4x2')]:
            ratios = [times[base][k]/times[test][k] for k in sorted(times[base])]
            delta_s = (sum(times[test].values()) - sum(times[base].values()))/5e9
            saved = sum(sizes[base]) - sum(sizes[test])
            crossover = round(saved/delta_s/1e6, 4) if saved > 0 and delta_s > 0 else ''
            intervals.append(dict(host=host, baseline=base, method=test,
                                  paired_speedup=round(geometric_mean(ratios), 6),
                                  faster_trials=sum(r > 1 for r in ratios),
                                  mean_extra_18_s=round(delta_s, 6), bytes_saved=saved,
                                  crossover_MB_s=crossover))
        print(host, 'offline index ms', round(median(int(r['build_ns']) for r in keys)/1e6, 3))
        _, _, extra = panel(host + '-followup', FOLLOWUP, first)
        for group in ('all18', 'other15'):
            ids = [k for k in sorted(extra['ptwm']) if group == 'all18' or k[0] not in {0, 3, 6}]
            for m, series in extra.items():
                sample = [series[k] for k in ids]
                row = dict(host=host, sample=group, method=m, trials=len(ids),
                           median_ms=round(median(sample)/1e6, 6))
                for base in ('wrap_ref', 'wrap_split', 'wrap_4x2', 'ptwm'):
                    ratios = [extra[base][k]/series[k] for k in ids]
                    row['speedup_vs_' + base] = round(geometric_mean(ratios), 6)
                    row['wins_vs_' + base] = sum(v > 1 for v in ratios)
                follow.append(row)
    write('followup', follow)
    write('summary', summary)
    write('paired', intervals)


if __name__ == '__main__':
    main()
