"""Join paired training, native and external scores with the earlier grid control."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
SEEDS = (801,802,803,1401,1402,1403,1404,1405)


def read(path):
    return json.loads(path.read_bytes())


def rows(directory):
    native = read(directory/'native.json')
    poems = read(directory/'sonnets.json')
    trained = read(directory/'training.json')
    assert len(trained) == native['models'] == len(poems['models'])
    assert sum(r['checked'] for r in trained) == native['scores']
    external = {(r['name'],r['seed']):r for r in poems['models']}
    assert len(external) == len(trained)
    with (ROOT/'recorded'/'per-seed.csv').open() as f:
        baseline = {(r['model'],int(r['seed'])):float(r['bpc']) for r in csv.DictReader(f)}
    index = {(r['name'],r['seed']):r for r in trained}
    assert sorted(index) == sorted(external)
    names = list(dict.fromkeys(r['name'] for r in trained))
    assert set(index) == {(m,s) for s in SEEDS for m in names}
    for seed in SEEDS:
        for name in names:
            r = index[name,seed]
            e = external[name,seed]
            assert e['archive_sha256'] == r['archive_sha256']
            assert r['split'] == ('suffix' if seed<1000 else 'prefix')
            assert r['checked'] == 65*r['total'] and r['total'] == r['test']-16
            assert len(r['changes']) == 5 and all(sum(x)==2048 for x in r['layer_counts'])
            speed = None
            if name in native['sampled_order']:
                i = native['sampled_order'].index(name)
                times = native['ns_per_character'][str(seed)]
                assert len(times) == native['trials']
                speed = median(t[i] for t in times)
            row = dict(model=name, split=r['split'], seed=seed, bpc=r['bpc'],
                       accuracy=r['correct']/r['total'], archive_bytes=r['archive_bytes'],
                       old_grid_delta=r['bpc']-baseline['grid332',seed],
                       sonnets_bpc=e['bpc'], sonnets_accuracy=e['correct']/poems['targets'],
                       last_step_changes=r['changes'][-1], fast_sampled_ns=speed,
                       centered_columns=r['centered_columns'], max_span=r['max_span'],
                       packet_setup_us=r['packet_setup_ns']/1000, archive_setup_us=r['archive_setup_ns']/1000,
                       checked=r['checked'], archive_sha256=r['archive_sha256'])
            for ref in ('grid16','grid18','grid_pos','cart_fit','cart_fit_pos'):
                row['delta_'+ref] = r['bpc']-index[ref,seed]['bpc']
                row['sonnets_delta_'+ref] = e['bpc']-external[ref,seed]['bpc']
            yield row


def summary(data):
    for name in dict.fromkeys(r['model'] for r in data):
        rr = [r for r in data if r['model']==name]
        def avg(key, split=None):
            return mean(r[key] for r in rr if split is None or r['split']==split)
        row = dict(model=name, suffix_bpc=avg('bpc','suffix'), prefix_bpc=avg('bpc','prefix'),
                   mean_bpc=avg('bpc'), accuracy=avg('accuracy'),
                   median_archive_bytes=median(r['archive_bytes'] for r in rr),
                   sonnets_bpc=avg('sonnets_bpc'), sonnets_accuracy=avg('sonnets_accuracy'),
                   median_last_step_changes=median(r['last_step_changes'] for r in rr),
                   models_needing_centering=sum(r['centered_columns']>0 for r in rr),
                   median_packet_setup_us=median(r['packet_setup_us'] for r in rr),
                   median_archive_setup_us=median(r['archive_setup_us'] for r in rr))
        speed = [r['fast_sampled_ns'] for r in rr if r['fast_sampled_ns'] is not None]
        row['median_fast_sampled_ns'] = median(speed) if speed else None
        for key in ('old_grid_delta','delta_grid16','delta_grid18','delta_grid_pos',
                    'delta_cart_fit','delta_cart_fit_pos','sonnets_delta_grid16',
                    'sonnets_delta_grid18','sonnets_delta_grid_pos','sonnets_delta_cart_fit',
                    'sonnets_delta_cart_fit_pos'):
            row[key] = avg(key)
            row[key+'_wins'] = sum(r[key]<0 for r in rr)
        yield row


def write_csv(path, data):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='Summarize locally retrained checkpoints')
    parser.add_argument('--write', action='store_true', help='Write the two CSV files to results/grids')
    args = parser.parse_args()
    directory = ROOT/'results'/'grids' if args.live else ROOT/'grids'
    if not args.live:
        for path, digest in read(directory/'sources.json').items():
            if sha256((ROOT/path).read_bytes()).hexdigest() != digest:
                raise ValueError(f'{path} changed since the grid study')
    data = list(rows(directory))
    result = list(summary(data))
    if args.write:
        dest = ROOT/'results'/'grids'
        dest.mkdir(exist_ok=True,parents=True)
        write_csv(dest/'per-seed.csv', data)
        write_csv(dest/'comparison.csv', result)
    print(len(data), 'models,', sum(r['checked'] for r in data), 'held-out integer scores')
    print('model suffix prefix sonnets archive_bytes wins_vs_grid18')
    for r in result:
        print(r['model'], *(round(r[k],6) for k in ('suffix_bpc','prefix_bpc','sonnets_bpc')),
              r['median_archive_bytes'], r['delta_grid18_wins'])
