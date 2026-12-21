"""Aggregate independent file checks and matched timings without pooling different seeds."""
import argparse
import csv
import io
from collections import defaultdict
import json
from statistics import median,mean
from study import HERE, OUT, SEEDS, V, checksum, verified

RECORDED = HERE / "recorded"

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

def write(name, rows, recorded):
    f = io.StringIO()
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    if recorded:
        assert f.getvalue() == (RECORDED / name).read_text(), name
    else:
        (OUT / name).write_text(f.getvalue())


def recorded_batches(experiment):
    """Expand paired elapsed times to the same per-trial format as the live runner."""
    checks = defaultdict(list)
    for row in read(RECORDED / f'{experiment}-checks.csv'):
        checks[row['fit'], row['seed']].append(row)
    trials = {}
    for row in read(RECORDED / f'{experiment}-trials.csv'):
        key = row['fit'], row['seed'], row['variant'], row['generation']
        count = int(row['characters'])
        assert count == (8192 if row['generation'] == 'fixed' else 4096)
        assert key not in trials
        trials[key] = [int(row[f'ns_{n}']) / count for n in range(1, 13)]
        assert min(trials[key]) > 0
    used = set()
    for (fit, seed), rows in checks.items():
        modes = ['sample', 'greedy']
        refs = ['dense', 'fast']
        if experiment != 'ablation':
            modes.append('fixed')
            if fit != 'base':
                refs.append('original')
        times = []
        for row in rows:
            for mode in modes:
                key = fit, seed, row['variant'], mode
                assert key not in used
                used.add(key)
                for i, elapsed in enumerate(trials[key]):
                    entry = dict(variant=row['variant'], trial=i, generation=mode, ns_char=elapsed)
                    for ref in refs:
                        baseline = fit, seed, ref, mode
                        entry['time_over_' + ref] = elapsed / trials[baseline][i]
                        if ref == 'original':
                            used.add(baseline)
                    times.append(entry)
        yield rows, times
    assert used == trials.keys()


def live_batches(tag, provenance, experiment):
    vdir, tdir = OUT / (tag + 'verify'), OUT / (tag + 'time')
    files = sorted(vdir.glob('*.csv'))
    assert files and {f.name for f in files} == {f.name for f in tdir.glob('*.csv')}
    meta = 'meta-paired.json' if tag else 'meta.json'
    a, b = [json.loads((d / meta).read_text()) for d in (vdir, tdir)]
    assert a['inputs'] == b['inputs'] and a.get('generated') == b.get('generated')
    for file, digest in b['inputs'].items():
        assert checksum((HERE / file).read_bytes()) == digest, file
    provenance[experiment] = b
    for f in files:
        yield read(f), read(tdir / f.name)


def check_auxiliary(directory, unique, plans):
    """Cross-check mapped files, prediction changes and the paired SSD trials."""
    ready = read(directory / 'ready.csv')
    expected = {(fit, seed) for fit, seed, _ in plans}
    for r in ready:
        key = r['model'], int(r['seed'])
        expected.remove(key)
        plan = plans[key[0], key[1], r['variant']]
        assert r['ram'] == plan['bytes'] and r['active_pages'] == plan['pages']
        assert r['archive'] == plan['archive'] and r['model_sha256'] == plan['dense_sha256']
        assert r['scores_sha256'] == plan['logits_sha256']
        assert int(r['scores']) == V * int(plan['targets'])
        assert int(r['file']) == int(r['ram']) + int(r['recovery_extra'])
        assert (int(r['rank']) == 48) == (int(r['recovery_extra']) == 0)
    assert not expected
    expected = {(r['model'], int(r['seed'])) for r in ready if r['model'] != 'base'}
    for r in read(directory / 'agreement.csv'):
        key = r['fit'], int(r['seed'])
        expected.remove(key)
        base = unique['base', key[1]]
        assert r['total'] == unique[key]['targets'] == base['targets']
        assert int(r['improved']) - int(r['regressed']) == int(unique[key]['correct']) - int(base['correct'])
        assert int(r['same']) + int(r['improved']) + int(r['regressed']) <= int(r['total'])
    assert not expected
    ssd = read(directory / 'prefetch.csv')
    expected = {(str(t), str(k), str(a)) for t in range(7) for k in (0, 16, 32) for a in (0, 1)}
    for r in ssd:
        expected.remove((r['trial'], r['hot'], r['prefetch']))
        assert int(r['verified_scores']) == V * 1024
    assert not expected
    print(len(ready), 'ready files,', sum(int(r['scores']) for r in ready), 'reloaded scores')
    return ssd


def summarize(recorded):
    directory = RECORDED if recorded else OUT
    plans = {}
    provenance = {}
    if recorded:
        saved = json.loads((RECORDED / 'validation.json').read_text())
        sources = json.loads((RECORDED / 'sources.json').read_text())
        for meta in saved['provenance'].values():
            for name, digest in meta['inputs'].items():
                assert sources['measured'][name] == digest, name
        for name, digest in sources['distributed'].items():
            assert checksum((HERE / name).read_bytes()) == digest, name
    items=defaultdict(list)
    unique={}
    counters=defaultdict(int)
    for exp,tag in [('ablation',''),('combined','paired-'),('packed','packed-')]:
        batches = recorded_batches(exp) if recorded else live_batches(tag, provenance, exp)
        for checks, times in batches:
            fit=checks[0]['fit']
            seed=int(checks[0]['seed'])
            key=(fit,seed)
            if key not in unique:
                if not recorded:
                    record,_,_,_=verified(*key)
                    assert record['dense_sha256']==checks[0]['dense_sha256']
                unique[key]=checks[0]
            for r in checks:
                for k in ('checked','extra_scores','synthetic','greedy_and_sampled'):
                    counters[k]+=int(r[k])
                counters['plan_checks']+=1
                name=r['variant']
                if exp == 'combined':
                    plans[fit, seed, name] = r
                for field in ('dense_sha256','archive_sha256','logits_sha256','correct','targets','sonnet_correct'):
                    assert r[field] == unique[key][field]
                cand=[q for q in times if q['variant']==name]
                result={**r}
                for test in ('sample','greedy','fixed'):
                    group=[q for q in cand if q['generation']==test]
                    if not group:
                        assert not tag and test=='fixed'
                        continue
                    assert len(group)==12 and len({q['trial'] for q in group})==12
                    result[test+'_ns']=median(float(x['ns_char']) for x in group)
                    for how in ('fast','dense','original'):
                        col='time_over_'+how
                        if col not in group[0]:
                            assert fit=='base' or how=='original'
                            if fit!='base':
                                continue
                            col='time_over_fast'
                        result[test+'_'+how]=median(float(x[col]) for x in group)
                items[exp,fit,name].append(result)
    results=[]
    for (exp,fit,name),group in sorted(items.items()):
        assert sorted(int(g['seed']) for g in group)==list(SEEDS)
        def values(k):return [float(g[k]) for g in group]
        def med(k):return median(values(k))
        def rate(x,y):return mean(float(g[x])/int(g[y]) for g in group)*100
        x=med('bytes')
        base=[unique['base',int(g['seed'])] for g in group]
        record=dict(experiment=exp,model=fit,method=name,plan_bytes=x,max_bytes=int(max(values('bytes'))),
                    save_pct_fast=round(100*(1-x/103504),3),save_pct_dense=round(100*(1-x/110672),3),
                    resident_pages=med('pages'),max_pages=int(max(values('pages'))),median_archive=med('archive'),
                    accuracy_pct=round(rate('correct','targets'),5),bpc=round(mean(values('bpc')),7),
                    sonnet_accuracy_pct=round(rate('sonnet_correct','sonnet_n'),5),
                    sonnet_bpc=round(mean(values('sonnet_bpc')),7),
                    accuracy_wins=sum(int(g['correct'])>int(y['correct']) for g,y in zip(group,base)),
                    bpc_wins=sum(float(g['bpc'])<float(y['bpc']) for g,y in zip(group,base)),
                    second_row_pct=round(mean(values('holdout_second_rate'))*100,4),
                    median_carries=med('carries'),sample_ns=round(med('sample_ns'),3))
        for test in ('sample','greedy','fixed'):
            for ref in ('fast','dense','original'):
                k=test+'_'+ref
                record[k+'_speedup']=round(1/med(k),5) if k in group[0] else ''
        for ref in ('fast','original'):
            k='sample_'+ref
            record[ref+'_wins']=sum(t<1.0 for t in values(k)) if k in group[0] else ''
            record[ref+'_worst_ratio']=round(max(values(k)),5) if k in group[0] else ''
        results.append(record)
    assert len(unique)==len(set(g['dense_sha256'] for g in unique.values()))
    counters['unique_models']=len(unique)
    counters['unique_play_scores']=sum(int(r['targets'])*65 for r in unique.values())
    counters['unique_sonnet_scores']=sum(int(r['sonnet_n'])*65 for r in unique.values())
    ssd = check_auxiliary(directory, unique, plans)
    counters['ssd_verified_scores']=sum(int(r['verified_scores']) for r in ssd)
    counters['median_hot32_prefetch_us']=median(float(r['ns_per_character'])/1000 for r in ssd
                                     if r['hot']=='32' and r['prefetch']=='1')
    write('comparison.csv',results,recorded)
    single=[]
    for (fit,seed),r in sorted(unique.items()):
        orig=unique['base',seed]
        single.append(dict(model=fit,seed=seed,split=r['split'],correct=int(r['correct']),n=int(r['targets']),
                  accuracy_delta_pp=round(100*(int(r['correct'])-int(orig['correct']))/int(r['targets']),6),
                  bpc=r['bpc'],delta_bpc=round(float(r['bpc'])-float(orig['bpc']),7),
                  sonnet_correct=r['sonnet_correct'],sonnet_n=r['sonnet_n'],sonnet_bpc=r['sonnet_bpc'],
                  archive_bytes=r['archive'],dense_sha256=r['dense_sha256'],archive_sha256=r['archive_sha256'],
                  score_sha256=r['logits_sha256'],overflow=r.get('overflow',0)))
    write('models.csv',single,recorded)
    if recorded:
        assert counters == saved['counts']
        print('Reproduced',len(results),'comparison rows and',len(single),'model rows.')
    else:
        (OUT/'validation.json').write_text(json.dumps(dict(counts=counters,provenance=provenance),indent=2)+'\n')
    print(json.dumps(counters,indent=2))

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recorded', action='store_true',
                        help='Recompute and check published results without training or native code.')
    summarize(parser.parse_args().recorded)
