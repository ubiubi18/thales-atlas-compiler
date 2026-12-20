"""Audit AS2 and regenerate the matched comparisons. Standard library only."""
import re
from statistics import median, geometric_mean, mean
from analyze import HOSTS, OUT, read, save, groups, rates

SEEDS = ('101','211','307','419','523')
MODES = ('q3','atlas3','plain4','atlas4')
INPUTS = 2048
N = 1291968
SIZE = 67996
PAYLOAD = {'q3':109568,'atlas3':112128,'plain4':118016,'atlas4':120576}
PATHS = ('lookup','a8')


def training():
    rows = read('m1','as2-training.csv')
    controls = {x['seed']:x for x in read('m1','as-training.csv') if x['mode']=='q3' and x['step']=='1536'}
    assert len(rows)==len(SEEDS)*3*4
    batches = groups(rows,'mode','seed')
    for mode in MODES[1:]:
        for seed in SEEDS:
            group = batches[mode,seed]
            assert [int(r['step']) for r in group]==[0,512,1024,1536]
            for r in group:
                assert int(r['bytes'])==SIZE and re.fullmatch('[a-f0-9]{64}',r['sha256'])
                assert all(r[k]==controls[seed][k] for k in ('order_sha256','parent_sha256'))
                assert 0<int(r['validation_hits'])<65536 and 0<float(r['validation_bpb'])<8
    selected = read('m1','as2-choice.csv')
    assert [r['mode'] for r in selected]==list(MODES[1:])
    for r in selected:
        final = [batches[r['mode'],seed][-1] for seed in SEEDS]
        assert int(r['validation_hits'])==sum(int(x['validation_hits']) for x in final)
        assert abs(float(r['validation_bpb'])-mean(rates(final,'validation_bpb')))<1e-10
    chosen = min((r for r in selected if r['mode']!='plain4'),key=lambda r:float(r['validation_bpb']))
    assert [r['mode'] for r in selected if r['selected']=='1']==[chosen['mode']]
    assert (OUT/'m1'/'as2-check.info').read_text().splitlines()==[
        f'{m} 67996 bytes, exact parameter recovery, finite gradients and causal output' for m in MODES[1:]]


def quality():
    rows = read('m1','as2-test.csv')
    prior = {r['seed']:r for r in read('m1','as-test.csv') if r['mode']=='q3'}
    scores = {}
    assert len(rows)==20
    for r in rows:
        mode,seed = r['mode'],r['seed']
        assert int(r['bytes'])==SIZE and int(r['positions'])==N
        assert abs(float(r['accuracy'])-int(r['hits'])/N)<1e-12
        if mode=='q3':
            assert r['hits']==prior[seed]['hits'] and abs(float(r['bpb'])-float(prior[seed]['bpb']))<1e-7
        scores['pytorch',mode,'reference',seed]=r
    for host in HOSTS:
        native = read(host,'as2-score.csv')
        assert len(native)==40
        for r in native:
            mode,path,seed = r['mode'],r['path'],r['seed']
            assert int(r['file_bytes'])==SIZE and int(r['positions'])==N and int(r['blocks'])==631
            assert float(r['elapsed_ms'])>0 and 0<int(r['hits'])<N and 0<float(r['bpb'])<8
            if path=='lookup':
                ref = scores['pytorch',mode,'reference',seed]
                assert abs(float(r['bpb'])-float(ref['bpb']))<.00001
                assert abs(int(r['hits'])-int(ref['hits']))<=32
            scores[host,mode,path,seed]=r
    metrics = []
    for host in ['pytorch']+HOSTS:
        for path in (('reference',) if host=='pytorch' else PATHS):
            for mode in MODES:
                group = [scores[host,mode,path,s] for s in SEEDS]
                ref = [scores[host,'q3',path,s] for s in SEEDS]
                bpb = rates(group,'bpb')
                hits = [int(x['hits']) for x in group]
                metrics.append(dict(host=host,mode=mode,path=path,file_bytes=SIZE,seeds=len(SEEDS),targets_per_seed=N,
                                    bpb=mean(bpb),accuracy_pct=100*mean(hits)/N,
                                    delta_bpb_vs_q3=mean(bpb)-mean(rates(ref,'bpb')),
                                    delta_pp_vs_q3=100*(mean(hits)-mean(rates(ref,'hits')))/N,
                                    better_bpb=sum(x<y for x,y in zip(bpb,rates(ref,'bpb'))),
                                    more_hits=sum(x>y for x,y in zip(hits,rates(ref,'hits'))),
                                    test_positions_s=1000*N/mean(rates(group,'elapsed_ms')) if host!='pytorch' else ''))
    return metrics


def timing(host,study):
    compact = study!='bench'
    rows = read(host,f'as2-{study}.csv')
    if compact:
        methods = [(m,p,t) for m in ('q3','atlas4') for t in ('warm','positions','packed') for p in PATHS]
        sequence = [0,1,11,2,10,3,9,4,8,5,7,6]
        rounds = 12
    else:
        methods = [('q3','planes','warm')]+[(m,p,'warm') for m in MODES for p in PATHS]
        sequence = [0,1,8,2,7,3,6,4,5]
        rounds = 18
    seen = set()
    timed = {}
    setup = {}
    lengths = {}
    for row in rows:
        seed = row['seed']
        r,j = int(row['round']),int(row['order'])
        assert seed in SEEDS and -1<=r<rounds and 0<=j<len(methods) and (seed,r,j) not in seen
        seen.add((seed,r,j))
        index = j if r<0 else (sequence[8-j if not compact and r>=9 else j]+r)%len(methods)
        method = mode,path,tier = methods[index]
        assert (row['mode'],row['path'],row.get('storage','warm'))==method
        payload = PAYLOAD[mode]
        if tier=='positions':
            payload = 109056 if mode=='atlas4' else 101376
        if tier=='packed':
            payload = 68608
        lengths[method] = payload
        assert int(row['parameter_bytes'])==payload and int(row['file_bytes'])==SIZE
        assert int(row['positions'])==INPUTS and float(row['elapsed_ms'])>0
        if compact:
            assert int(row['checked_logits'])==INPUTS*256
        else:
            assert 0<=float(row['max_weight_error'])<1e-6
            assert 0<=float(row['max_logit_error'])<(.001 if path!='a8' else 10)
            assert 0<=int(row['matching_top1'])<=256
            startup = float(row['load_ms']),float(row['repack_ms'])
            assert startup[0]>=startup[1]>0 and setup.setdefault((seed,mode),startup)==startup
        if r>=0:
            timed[method,seed,r]=float(row['elapsed_ms'])
    assert len(seen)==len(SEEDS)*(rounds+1)*len(methods)
    stats = []
    for method in methods:
        mode,path,tier = method
        def values(key):
            return [timed[key,s,r] for s in SEEDS for r in range(rounds)]
        ms = values(method)
        ref = values(('q3',path,tier))
        ratios = [a/b for a,b in zip(ref,ms,strict=True)]
        per_seed = [geometric_mean(ratios[j:j+rounds]) for j in range(0,len(ms),rounds)]
        stats.append(dict(host=host,mode=mode,path=path,storage=tier,file_bytes=SIZE,parameter_bytes=lengths[method],
                          generated_bytes_s=median(1000*1792/t for t in ms) if study=='generate' else '',
                          trials=len(ms),positions=INPUTS,median_positions_s=median(1000*INPUTS/t for t in ms),
                          paired_vs_q3=geometric_mean(ratios),wins_vs_q3=sum(r>1 for r in ratios),
                          faster_seeds=sum(t>1 for t in per_seed),slowest_seed_ratio=min(per_seed),
                          fastest_seed_ratio=max(per_seed),
                          paired_vs_old_planes='' if compact else geometric_mean(a/b for a,b in zip(
                              values(('q3','planes','warm')),ms,strict=True)),
                          median_load_ms='' if compact else median(setup[seed,mode][0] for seed in SEEDS),
                          median_repack_ms='' if compact else median(setup[seed,mode][1] for seed in SEEDS)))
    return stats


def output_trials(host):
    data = read(host,'as2-output.csv')
    scores = read(host,'as2-output-score.csv')
    assert len(data)==780 and len(scores)==15
    score_groups = groups(scores,'mode')
    methods = [(m,p) for m in ('q3','atlas4','plain4') for p in ('float','a8')]
    cases = ('replay','generate')
    timings = {}
    seen = set()
    for x in data:
        seed,scenario = x['seed'],x['scenario']
        r,j = int(x['round']),int(x['order'])
        key = seed,scenario,r,j
        assert key not in seen and seed in SEEDS and scenario in cases and -1<=r<12 and 0<=j<6
        seen.add(key)
        k = j if r<0 else ([0,1,5,2,4,3][j]+r)%6
        assert (x['mode'],x['output'])==methods[k] and int(x['positions'])==INPUTS
        assert int(x['file_bytes'])==SIZE and int(x['parameter_bytes'])==(67968 if x['mode']=='plain4' else 68608)
        assert float(x['elapsed_ms'])>0
        if r>=0:
            timings[seed,scenario,r,k] = float(x['elapsed_ms'])
    previous = read(host,'as2-score.csv')
    rows = []
    for k,(mode,head) in enumerate(methods):
        if head=='float':
            group = [r for r in previous if r['mode']==mode and r['path']=='a8']
        else:
            group = score_groups[mode,]
            assert all(int(x['parameter_bytes'])==(67968 if mode=='plain4' else 68608) for x in group)
        assert [x['seed'] for x in group]==list(SEEDS)
        assert all(int(x['file_bytes'])==SIZE and int(x['positions'])==N and float(x['elapsed_ms'])>0
                   and 0<int(x['hits'])<N and 0<float(x['bpb'])<8 for x in group)
        for scenario in cases:
            def times(method):
                return [timings[seed,scenario,r,method] for seed in SEEDS for r in range(12)]
            elapsed = times(k)
            baseline = times(0)
            ratios = [a/b for a,b in zip(baseline,elapsed,strict=True)]
            matched = [a/b for a,b in zip(times(k%2),elapsed,strict=True)]
            q3 = score_groups['q3',] if head=='a8' else [r for r in previous if r['mode']=='q3' and r['path']=='a8']
            wins = sum(float(r['bpb'])<float(b['bpb']) and int(r['hits'])>int(b['hits'])
                       for r,b in zip(group,q3,strict=True))
            rows.append(dict(host=host,scenario=scenario,mode=mode,output=head,file_bytes=SIZE,
                             parameter_bytes=67968 if mode=='plain4' else 68608,
                             trials=len(elapsed),positions_s=median(1000*INPUTS/t for t in elapsed),
                             generated_bytes_s=median(1000*1792/t for t in elapsed) if scenario=='generate' else '',
                             paired_vs_q3_float=geometric_mean(ratios),wins_vs_q3_float=sum(x>1 for x in ratios),
                             paired_vs_q3_same_head=geometric_mean(matched),
                             wins_vs_q3_same_head=sum(x>1 for x in matched),
                             faster_seeds=sum(geometric_mean(matched[i:i+12])>1 for i in range(0,60,12)),
                             better_both_quality_seeds=wins,
                             bpb=mean(rates(group,'bpb')),accuracy_pct=100*mean(rates(group,'hits'))/N))
    return rows


if __name__=='__main__':
    training()
    save('as2-quality',quality())
    save('as2-speed',[r for host in HOSTS for r in timing(host,'bench')])
    save('as2-memory',[r for host in HOSTS for r in timing(host,'compact')])
    save('as2-generation',[r for host in HOSTS for r in timing(host,'generate')])
    save('as2-output',[r for host in HOSTS for r in output_trials(host)])
    print('AS2 verified all training pairs, byte budgets, 130 held-out scores and 6,390 native replay rows')
