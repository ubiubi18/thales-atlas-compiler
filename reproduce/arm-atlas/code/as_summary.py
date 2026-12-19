"""Audit AS test, storage and native replay records with the Python standard library."""
from statistics import median, geometric_mean, mean, stdev
from math import isclose, isfinite
from analyze import read, save, HOSTS

SIZES = dict(dense=303772,q4=82588,q3=67996,vq=67228,even=67996,thales=67996,pairs=67996,learned=67996)
MODES = tuple(SIZES)
SEEDS = (101,211,307,419,523)
PAIRED = MODES[4:]
N = 1291968


def index(rows, columns, expected):
    by_key = {tuple(r[k] for k in columns):r for r in rows}
    assert len(by_key)==len(rows) and set(by_key)==set(expected)
    return by_key


def audit_training():
    rows = read('m1','as-training.csv')
    steps = ('0','512','1024','1536')
    runs = index(rows,('seed','mode','step'),((str(s),m,t) for s in SEEDS for m in MODES for t in steps))
    parents = {r['seed']:r['sha256'] for r in read('m1','an-training.csv')
               if r['mode']=='dense' and r['step']=='4096'}
    assert len({r['order_sha256'] for r in rows})==5
    for s in map(str,SEEDS):
        order = runs[s,'dense','0']['order_sha256']
        assert len(bytes.fromhex(order))==32
        for mode in MODES:
            previous = 0
            for t in steps:
                r = runs[s,mode,t]
                assert r['parent_sha256']==parents[s] and r['order_sha256']==order
                assert len(bytes.fromhex(r['sha256']))==32 and int(r['bytes'])==SIZES[mode]
                assert 0<float(r['validation_bpb'])<8 and 0<int(r['validation_hits'])<=65536
                assert float(r['seconds'])>previous
                previous = float(r['seconds'])
    return runs


def directions():
    rows = read('m1','as-usage.csv')
    records = index(rows,('seed','mode','matrix'),
                    ((str(s),m,str(i)) for s in SEEDS for m in PAIRED for i in range(8)))
    for (_,m,i),r in records.items():
        total = int(r['tiles'])
        assert total==(384,128,256,256)[int(i)%4]
        assert int(r['lanes'])==16*total
        assert 1<=int(r['distinct_frames'])<=(4 if m in ('even','thales') else 28)
        assert 0<=int(r['outside_fixed_pairs'])<=(0 if m in ('even','thales') else total)
        assert 0<=int(r['refitted_lanes'])<=(16*total if m=='learned' else 0)
        assert 0<=float(r['mean_abs_dot'])<1.002
    results = []
    for mode in PAIRED:
        obs = [r for r in rows if r['mode']==mode]
        def total(field):
            return sum(int(x[field]) for x in obs)
        results.append(dict(mode=mode,tiles=total('tiles'),lanes=total('lanes'),
                            outside_fixed_pct=100*total('outside_fixed_pairs')/total('tiles'),
                            refitted_pct=100*total('refitted_lanes')/total('lanes'),
                            mean_distinct_pairs=mean(int(x['distinct_frames']) for x in obs)))
    save('as-directions',results)


def scores(runs):
    modes = ('parent',*MODES)
    data = index(read('m1','as-test.csv'),('seed','mode'),((str(s),m) for s in SEEDS for m in modes))
    exact = index(read('m1','as-archive.csv'),('seed','mode'),((str(s),m) for s in SEEDS for m in MODES))
    old = {r['seed']:r for r in read('m1','an-test.csv') if r['mode']=='dense'}
    summary,paired = [],[]
    for mode in modes:
        observations = [data[str(s),mode] for s in SEEDS]
        for x in observations:
            s = x['seed']
            assert int(x['bytes'])==SIZES.get(mode,345372) and int(x['positions'])==N
            assert int(x['same_top1'])/N==float(x['agreement']) and 0<=float(x['agreement'])<=1
            assert int(x['hits'])/N==float(x['accuracy']) and 0<=float(x['accuracy'])<=1
            assert 0<float(x['bpb'])<8 and 0<=float(x['kl_bits'])<8
            if mode=='parent':
                assert x['hits']==old[s]['hits'] and int(x['same_top1'])==N
                assert isclose(float(x['bpb']),float(old[s]['bpb']),abs_tol=1e-8)
            else:
                record = exact[s,mode]
                assert int(record['roundtrip'])==1 and x['bytes']==record['bytes']
                assert all(int(record[k])>0 for k in ('fixed','huffman','zlib9','xz6'))
                fixed = dict(even=66749,thales=66749,pairs=67517,learned=67741)
                assert int(record['fixed'])==fixed.get(mode,SIZES[mode])
        def avg(field):
            return mean(float(r[field]) for r in observations)
        def size(field):
            return mean(int(exact[str(s),mode][field]) for s in SEEDS) if mode!='parent' else ''
        def valid(t):
            return mean(float(runs[str(s),mode,t]['validation_bpb']) for s in SEEDS) if mode!='parent' else ''
        summary.append(dict(mode=mode,bytes=int(observations[0]['bytes']),fixed=size('fixed'),
                            huffman=size('huffman'),zlib9=size('zlib9'),xz6=size('xz6'),
                            validation_initial=valid('0'),validation_final=valid('1536'),
                            bpb=avg('bpb'),bpb_sd=stdev(float(r['bpb']) for r in observations),
                            accuracy_pct=100*avg('accuracy'),agreement_pct=100*avg('agreement'),
                            teacher_kl_bits=avg('kl_bits')))
    for baseline in modes[:-1]:
        gaps = [float(data[str(s),'learned']['bpb'])-float(data[str(s),baseline]['bpb']) for s in SEEDS]
        paired.append(dict(base=baseline,mode='learned',bpb_delta=mean(gaps),minimum=min(gaps),
                           maximum=max(gaps),wins=sum(g<0 for g in gaps),seeds=len(gaps),
                           saving_pct=100*(1-SIZES['learned']/SIZES.get(baseline,345372))))
    save('as-summary',summary)
    save('as-comparisons',paired)


def native():
    result = []
    for host in HOSTS:
        rows = read(host,'as-native.csv')
        assert len(rows)==1035
        for mode in MODES:
            paths = ['expanded']
            if mode in PAIRED:
                paths.extend(['select','tile','all'])
            elif mode!='dense':
                paths.append('packed')
            entries = [x for x in rows if x['mode']==mode]
            values = index(entries,('seed','path','round'),
                           ((str(s),p,str(t)) for s in SEEDS for p in paths for t in range(-1,8)))
            compact = SIZES[mode]-28+41600+(256 if mode in PAIRED else 0)
            for (s,p,t),r in values.items():
                j = int(r['order'])
                assert 0<=j<len(paths) and paths[([0,1,3,2][j]+max(0,int(t)))%len(paths)]==p
                assert int(r['parameter_bytes'])==(345344 if p=='expanded' else compact)
                assert int(r['positions'])==256 and int(r['checked_logits'])==65536
                assert 0<=float(r['rmse'])<=float(r['max_abs_error'])<.001
                assert isfinite(float(r['elapsed_ms'])) and float(r['elapsed_ms'])>0
                assert 0<=int(r['matching_top1'])<=256
                assert all(r[k]==values[s,p,'-1'][k] for k in ('max_abs_error','rmse','matching_top1'))
            def times(path):
                return [float(values[str(s),path,str(t)]['elapsed_ms']) for s in SEEDS for t in range(8)]
            for path in paths:
                elapsed = times(path)
                def relative(base):
                    return geometric_mean(x/y for x,y in zip(times(base),elapsed,strict=True))
                first = [values[str(s),path,'-1'] for s in SEEDS]
                result.append(dict(host=host,mode=mode,path=path,trials=len(elapsed),
                                   parameter_bytes=int(first[0]['parameter_bytes']),
                                   median_ms=median(elapsed),median_positions_per_s=median(256000/t for t in elapsed),
                                   vs_expanded=relative('expanded'),
                                   vs_select=relative('select') if mode in PAIRED else '',
                                   max_abs_error=max(float(r['max_abs_error']) for r in first),
                                   matching_top1=sum(int(r['matching_top1']) for r in first),
                                   positions=1280))
    save('as-native',result)


def matched():
    summary = []
    labels = ('q3','planes','all','scale')
    for host in HOSTS:
        rows = read(host,'as-match.csv')
        values = index(rows,('seed','path','round'),((str(s),p,str(t)) for s in SEEDS
                                                    for p in labels for t in range(-1,8)))
        for (s,p,t),x in values.items():
            j = int(x['order'])
            assert 0<=j<4 and labels[j if t=='-1' else ([0,1,3,2][j]+int(t))%4]==p
            assert int(x['parameter_bytes'])==(109568 if p in labels[:2] else 109824)
            assert int(x['positions'])==256 and int(x['checked_logits'])==65536
            assert 0<=int(x['matching_top1'])<=256 and 0<=float(x['max_abs_error'])<.001
            assert isfinite(float(x['elapsed_ms'])) and float(x['elapsed_ms'])>0
            assert (float(x['copy_repack_ms'])>0)==(p=='planes')
            assert x['copy_repack_ms']==values[s,p,'-1']['copy_repack_ms']
            for field in ('max_abs_error','matching_top1'):
                assert x[field]==values[s,p,'-1'][field]
                if p=='planes':
                    assert x[field]==values[s,'q3',t][field]
        def times(label):
            return [float(values[str(seed),label,str(i)]['elapsed_ms']) for seed in SEEDS for i in range(8)]
        for label in labels:
            elapsed = times(label)
            def ratios(path):
                return [x/y for x,y in zip(times(path),elapsed,strict=True)]
            prep = [float(values[str(seed),label,'-1']['copy_repack_ms']) for seed in SEEDS]
            summary.append(dict(host=host,path=label,pairs=len(elapsed),median_copy_repack_ms=median(prep),
                                median_positions_per_s=median(256000/t for t in elapsed),
                                vs_q3=geometric_mean(ratios('q3')),vs_planes=geometric_mean(ratios('planes')),
                                vs_all=geometric_mean(ratios('all')),
                                wins_vs_planes=sum(x>1 for x in ratios('planes')),
                                max_abs_error=max(float(values[str(s),label,'-1']['max_abs_error']) for s in SEEDS),
                                matching_top1=sum(int(values[str(s),label,'-1']['matching_top1']) for s in SEEDS)))
    save('as-match',summary)


def vocabulary(width):
    label = 'as-head64' if width==64 else 'as-head'
    sizes, results = {},[]
    for host in HOSTS:
        records = read(host,label+'-setup.csv')
        assert [x['symbols'] for x in records]==['1','2']
        for k,r in enumerate(records,1):
            assert int(r['unpacked_bytes'])==int(r['matching_bytes'])==106962944
            assert int(r['length_bytes'])==(1<<(5*k)) and int(r['offset_bytes'])==4*(1+151936//width)
            assert int(r['chunk_bytes'])==704*width and int(r['lookup_bytes']) in (512,32768)
            assert all(float(r[x])>0 for x in ('fit_pack_ms','build_table_ms','check_ms'))
            size = sum(int(r[x]) for x in ('body_bytes','length_bytes','offset_bytes'))
            assert size==int(r['packed_bytes'])==sizes.setdefault(k,size)
        data = read(host,label+'.csv')
        assert len(data)==21 and len({r['inputs'] for r in data})==1
        table = index(data,('round','symbols'),((str(i),str(k)) for i in range(-1,6) for k in range(3)))
        for (i,k),r in table.items():
            step,pos = int(i),int(r['order'])
            assert 0<=pos<3 and int(k)==(pos if step<0 else (step+(2-pos if step>=3 else pos))%3)
            assert int(r['generated'])==32 and int(r['checked_logits'])==(4861952 if step<0 else 0)
            assert r['verified_groups']==table['-1',k]['verified_groups']
            assert int(r['verified_groups'])==(0 if k=='0' else 4*9496)
            assert 0<float(r['first_ms'])<float(r['total_ms'])
            assert abs(float(r['total_ms'])-float(r['first_ms'])-float(r['decode_ms']))<.001
            assert isclose(float(r['tokens_per_s']),24000/float(r['decode_ms']),rel_tol=1e-7)
        for k in range(3):
            values = [table[str(i),str(k)] for i in range(6)]
            ratios = [float(table[str(i),'0']['decode_ms'])/float(x['decode_ms']) for i,x in enumerate(values)]
            size = sizes.get(k,106962944)
            results.append(dict(host=host,symbols=k,payload_bytes=size,
                                payload_saved_pct=100*(1-size/106962944),
                                equivalent_model_saved_pct=100*(106962944-size)/349791712,
                                median_tps=median(float(r['tokens_per_s']) for r in values),
                                median_total_ms=median(float(r['total_ms']) for r in values),
                                vs_direct=geometric_mean(ratios),wins=sum(r>1 for r in ratios)))
    save(label,results)


if __name__=='__main__':
    scores(audit_training())
    directions()
    native()
    matched()
    for width in (64,16):
        vocabulary(width)
    print('AS verified 40 trained exports, 45 full test scores, 160 direction records, '
          '40 exact storage checks, 1,840 native trials, 320 interleaved trials and 72 timed Qwen3 groups.')
