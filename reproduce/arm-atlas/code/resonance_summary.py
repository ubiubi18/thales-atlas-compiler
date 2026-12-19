"""Audit the archived activation experiments using only the Python standard library."""
from statistics import mean, median
from analyze import HOSTS, read, save
from resonance_chart import plot

MODES = ('thales17','even17','dense8')
SEEDS = ('101','211','307','419','523')
METHODS = ('fixed','pack','previous','linear','echo','thales','even','low')
POSITIONS = 8192
GROUPS = 56


def scale(mode):
    # Signed lane width and setup bytes, including two identifications and an upload.
    return (23,65600) if mode=='dense8' else (30,41024)


def signature(code):
    assert len(code)==64 and len(bytes.fromhex(code))==32
    return code


def bykey(rows, *keys):
    result = {tuple(r[k] for k in keys):r for r in rows}
    assert len(result)==len(rows)
    return result


def signals(followup, spectral, summary):
    prefix = 'resonance-followup' if followup else 'resonance'
    test, control = ('replication','permuted') if followup else ('test','shuffled')
    methods = METHODS if followup else METHODS[:-1]
    inputs = bykey(read('m1',prefix+'-inputs.csv'),'mode','seed','split')
    energy = bykey(read('m1',prefix+'-energy.csv'),'mode','seed','split','matrix')
    trials = read('m1',prefix+'-trials.csv')
    tones = {r['method']:int(r['wire_bytes']) for r in trials if r['mode']=='tone'}
    assert set(tones)==set(methods) and tones['thales']<tones['even']<tones['echo']
    lookup = bykey(trials,'mode','seed','split','method','damping_q8')
    assert len(lookup)==len(methods)+15*(3*len(methods)+2*(len(methods)-5))
    assert len(inputs)==(30 if followup else 45) and len(energy)==360
    for r in trials:
        count = int(r['positions'])
        assert count=={'validation':4096,'control':64}.get(r['split'],POSITIONS)
        bits,setup = scale(r['mode'])
        assert int(r['checked_integers'])==896*count
        assert int(r['setup_bytes'])==setup+int(r['damping_q8']!='0')
        assert int(r['wire_bytes'])==int(r['payload_bytes'])+784*count
        assert 0<int(r['payload_bytes'])<=896*bits*count//8
        assert sum(int(r[f'tag{i}']) for i in range(8))==GROUPS*count
        assert 0<=int(r['full_frames'])<=8*count
        if r['method']=='fixed':
            assert int(r['payload_bytes'])==896*bits*count//8 and int(r['full_frames'])==8*count
    for r in inputs.values():
        assert int(r['integers'])==int(r['positions'])*896==int(r['windows'])*64*896
        assert int(r['width'])==scale(r['mode'])[0]
        signature(r['integer_sha256'])
    for row in energy.values():
        numbers = [float(row[f'bin{i}']) for i in range(1,33)]
        assert min(numbers)>=0 and abs(sum(numbers)-1)<1e-7
    validation = (bykey(read('m1','resonance-energy.csv'),'mode','seed','split','matrix')
                  if followup else energy)
    for mode in MODES:
        for i in range(8):
            for seed in SEEDS:
                v = validation[mode,seed,'validation',str(i)]
                peak = max(range(1,33), key=lambda k:float(v[f'bin{k}']))
                def share(split):
                    return 100*float(energy[mode,seed,split,str(i)][f'bin{peak}'])
                spectral.append(dict(mode=mode, seed=seed, split=test, matrix=i, validation_peak=peak,
                                     ordered_pct=share(test), shuffled_pct=share(control),
                                     position_adjusted_pct=share('position_adjusted') if followup else ''))
        for method in methods:
            sizes, shuffled, costs, selected = [], [], [], []
            for seed in SEEDS:
                options = ('128','192','256') if method in ('thales','even','low') else ('0',)
                rho = min(options, key=lambda a:int(lookup[mode,seed,'validation',method,a]['wire_bytes']))
                row, perm = (lookup[mode,seed,t,method,rho] for t in (test,control))
                sizes.append(int(row['wire_bytes'])/POSITIONS)
                shuffled.append(int(perm['wire_bytes'])/POSITIONS)
                costs.append(int(row['setup_bytes']))
                selected.append(rho)
            if method in ('pack','fixed'):
                assert sizes==shuffled
            reference = 784+896*scale(mode)[0]//8
            summary.append(dict(mode=mode,split=test,method=method,wire_per_position=mean(sizes),
                                min_seed=min(sizes),max_seed=max(sizes),shuffled=mean(shuffled),
                                saving_pct=100*(1-mean(sizes)/reference),
                                with_setup_per_position=mean(sizes)+mean(costs)/POSITIONS,
                                damping_by_seed='/'.join(selected)))
    sources = {signature(inputs[mode,seed,s]['source_windows_sha256'])
               for mode in MODES for seed in SEEDS for s in (test,control)}
    assert len(sources)==1
    return sources.pop()


def templates(excluded):
    data = read('m1','resonance-position.csv')
    index = bykey(data,'mode','seed','method')
    assert len(data)==135
    fingerprints = {signature(r['source_windows_sha256']) for r in data}
    assert len(fingerprints)==1 and not (excluded & fingerprints)
    budgets = dict(fixed=0, pack=0, previous=0, echo=0, constant=3584, harmonic=11008,
                   shifted=11008, trend=11008, table=229376)
    summary = []
    for mode in MODES:
        for seed in SEEDS:
            assert len({signature(index[mode,seed,k]['integer_sha256']) for k in budgets})==1
        for method,params in budgets.items():
            sizes = []
            initial = scale(mode)[1]
            if params:
                initial += 1+params + 16*((params+65535)//65535)
            for seed in SEEDS:
                r = index[mode,seed,method]
                assert int(r['positions'])==POSITIONS and int(r['checked_integers'])==POSITIONS*896
                assert int(r['parameters'])==params and int(r['setup_bytes'])==initial
                phase = POSITIONS if params and method!='constant' else 0
                assert int(r['phase_bytes'])==phase
                assert int(r['wire_bytes'])==int(r['payload_bytes'])+784*POSITIONS+phase
                sizes.append(int(r['wire_bytes'])/POSITIONS)
            summary.append(dict(mode=mode,method=method,table_bytes=params,setup_bytes=initial,
                                wire_per_position=mean(sizes),with_setup_per_position=mean(sizes)+initial/POSITIONS))
    save('resonance-templates',summary)


def host_timings():
    signatures = set()
    rows = []
    for host in HOSTS:
        timed = read(host,'resonance-host.csv')
        assert len(timed)==64
        signatures.update(signature(r['fixture_sha256']) for r in timed)
        for i, method in enumerate(METHODS):
            group = [r for r in timed if r['method']==method]
            assert [int(r['round']) for r in group]==list(range(8))
            assert all((int(r['position'])+int(r['round']))%8==i for r in group)
            assert all(int(r['timed_positions'])==512 and int(r['checked_integers'])==57344 for r in group)
            assert len({r['payload_bytes'] for r in group})==1
            ns = lambda key: median(float(r[key]) for r in group)
            assert ns('encode_ns')>0 and ns('decode_restore_ns')>0
            rows.append(dict(host=host,method=method,payload_bytes=int(group[0]['payload_bytes']),
                             median_encode_ns=ns('encode_ns'),median_decode_restore_ns=ns('decode_restore_ns')))
    assert len(signatures)==1
    for m in METHODS:
        assert len({r['payload_bytes'] for r in rows if r['method']==m})==1
    save('resonance-host',rows)


if __name__=='__main__':
    spectra, records = [], []
    sources = {signals(False,spectra,records), signals(True,spectra,records)}
    assert len(sources)==2
    templates(sources)
    host_timings()
    save('resonance-summary',records)
    save('resonance-peaks',spectra)
    plot(spectra,records)
    print('Verified 15 checkpoints, three test samples, two temporal controls and 128 CPU trials.')
