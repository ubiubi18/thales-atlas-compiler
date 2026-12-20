"""Audit Q5_K replay, output coverage and full-model comparisons without a model."""
from statistics import median, geometric_mean
from analyze import HOSTS, OUT, read, save
from au_choose import BATCHES, choose

VOCAB = 151936
BYTES = 704


def screen(host,rows,selected):
    results = []
    for b in BATCHES:
        observed = [r for r in rows if int(r['batch'])==b and int(r['round'])>=0]
        for name in sorted({r['method'] for r in observed}):
            values = [r for r in observed if r['method']==name]
            assert len(values)==6 and [int(r['round']) for r in values]==list(range(6))
            assert len({r['chunk_scratch_bytes'] for r in values})==1
            times = [float(r['seconds'])*1000 for r in values]
            results.append(dict(host=host,batch=b,method=name,chosen=int(name==selected[b]),
                                median_ms=median(times),min_ms=min(times),max_ms=max(times),
                                scratch_capacity=values[0]['chunk_scratch_bytes']))
    return results


def validate(host, rows, selected, resident=False):
    assert len(rows)==(48 if resident else 120)
    verified = {}
    seen = set()
    for x in rows:
        b, prompt, r, pos = [int(x[k]) for k in ('batch','set','round','order')]
        n = 2 if resident and r>=0 else 4
        assert b in BATCHES and prompt in (0,1) and -1<=r<n and 0<=pos<n
        key = b,prompt,r,pos
        assert key not in seen
        seen.add(key)
        name = x['method']
        methods = ['stock','prior','row','panel4' if b==1 else selected[b]]
        if resident and r>=0:
            assert name==('prior',selected[b])[(pos+r)%2]
        else:
            assert name==methods[pos if r<0 else ([0,1,3,2][pos]+r)%4]
        assert selected[b]==x['pick']
        budget = 24 if b==1 else 12
        assert int(x['decisions'])==int(x['generated_ids'])==budget*b
        assert int(x['steps'])==budget-1 and int(x['input_ids'])>0
        total, first, dec = [float(x[k]) for k in ('total_ms','first_ms','decode_ms')]
        assert first>0 and dec>0 and abs(total-first-dec)<.001
        assert abs(float(x['tokens_per_s'])-1000*(budget-1)*b/dec)<1e-5
        checked = budget*b*VOCAB
        assert int(x['checked_logits']) == (checked if r<0 else 0)
        counts = tuple(int(x[k]) for k in ('verified_chunks','verified_outputs','verified_rows','logical_head_bytes'))
        if name in ('stock','prior'):
            assert counts==(0,0,0,0)
        else:
            width = 1 if name=='row' else 4 if name=='panel4' else int(name[-1])
            assert counts[0]>0 and counts[1]==checked
            assert counts[2]==checked//min(width,b) and counts[3]==counts[2]*BYTES
        if r<0:
            verified[b,prompt,name] = counts
        assert counts==verified[b,prompt,name]
    for b in BATCHES:
        for prompt in (0,1):
            assert len({r['input_ids'] for r in rows if int(r['batch'])==b and int(r['set'])==prompt})==1
    assert (OUT/host/'au-worker.info').read_text().strip()==(
        'PASS cache worker, 1/3/4/8 inputs, decreasing batch, 257-token group, UTF-8, recovery and stock agreement')


def measurements(rows, b, name):
    return sorted([x for x in rows if int(x['batch'])==b and x['method']==name and int(x['round'])>=0],
                  key=lambda x:(int(x['set']),int(x['round'])))


def memory_checks(host):
    rows = read(host,'au-capacity.csv')
    assert len(rows)==8
    for j,x in enumerate(rows):
        i = j%4
        assert x['method']==('stock' if j<4 else 'cache') and int(x['case'])==i
        before = 4096 if j<4 else (512 if i==3 else 256)
        after = 4096 if j<4 else (512 if i>=2 else 256)
        assert int(x['capacity_before'])==before and int(x['capacity_after'])==after
        assert int(x['requested_slots'])==(10,256,257,13)[i] and float(x['total_ms'])>0
        assert int(x['prompt_ids'])==(5,248,249,9)[i]
        assert int(x['decisions'])==(6,16,16,8)[i] and int(x['checked_logits'])==int(x['decisions'])*VOCAB

    modes = ['shared','cache-fixed','cache']
    return worker_peaks(host,'au-memory.csv',modes+modes[::-1])


def worker_peaks(host,filename,order):
    runs = read(host,filename)
    assert [r['mode'] for r in runs]==order
    for j,r in enumerate(runs):
        assert int(r['order'])==j and int(r['peak_rss_bytes'])>0
        assert 0<float(r['first_ms'])<float(r['total_ms'])
        assert [int(r[k]) for k in ('requests','input_ids','generated_ids','same_results')]==[8,44,104,1]
    summary = []
    for mode in dict.fromkeys(order):
        pairs = [r for r in runs if r['mode']==mode]
        rss = [int(x['peak_rss_bytes'])/2**20 for x in pairs]
        summary.append(dict(host=host,mode=mode,workers=len(pairs),median_mib=median(rss),
                            min_mib=min(rss),max_mib=max(rss),
                            median_total_ms=median(float(x['total_ms']) for x in pairs)))
    return summary


def compare(host, b, name, candidate, samples, chosen):
    def ratios(field):
        return [float(x[field])/float(y[field]) for x,y in zip(samples,chosen,strict=True)]
    speed = ratios('decode_ms')
    whole = ratios('total_ms')
    return dict(host=host,batch=b,base=name,chosen=candidate,
                decode_speedup=geometric_mean(speed),decode_wins=sum(x>1 for x in speed),
                min_pair=min(speed),max_pair=max(speed),
                total_speedup=geometric_mean(whole),total_wins=sum(x>1 for x in whole),
                pairs=len(speed))


def main():
    timings, paired, isolated, resident, memory = [], [], [], [], []
    for host in HOSTS:
        replay = read(host,'au-screen.csv')
        selected = choose(replay)
        assert list(selected.values())==['row','panel4','joint8']
        isolated.extend(screen(host,replay,selected))
        data = read(host,'au-live.csv')
        short = read(host,'au-resident.csv')
        validate(host,data,selected)
        validate(host,short,selected,True)
        memory.extend(memory_checks(host))
        for b in BATCHES:
            candidate = selected[b]
            chosen = measurements(data,b,candidate)
            for name in ['stock','prior','row','panel4' if b==1 else candidate]:
                samples = measurements(data,b,name)
                assert len(samples)==len(chosen)==8
                def middle(field):
                    return median(float(x[field]) for x in samples)
                timings.append(dict(host=host,batch=b,method=name,chosen=int(name==candidate),
                                    median_tps=middle('tokens_per_s'),median_first_ms=middle('first_ms'),
                                    median_decode_ms=middle('decode_ms'),median_total_ms=middle('total_ms'),
                                    verified_logits=sum(int(x['checked_logits']) for x in data
                                                        if x['method']==name and int(x['batch'])==b)))
                if name!=candidate:
                    paired.append(compare(host,b,name,candidate,samples,chosen))
            prior = measurements(short,b,'prior')
            target = measurements(short,b,candidate)
            assert len(prior)==len(target)==4
            row = compare(host,b,'prior',candidate,prior,target)
            for label,group in [('base',prior),('chosen',target)]:
                row[label+'_median_tps'] = median(float(x['tokens_per_s']) for x in group)
            resident.append(row)
    save('au-screen',isolated)
    save('au-summary',timings)
    save('au-paired',paired)
    save('au-resident',resident)
    save('au-memory',memory)
    print('AU verified two hosts, 210 head measurements including warmups, 96 full checks, '
          '240 timed runs, 16 boundary cases and 12 worker peaks.')


if __name__ == '__main__':
    main()
