"""Audit AU2 isolated kernels and interleaved full completions from the public CSVs."""
from statistics import median, geometric_mean
from itertools import permutations
from analyze import HOSTS, OUT, groups, rates, read, save
from au_summary import worker_peaks

VOCAB = 151936
CASES = (('uniform',1),('uniform',4),('uniform',8),('mixed',8))
EXTRA = {'pi4':3,'m1':4}


def screen(host):
    data = groups(read(host,'au2-screen.csv'),'matrix','batch')
    assert len(data)==6
    result = []
    for model,(width,m) in dict(gate=(1024,3072),down=(3072,1024),head=(1024,VOCAB)).items():
        for b in (4,8):
            rows = data[model,str(b)]
            tags = ['cache','direct4','panel4']
            tags += ['lane4'] if host=='m1' else ['stream4','aligned4']
            if b==8:
                if model!='head':
                    tags.append('tile8')
                tags += ['direct8','panel8']
                if host=='m1':
                    tags.append('lane8')
            n = len(tags)
            assert len(rows)==n*(n+1)
            for i,r in enumerate(rows):
                turn,j = divmod(i,n)
                assert [int(r[k]) for k in ('round','order','width','rows','repeats','checked_outputs')]==[
                    turn-1,j,width,m,1 if model=='head' else 3,m*b]
                p = (j+1)//2 if j%2 else (n-j//2)%n
                assert r['method']==tags[(p+max(0,turn-1))%n] and float(r['ms'])>0
            stats = {tag:median(float(r['ms']) for r in rows[n:] if r['method']==tag) for tag in tags}
            for tag,ms in stats.items():
                result.append(dict(host=host,matrix=model,batch=b,method=tag,rounds=n,
                                   median_ms=ms,speedup=stats['cache']/ms,
                                   selected=int(tag==(f'lane{b}' if host=='m1' else 'stream4'))))
    return result


def compare(host,pilot=False):
    data = groups(read(host,'au2-pilot.csv' if pilot else 'au2-live.csv'),'group','batch')
    assert len(data)==4
    extra = EXTRA[host]
    output = []
    for case,batch in CASES:
        rows = data[case,str(batch)]
        assert len(rows)==44
        generated = 52 if case=='mixed' else 20 if batch==1 else 10*batch
        measurements = {}
        for i,x in enumerate(rows):
            method = x['method']
            if i<12:
                set_id = i//6
                r,j = -1,i%3
                threads = (2,extra)[i//3%2]
                expected = ('stock','cache','cache2')[j]
            else:
                r,idx = divmod(i-12,8)
                set_id,j = (r+idx//4)%2,idx%4
                code = ([0,1,3,2][j]+r+2*set_id)%4
                threads = (2,extra)[code//2]
                expected = ('cache','cache2')[code%2]
                measurements[threads,method,set_id,r] = x
            assert method==expected
            active = method=='cache2' and (pilot or host=='m1' or batch>4)
            assert x['kernel']==(('lane8' if host=='m1' else 'stream4') if active else 'original')
            assert [int(x[k]) for k in ('set','round','order','threads','decisions','generated_ids','steps')]==[
                set_id,r,j,threads,generated,generated,19 if batch==1 else 9]
            assert x['input_ids']==rows[set_id*6]['input_ids'] and int(x['input_ids'])>0
            checked = generated*VOCAB if r<0 else 0
            assert int(x['checked_logits'])==checked
            assert int(x['head_outputs'])==(checked if method!='stock' else 0)
            assert (int(x['body_chunks'])>0)==(r<0 and method!='stock')
            first,dec,total = [float(x[k]) for k in ('first_ms','decode_ms','total_ms')]
            assert first>0 and dec>0 and abs(first+dec-total)<.001
            assert abs(float(x['tokens_per_s'])-1000*(generated-batch)/dec)<1e-5
        for base,new in ((2,2),(extra,extra),(2,extra)):
            def pairs(n,name):
                return [measurements[n,name,s,r] for s in range(2) for r in range(4)]
            a,b = pairs(base,'cache'),pairs(new,'cache2')
            def ratios(key):
                return [float(x[key])/float(y[key]) for x,y in zip(a,b,strict=True)]
            times = ratios('total_ms')
            output.append(dict(host=host,group=case,batch=batch,cache_threads=base,cache2_threads=new,
                               trials=len(a),ids_per_group=generated,checked_logits=2*generated*VOCAB,
                               cache_first_ms=median(rates(a,'first_ms')),cache2_first_ms=median(rates(b,'first_ms')),
                               cache_decode_tps=median(rates(a,'tokens_per_s')),
                               cache2_decode_tps=median(rates(b,'tokens_per_s')),
                               cache_total_ms=median(rates(a,'total_ms')),cache2_total_ms=median(rates(b,'total_ms')),
                               paired_decode=geometric_mean(ratios('decode_ms')),
                               paired_total=geometric_mean(times),wins=sum(x>1 for x in times)))
    lines = (OUT/host/'au2-worker.info').read_text().splitlines()
    assert lines==[f'PASS cache2, {n} threads, 1/3/4/8 inputs, decreasing batch, '
                   '257-token group, UTF-8, recovery and stock agreement' for n in (2,extra)]
    return output


def boundaries(host):
    data = read(host,'au2-boundary.csv')
    assert len(data)==20
    for i,x in enumerate(data[:4]):
        n = 45 if i<2 else 77
        p = 13+i%2
        assert x['mode']=='probe' and int(x['previous_ids'])==int(x['input_ids'])==n
        assert int(x['retained'])==p and int(x['evaluated'])==n-p
        assert int(x['checked_logits'])==VOCAB and 0<=int(x['different_logits'])<=VOCAB
        assert float(x['max_abs_error'])>=0 and int(x['changed_top1']) in (0,1)
        if p==13:
            assert int(x['different_logits'])==0 and float(x['max_abs_error'])==0

    def floor(n):
        return 64 if n>=64 else 32 if n>=32 and host=='m1' else 1

    pairs = [(2,3),(9,8),(30,31),(31,32),(32,31),(32,33),(45,47),(62,63),
             (63,64),(64,63),(64,65),(75,77),(96,105),(128,129),(172,174),(240,249)]
    for x,(a,b) in zip(data[4:],pairs,strict=True):
        assert x['mode']=='worker' and int(x['previous_ids'])==a and int(x['input_ids'])==b
        kept = min(a-1,b-floor(b)) if floor(a)==floor(b) else 0
        assert int(x['retained'])==kept and int(x['evaluated'])==b-kept
        assert int(x['checked_logits'])==2*VOCAB and int(x['different_logits'])==0
        assert float(x['max_abs_error'])==0 and int(x['changed_top1'])==0


def sessions(host):
    data = groups(read(host,'au2-session.csv'),'scenario')
    assert set(data)=={('short',),('passage',),('unrelated',)}
    result = []
    for (name,),rows in data.items():
        assert len(rows)==66
        totals = {}
        for (r,method),trial in groups(rows,'round','method').items():
            turn = int(r)
            assert [int(x['request']) for x in trial]==[0,1,2]
            expected = ('stock','cache','cache2','reuse') if turn==-1 else list(
                permutations(('cache','cache2','reuse')))[turn]
            assert all(int(x['order'])==expected.index(method) for x in trial)
            for i,x in enumerate(trial):
                assert x['input_ids']==rows[i]['input_ids'] and int(x['generated'])==8
                assert int(x['retained'])+int(x['evaluated'])==int(x['input_ids'])
                eligible = name!='unrelated'
                if name=='passage' and method=='reuse' and i>0:
                    assert int(x['evaluated'])==64
                assert (int(x['retained'])>0)==(method=='reuse' and eligible and i>0)
                assert int(x['checked_logits'])==(8*VOCAB if turn==-1 else 0)
                assert 0<float(x['first_ms'])<float(x['total_ms'])
            if turn>=0:
                totals[method,turn] = {k:sum(rates(trial,k)) for k in ('input_ids','retained','evaluated',
                                                                         'total_ms','first_ms')}
        assert len(totals)==18
        for method in ('cache','cache2','reuse'):
            current = [totals[method,r] for r in range(6)]
            ratios = [totals['cache',r]['total_ms']/x['total_ms'] for r,x in enumerate(current)]
            isolated = [totals['cache2',r]['total_ms']/x['total_ms'] for r,x in enumerate(current)]
            for k in ('input_ids','retained','evaluated'):
                assert len(set(rates(current,k)))==1
            result.append(dict(host=host,scenario=name,method=method,requests=3,rounds=6,
                               prompt_ids=int(current[0]['input_ids']),reused_ids=int(current[0]['retained']),
                               evaluated_ids=int(current[0]['evaluated']),generated=24,
                               median_prefill_ms=median(rates(current,'first_ms')),
                               median_total_ms=median(rates(current,'total_ms')),
                               paired_vs_cache=geometric_mean(ratios),wins_vs_cache=sum(t>1 for t in ratios),
                               paired_vs_cache2=geometric_mean(isolated),wins_vs_cache2=sum(t>1 for t in isolated)))
    return result


if __name__=='__main__':
    for host in HOSTS:
        boundaries(host)
    save('au2-screen',[row for host in HOSTS for row in screen(host)])
    save('au2-pilot',[row for host in HOSTS for row in compare(host,True)])
    save('au2-live',[row for host in HOSTS for row in compare(host)])
    save('au2-session',[row for host in HOSTS for row in sessions(host)])
    order = ['cache','cache2','cache2','cache','cache2','cache','cache','cache2']
    save('au2-memory',[row for host in HOSTS for row in worker_peaks(host,'au2-memory.csv',order)])
    print('AU2 verified 704 group runs, 396 session requests including warm checks and 16 worker peaks')
