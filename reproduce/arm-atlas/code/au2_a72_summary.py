"""Rebuild the optional Pi 4 scheduling comparison from raw records."""
from statistics import median, geometric_mean

from analyze import OUT, groups, rates, read, save
from au_summary import worker_peaks
from au2_summary import VOCAB


def ratios(base, test, key):
    return [float(a[key])/float(b[key]) for a,b in zip(base,test,strict=True)]


def screen():
    data = groups(read('pi4','au2-a72-screen.csv'),'matrix','batch')
    assert len(data)==6
    result = []
    selected = {'gate':'pair8','down':'pair8','head':'chain4'}
    estimates = [{},{}]
    for matrix,width,nrows,copies in [('gate',1024,3072,56),('down',3072,1024,28),('head',1024,VOCAB,1)]:
        for b in (4,8):
            tags = ['stream4','pair','four']
            if matrix=='head':
                tags.extend(['fold','chain','chain4'])
                if b==8: tags.append('chain8')
            else:
                tags.extend(['twoRows','twoPairs'])
                if b==8: tags.append('eight')
            if b==8: tags.append('pair8')
            n = len(tags)
            rows = data[matrix,str(b)]
            assert len(rows)==n*(n+1)
            for i,r in enumerate(rows):
                turn,j = divmod(i,n)
                pos = (j+1)//2 if j%2 else (n-j//2)%n
                assert r['method']==tags[(pos+max(0,turn-1))%n]
                assert [int(r[k]) for k in ('round','order','width','rows','repeats','checked_outputs')]==[
                    turn-1,j,width,nrows,1 if matrix=='head' else 3,nrows*b]
                assert float(r['ms'])>0
            pairs = groups(rows[n:],'method')
            base = pairs['stream4',]
            for tag in tags:
                trial = pairs[tag,]
                assert [int(t['round']) for t in trial]==list(range(n))
                speed = ratios(base,trial,'ms')
                ratio = geometric_mean(speed)
                if b==8:
                    bucket = estimates[int(matrix=='head')]
                    bucket[tag] = bucket.get(tag,0.)+copies*median(rates(base,'ms'))/ratio
                result.append(dict(matrix=matrix,batch=b,method=tag,rounds=n,
                                   median_ms=median(rates(trial,'ms')),paired_vs_stream=ratio,
                                   wins=sum(v>1 for v in speed),selected=int(b==8 and selected[matrix]==tag)))
    best = [min(t,key=t.get) for t in estimates]
    ratio = sum(t['stream4'] for t in estimates)/sum(min(t.values()) for t in estimates)
    assert best==[selected['gate'],selected['head']] and ratio>1.04
    print('Screen estimate',round(ratio,4),'for',*best)
    return result


def compare():
    series = groups(read('pi4','au2-a72-live.csv'),'group')
    assert set(series)=={('uniform',),('mixed',)}
    methods = ('stock','cache','cache2','a72')
    kernels = ('original','original','stream4','pair8-chain4')
    result = []
    for case,ids in (('uniform',80),('mixed',52)):
        rows = series[case,]
        assert len(rows)==88
        samples = {}
        for i,x in enumerate(rows):
            if i<16:
                s,j,r,threads = i//8,i%4,-1,2+i//4%2
                method = j
            else:
                r,idx = divmod(i-16,12)
                s,j = (r+idx//6)%2,idx%6
                code = ([0,1,5,2,4,3][j]+r+3*s)%6
                method,threads = 1+code%3,2+code//3
                samples[threads,method,s,r] = x
            assert x['method']==methods[method] and x['kernel']==kernels[method]
            assert [int(x[k]) for k in ('batch','set','round','order','threads','decisions','generated_ids','steps')]==[
                8,s,r,j,threads,ids,ids,9]
            assert x['input_ids']==rows[8*s]['input_ids'] and int(x['input_ids'])>0
            checks = ids*VOCAB if r<0 else 0
            assert int(x['checked_logits'])==checks
            assert int(x['head_outputs'])==(checks if method else 0)
            assert (int(x['body_chunks'])>0)==bool(r<0 and method)
            first,dec,total = [float(x[k]) for k in ('first_ms','decode_ms','total_ms')]
            assert first>0 and dec>0 and abs(first+dec-total)<.001
            assert abs(float(x['tokens_per_s'])-1000*(ids-8)/dec)<1e-5
        for threads in (2,3):
            def ordered(method):
                return [samples[threads,method,s,r] for s in range(2) for r in range(6)]
            current = ordered(3)
            for base in (1,2):
                previous = ordered(base)
                decode = ratios(previous,current,'decode_ms')
                whole = ratios(previous,current,'total_ms')
                result.append(dict(group=case,threads=threads,reference=methods[base],
                                   pairs=len(whole),checked_logits=2*ids*VOCAB,
                                   baseline_tps=median(rates(previous,'tokens_per_s')),
                                   a72_tps=median(rates(current,'tokens_per_s')),
                                   baseline_ms=median(rates(previous,'total_ms')),
                                   a72_ms=median(rates(current,'total_ms')),
                                   paired_decode=geometric_mean(decode),decode_wins=sum(v>1 for v in decode),
                                   paired_total=geometric_mean(whole),total_wins=sum(v>1 for v in whole)))
    return result


if __name__=='__main__':
    save('au2-a72-screen',screen())
    save('au2-a72-live',compare())
    lines = (OUT/'pi4'/'au2-a72-worker.info').read_text().splitlines()
    assert lines==[f'PASS cache2, {n} threads, 1/3/4/8 inputs, decreasing batch, '
                   '257-token group, UTF-8, recovery and stock agreement' for n in (2,3)]
    order = ['cache','cache2','cache2','cache','cache2','cache','cache','cache2']
    peaks = worker_peaks('pi4','au2-a72-memory.csv',order)
    peaks[1]['mode'] = 'a72'
    save('au2-a72-memory',peaks)
    print('A72 verified 286 screen rows, 176 group runs, two worker checks and eight worker peaks')
