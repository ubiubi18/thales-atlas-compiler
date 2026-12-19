"""Audit local runner trials and derive paired warm-batch summaries without loading the model."""
import itertools
from math import exp, isfinite, log
from statistics import median, geometric_mean
from analyze import HOSTS, read, save, groups


def summarize(host, protocol):
    records=read(host,'local-'+protocol+'.csv')
    assert len(records)==50
    timed=[]
    checks=[]
    cases=[('single',1,5,3), ('independent',5,46,39), ('passage',4,153,36),
           ('long',8,288,8), ('duplicates',3,10,6)]
    for name,n,prompts,decisions in cases:
        rows=[r for r in records if r['case']==name]
        modes=['stock','shared'] if n==1 else ['stock','shared','prefix']
        assert all(int(r['requests'])==n for r in rows)
        check=[r for r in rows if r['round']=='-1']
        assert [r['mode'] for r in check]==modes
        assert {int(r['prompt_tokens']) for r in rows}=={prompts}
        assert {int(r['stock_decisions']) for r in rows}=={decisions}
        assert all(r['mode'] in modes and int(r['process_peak_kib'])>0 for r in rows)
        for r in rows:
            assert 0 < float(r['prefill_ms']) <= float(r['total_ms']) and isfinite(float(r['total_ms']))
            assert 0 <= int(r['same_ids']) <= min(decisions,int(r['decisions']))
            assert int(r['evaluated'])==int(r['prompt_tokens'])-(n-1)*int(r['prefix_tokens'])
            if r['mode']!='prefix' or name=='independent':
                assert int(r['prefix_tokens'])==0 and r['same_ids']==r['stock_decisions']==r['decisions']
        for r in check[1:]:
            m=r['mode']
            kernel=int(r['kernel_exact_logits'])
            assert kernel==int(r['decisions'])*151936
            if name in ('independent','passage'):
                assert int(r['shared_tiles'])>0
            if m=='prefix':
                assert 0<=int(r['prefix_identical'])<=int(r['prefix_compared'])<=kernel
                if name=='passage':
                    assert int(r['prefix_tokens'])==33 and int(r['evaluated'])==54
            checks.append(dict(host=host,protocol=protocol,case=name,mode=m,
                    kernel_exact_logits=kernel,stock_decisions=r['stock_decisions'],
                    matching_ids_vs_unsplit_stock=r['same_ids'],
                    same_history_logits=int(r['prefix_compared']) if m=='prefix' else kernel,
                    identical_logits_vs_unsplit_stock=int(r['prefix_identical']) if m=='prefix' else kernel,
                    max_abs_vs_unsplit_stock=float(r['prefix_max_abs_error'])))
        active=[r for r in rows if r['round']!='-1']
        if name not in ('independent','passage'):
            assert not active
            continue
        by_round=groups(active,'round')
        assert len(active)==18 and set(by_round)=={(str(i),) for i in range(6)}
        assert {tuple(x['mode'] for x in group) for group in by_round.values()}==set(itertools.permutations(modes))
        for group in by_round.values():
            assert [int(r['position']) for r in group]==[0,1,2]
        by_mode={m:sorted((r for r in active if r['mode']==m),key=lambda r:int(r['round'])) for m in modes}
        for m,subset in by_mode.items():
            control=check[modes.index(m)]
            for key in ('decisions','same_ids','evaluated','steps'):
                assert all(r[key]==control[key] for r in subset)
            base=by_mode['stock']
            latency=[float(r['total_ms']) for r in subset]
            prefill=[float(r['prefill_ms']) for r in subset]
            decode=[a-b for a,b in zip(latency,prefill)]
            ratios=[float(b['total_ms'])/v for b,v in zip(base,latency)]
            logs=[log(v) for v in ratios]
            resampled=sorted(exp(sum(x)/6) for x in itertools.product(logs,repeat=6))
            timed.append(dict(host=host,protocol=protocol,case=name,mode=m,requests=n,
                    prompt_tokens=int(subset[0]['prompt_tokens']),evaluated=int(subset[0]['evaluated']),
                    decisions=int(subset[0]['decisions']),matching_ids=int(subset[0]['same_ids']),
                    prefill_ms=median(prefill),decode_ms=median(decode),total_ms=median(latency),
                    paired_rate_vs_stock=geometric_mean(ratios),wins=sum(v>1 for v in ratios),
                    resample_low=resampled[int(.025*len(resampled))],
                    resample_high=resampled[int(.975*len(resampled))]))
    return timed,checks


if __name__=='__main__':
    items=[summarize(h,p) for h in HOSTS for p in ('split','fused')]
    save('local-summary',[r for a,b in items for r in a])
    save('local-checks',[r for a,b in items for r in b])
    print('Local worker checks and paired timings verified.')
