"""Audit archived matched trials and regenerate the CSV summaries with Python 3."""
import csv, sys, itertools, math
from collections import defaultdict, Counter
from pathlib import Path
from statistics import median, geometric_mean

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"
HOSTS=["pi4","m1"]
if not __debug__: raise SystemExit("use ordinary Python")
def read(host,file):
    with (OUT/host/file).open() as f:return list(csv.DictReader(f))

def save(name,rows):
    assert rows
    with (OUT/(name+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader()
        for row in rows:
            w.writerow({k:round(v,7) if isinstance(v,float) else v for k,v in row.items()})

def groups(rows,*keys):
    g=defaultdict(list)
    for r in rows:g[tuple(r[k] for k in keys)].append(r)
    return g

def rates(records,k):
    return [float(r[k]) for r in records]

def live(host,stage):
    data=read(host,stage+'-live.csv')
    assert len({r['logits_sha256'] for r in data})==1
    assert {r['prompt'] for r in data}=={'0','1'}
    for _,rows in groups(data,'prompt').items():
        assert len({r['ids_sha256'] for r in rows})==1
    result={}
    for (name,),rows in groups(data,'runner').items():
        assert len(rows)==12 and len(groups(rows,'round','prompt'))==12
        assert {int(r['round']) for r in rows}==set(range(6))
        assert all(abs(float(r['total_ms'])-float(r['first_ms'])-float(r['decode_ms']))<1 for r in rows)
        result[name]={(int(r['round']),int(r['prompt'])):r for r in rows}
    return result

def aj():
    summary=[];sweep=[];lookup=[]
    for host in HOSTS:
        info=(OUT/host/'aj.info').read_text()
        assert 'matched all matrix outputs' in info and 'matrix_count 197' in info
        fields=next(line for line in info.splitlines() if 'matrix_count' in line).split()
        params=int(fields[3]);weights=int(fields[5])
        d=read(host,'aj.csv');g=groups(d,'measure','threads')
        assert len(g)==(25 if host=='pi4' else 32)
        values={}
        for (measure,threads),rows in g.items():
            assert sorted(int(r['round']) for r in rows)==list(range(7))
            vals=rates(rows,'rate_giga_per_s')
            assert all(math.isclose(float(r['work'])/1e6/float(r['ms']),v,rel_tol=1e-6) for r,v in zip(rows,vals))
            values[measure,int(threads)]=median(vals)
            sweep.append(dict(host=host,measure=measure,threads=threads,median=median(vals),low=min(vals),high=max(vals)))
        rows=live(host,'aj')['stock'].values()
        tps=median(23000/t for t in rates(rows,'decode_ms'))
        bw=values['bytes_201326592',2]
        int8=values['int8_ops',2];fp32=values['fma_ops',2]
        bytelimit=1e9*bw/weights
        oplimit=1e9*int8/(2*params)
        summary.append(dict(host=host,threads=2,params=params,weight_bytes=weights,read_GBs=bw,fp32_GFLOPs=fp32,
                       int8_GOPs=int8,stream_tokens_s=bytelimit,integer_tokens_s=oplimit,
                       roof_proxy=min(bytelimit,oplimit),stock_tps=tps,logical_GBs=tps*weights/1e9,
                       proxy_pct=100*tps/min(bytelimit,oplimit)))
        entries=read(host,'aj-lookup.csv')
        for (size,),rows in groups(entries,'groups').items():
            assert len(rows)==18 and len({r['checksum'] for r in rows})==1
            by=groups(rows,'packed');x=[median(rates(by[str(i),],'ms_per_million_groups')) for i in [0,1]]
            lookup.append(dict(host=host,groups=size,expanded_ms_million=x[0],packed_ms_million=x[1],packed_speedup=x[0]/x[1]))
    save('aj-summary',summary);save('aj-sweep',sweep);save('aj-lookup',lookup)


def paired_bounds(ratios):
    # Resample whole rounds, retaining the two prompt results together.
    means=[(math.log(ratios[k,0])+math.log(ratios[k,1]))/2 for k in range(6)]
    vals=sorted(math.exp(sum(combo)/6) for combo in itertools.product(means,repeat=6))
    return math.exp(sum(means)/6),vals[int(.025*len(vals))],vals[int(.975*len(vals))]

def ak():
    from choose_kernel import ranking
    bench=[];runs=[];contrasts=[]
    for host in HOSTS:
        trial=read(host,'ak-train.csv')
        order=ranking(trial)
        pick=next(v for _,v in order if v not in ('stock','ag'))
        for phase in ('train','eval'):
            rows=read(host,'ak-'+phase+'.csv')
            ranks=ranking(rows)
            names={v for _,v in ranks}
            if phase=='eval': assert names=={'stock','ag',pick}
            assert len(rows)==len(names)*(80 if phase=='eval' else 32)
            for score,v in ranks:
                sub=[r for r in rows if r['variant']==v]
                shape=groups(sub,'matrix')
                bench.append(dict(host=host,phase=phase,variant=v,selected=int(v==pick),balanced_vs_ag=score,
                        gate_ms=median(rates(shape['gate',],'ms')),down_ms=median(rates(shape['down',],'ms')),
                        checked_final_rows=sum(int(r['rows']) for r in sub)))
        run=live(host,'ak')
        assert set(run)=={'stock','previous','tuned'}
        for name,records in run.items():
            items=list(records.values())
            speed=[23000/float(r['decode_ms']) for r in items]
            runs.append(dict(host=host,runner=name,pick=pick,decode_tps=median(speed),min_tps=min(speed),
                max_tps=max(speed),first_ms=median(rates(items,'first_ms')),total_ms=median(rates(items,'total_ms')),
                peak_MiB=max(rates(items,'rss_kib'))/1024,checked_logits=32*151936))
        for name,ref in [('tuned','stock'),('tuned','previous'),('previous','stock')]:
            for metric in ('decode_ms','total_ms'):
                rat={k:float(run[ref][k][metric])/float(r[metric]) for k,r in run[name].items()}
                gm,lo,hi=paired_bounds(rat)
                contrasts.append(dict(host=host,runner=name,base=ref,time=metric,wins=sum(v>1 for v in rat.values()),
                    pairs=len(rat),paired_speedup=gm,round_resample_low=lo,round_resample_high=hi))
    save('ak-kernels',bench);save('ak-summary',runs);save('ak-paired',contrasts)


def long_control():
    data=read('m1','ak-long.csv')
    assert len(data)==18 and len({r['ids_sha256'] for r in data})==1
    assert len({r['logits_sha256'] for r in data})==1
    assert len({r['prompt_ids'] for r in data})==1
    g=groups(data,'runner')
    assert set(g)=={('release',),('matched',),('tuned',)}
    summary=[]
    for (name,),rows in g.items():
        assert sorted(int(r['round']) for r in rows)==list(range(6))
        xs=rates(rows,'decode_ms')
        ts=rates(g['tuned',],'decode_ms')
        summary.append(dict(host='m1',runner=name,prompt=rows[0]['prompt_ids'],output=96,
              decode_tps=median(95000/t for t in xs),first_ms=median(rates(rows,'first_ms')),
              total_ms=median(rates(rows,'total_ms')),paired_tuned_vs_runner=geometric_mean(x/t for x,t in zip(xs,ts)),
              tuned_wins=sum(x>t for x,t in zip(xs,ts))))
    save('ak-long',summary)


def one_al(host):
    data=read(host,'al.csv')
    assert len(data)==432
    micro=[]
    names=['stock','direct','solo','shared_decode','cartesian','thales']
    for (matrix,b),table in groups(data,'matrix','batch').items():
        by=groups(table,'method')
        assert {k[0] for k in by}==set(names)
        for k,r in by.items():
            assert sorted(int(v['round']) for v in r)==list(range(6))
            assert all(int(v['outputs'])==(3072 if matrix=='gate' else 1024)*int(b) and v['exact']=='1' for v in r)
        costs={name:median(rates(by[name,],'ms')) for name in names}
        micro.append(dict(host=host,matrix=matrix,batch=b,**{k+'_ms':v for k,v in costs.items()},
               thales_vs_direct=costs['direct']/costs['thales'],shared_vs_direct=costs['direct']/costs['shared_decode'],shared_vs_solo=costs['solo']/costs['shared_decode']))
    assert len(micro)==12
    data=read(host,'al-batch.csv');out=[]
    assert len(data)==120
    modes=['stock','direct','solo','shared']
    for (b,),table in groups(data,'batch').items():
        warm=[v for v in table if v['round']=='-1']
        assert len(warm)==4 and all(int(v['checked_logits'])==int(b)*3*151936 for v in warm)
        assert all(int(v['hook_chunks'])>0 for v in warm if v['mode']!='stock')
        if int(b)>1:assert next(int(v['shared_tiles']) for v in warm if v['mode']=='shared')>0
        measured=[v for v in table if v['round']!='-1']
        assert all(int(v['checked_ids'])==3*int(b) and
              math.isclose(float(v['tokens_per_s']),int(b)*3000/float(v['decode_ms']),rel_tol=1e-6) for v in measured)
        by=groups(measured,'mode')
        assert {k[0] for k in by}==set(modes)
        for m in modes:
            assert sorted(int(v['round']) for v in by[m,])==list(range(4))
            assert sorted(int(v['position']) for v in by[m,])==list(range(4))
        vals={m:median(rates(by[m,],'tokens_per_s')) for m in modes}
        shared=rates(by['shared',],'tokens_per_s')
        solo=rates(by['solo',],'tokens_per_s')
        direct=rates(by['direct',],'tokens_per_s')
        out.append(dict(host=host,batch=b,**{k+'_tps':v for k,v in vals.items()},
                shared_vs_stock=vals['shared']/vals['stock'],shared_vs_direct=vals['shared']/vals['direct'],
                shared_vs_solo=vals['shared']/vals['solo'],shared_step_ms=int(b)*1e3/vals['shared'],
                wins_vs_solo=sum(a>z for a,z in zip(shared,solo)),wins_vs_direct=sum(a>z for a,z in zip(shared,direct)),
                shared_min=min(shared),shared_max=max(shared),checked_per_mode=int(b)*3*151936))
    assert {int(r['batch']) for r in out}=={1,2,4,8,16,32}
    return micro,out

def al():
    results=[one_al(host) for host in HOSTS]
    save('al-matrices',[r for m,b in results for r in m])
    save('al-summary',[r for m,b in results for r in b])


def greedy(host):
    data=read(host,'al-greedy.csv')
    assert len(data)==21 and {int(r['ids']) for r in data}=={64}
    assert all(int(r['checked_logits'])==(64*151936 if r['round']=='-1' else 0) for r in data)
    runs=[r for r in data if r['round']!='-1']
    assert len({tuple(r['mode'] for r in trial) for trial in groups(runs,'round').values()})==6
    g=groups(runs,'mode')
    assert all(int(r['shared_tiles'])>0 for r in g['shared',])
    assert all(math.isclose(float(r['tokens_per_s']),60000/float(r['decode_ms']),rel_tol=1e-6) for r in runs)
    summary=[]
    for name in ['stock','solo','shared']:
        items=g[name,];assert len(items)==6
        xs=rates(items,'decode_ms')
        ts=rates(g['shared',],'decode_ms')
        cs=rates(items,'total_ms')
        ct=rates(g['shared',],'total_ms')
        summary.append(dict(host=host,mode=name,decode_tps=median(rates(items,'tokens_per_s')),
              first_ms=median(rates(items,'first_ms')),total_ms=median(cs),shared_vs_mode=geometric_mean(x/t for x,t in zip(xs,ts)),
              whole_shared_vs_mode=geometric_mean(x/t for x,t in zip(cs,ct)),
              shared_wins=sum(x>t for x,t in zip(xs,ts)),total_shared_wins=sum(x>t for x,t in zip(cs,ct))))
    return summary

def al_default():
    data=read('m1','al-default32.csv')
    assert len(data)==20 and all(r['batch']=='32' and r['hook_chunks']=='0' and r['shared_tiles']=='0' for r in data)
    x=rates([r for r in data if r['round']!='-1'],'tokens_per_s')
    save('al-default32',[dict(host='m1',batch=32,dispatch='BLAS',tps=median(x),min_tps=min(x),max_tps=max(x))])

def al_greedy():
    save('al-greedy',[v for host in HOSTS for v in greedy(host)])


def occupancy():
    d=read('m1','al-occupancy.csv')
    assert len(d)==len({r['tensor'] for r in d})==179
    for r in d:
        assert int(r['pairs'])==int(r['rows'])*int(r['width'])//2
        assert int(r['positions'])==int(r['width'])//2
        assert 0<=int(r['used_codes'])-int(r['used_directions'])<=15*int(r['positions'])
    s={k:sum(int(r[k]) for r in d) for k in ('pairs','diagonal','used_codes','used_directions','positions')}
    s.update(reduction_pct=(1-s['used_directions']/s['used_codes'])*100,
             mean_codes=s['used_codes']/s['positions'],mean_directions=s['used_directions']/s['positions'])
    save('al-occupancy',[s])


SEEDS={'101','211','307','419','523'}
BASE={'dense','small','thales8','even8','thales2','even2'}
def an_scores():
    history=read('m1','an-training.csv')
    assert len(history)==30*8
    for (seed,),rows in groups(history,'seed').items():
        assert seed in SEEDS and len({r['order_sha256'] for r in rows})==1
        assert {r['mode'] for r in rows}==BASE
    for _,rows in groups(history,'seed','mode').items():
        assert [int(r['step']) for r in rows]==list(range(512,4097,512))
        assert int(rows[-1]['observations'])==4194304 and len(rows[-1]['sha256'])==64
    rows=read('m1','an-test.csv')+read('m1','an-quant.csv')+read('m1','an-g16.csv')
    assert len(rows)==80 and {int(r['bytes_scored']) for r in rows}=={1291968}
    order=['dense','small','thales8','even8','thales2','even2','post_thales8','post_even8',
           'post_fp16','post_q8','dense_q4','dense_q4_g16','thales8_q8','even8_q8','thales2_q8','even2_q8']
    data={name:{r['seed']:r for r in rows if r['mode']==name} for name in order}
    from statistics import mean,stdev
    result=[]
    for name in order:
        records=data[name]
        assert set(records)==SEEDS
        sizes={int(r['bytes']) for r in records.values()}
        assert len(sizes)==1
        bpb=rates(records.values(),'bpb')
        assert all(0<b<8 for b in bpb)
        byte_count=sizes.pop()
        result.append(dict(mode=name,model_bytes=byte_count,saving_pct=100*(1-byte_count/int(data['dense']['101']['bytes'])),
                         bpb_mean=mean(bpb),bpb_sd=stdev(bpb),bpb_min=min(bpb),bpb_max=max(bpb),
                         byte_accuracy_pct=100*mean(rates(records.values(),'accuracy'))))
    save('an-summary',result)
    contrasts=[]
    for first,second in [('thales8','even8'),('thales2','even2'),('thales2','thales8'),('even2','even8'),
                         ('thales2','small'),('thales2','dense'),('thales8','post_thales8'),('even8','post_even8'),
                         ('thales2_q8','dense_q4'),('thales2_q8','dense_q4_g16'),('even2_q8','dense_q4'),('post_q8','dense')]:
        diff=[float(data[first][seed]['bpb'])-float(data[second][seed]['bpb']) for seed in sorted(SEEDS)]
        samples=sorted(sum(a)/5 for a in itertools.product(diff,repeat=5))
        contrasts.append(dict(model=first,reference=second,mean_delta_bpb=mean(diff),wins=sum(a<0 for a in diff),
                    seed_resample_low=samples[int(.025*len(samples))],seed_resample_high=samples[int(.975*len(samples))]))
    save('an-paired',contrasts)
    table=read('m1','an-usage.csv')
    assert len(table)==20
    counts=[]
    for (mode,),v in groups(table,'mode').items():
        assert {r['seed'] for r in v}==SEEDS
        assert all(int(r['groups'])==2048 and int(r['pairs'])==32768 for r in v)
        counts.append(dict(mode=mode,**{k:mean(rates(v,k)) for k in ('per_group','per_position','avg_uses_local','avg_uses_global')}))
    save('an-usage',counts)

def an_runtime():
    summary=[]
    for host in HOSTS:
        rows=read(host,'an_eval.csv')
        assert len(rows)==360
        for (mode,execution),values in groups(rows,'mode','execution').items():
            assert {r['seed'] for r in values}==SEEDS and mode in BASE
            assert len(values)==30 and len(groups(values,'seed','round'))==30
            assert all(int(r['checked_logits'])==65536 and int(r['positions'])==256 and float(r['max_abs_error'])<.001 for r in values)
            rate=median(256000/v for v in rates(values,'elapsed_ms'))
            summary.append(dict(host=host,mode=mode,execution=execution,bytes_s=rate,
                max_error=max(rates(values,'max_abs_error')),max_rmse=max(rates(values,'rmse')),
                positions=5*256,top1_matches=sum(int(r['matching_top1']) for r in values if r['round']=='0')))
        for r in summary:
            if r['host']!=host:continue
            base=next(x for x in summary if x['host']==host and x['mode']==r['mode'] and x['execution']=='expanded')
            r['vs_own_expanded']=r['bytes_s']/base['bytes_s']
    save('an-runtime',summary)


def cache_budget():
    """Logical per-token KV traffic, independent of how a backend tiles or pads attention."""
    from statistics import mean
    rows=[]
    for host in HOSTS:
        info,=read(host,'aj-kv.csv')
        assert info['key_type']==info['value_type']=='f16'
        assert (int(info['layers']),int(info['kv_heads']),int(info['head_width']))==(28,8,128)
        kv=int(info['key_bytes'])+int(info['value_bytes'])
        assert kv==28*8*128*2*2
        # The 23 causal steps read positions 1..23 after prefill. Count one new write.
        mean_prompt=mean(rates(read(host,'aj-live.csv'),'tokens_in'))
        total=next(r for r in read('','aj-summary.csv') if r['host']==host)
        weights=int(total['weight_bytes'])
        for label,positions in [('short_mean',mean_prompt+12),('context_256',256),('context_4096',4096)]:
            traffic=(positions+1)*kv
            rows.append(dict(host=host,scenario=label,bytes_per_cached_position=kv,
                    read_positions=positions,read_plus_write_bytes=traffic,logical_weight_bytes=weights,
                    kv_vs_weights_pct=100*traffic/weights,combined_stream_tps=float(total['read_GBs'])*1e9/(weights+traffic)))
    save('aj-cache',rows)


def greedy_ranges():
    table=[]
    for host in HOSTS:
        rows=[r for r in read(host,'al-greedy.csv') if r['round']!='-1']
        by={(r['mode'],int(r['round'])):r for r in rows}
        assert len(by)==18
        for mode in ('stock','solo'):
            for metric in ('decode_ms','total_ms'):
                ratios=[float(by[mode,i][metric])/float(by['shared',i][metric]) for i in range(6)]
                logs=[math.log(r) for r in ratios]
                draws=sorted(math.exp(sum(x)/6) for x in itertools.product(logs,repeat=6))
                table.append(dict(host=host,base=mode,metric=metric,shared_speedup=geometric_mean(ratios),
                        shared_wins=sum(x>1 for x in ratios),rounds=6,
                        resample_low=draws[int(.025*len(draws))],resample_high=draws[int(.975*len(draws))]))
    save('al-greedy-paired',table)


def hardware():
    from statistics import mean, stdev
    from am_spec import BANKS, CORES, VARIANTS, weight_width, bank_width, accumulation_width
    from am_route import measurements
    import json
    translation={'dense4':'dense_q4_g16','dense8':'post_q8','even17':'even2_q8'}
    ref=read('m1','an-test.csv')+read('m1','an-quant.csv')+read('m1','an-g16.csv')
    originals={(r['mode'],r['seed']):float(r['bpb']) for r in ref}
    for prefix in ('am-', 'am-bank-', 'am-pipe-'):
        bank=prefix!='am-'
        modes=BANKS if bank else CORES
        test=read('m1',prefix+'rtl.csv')
        assert test==read('pi4',prefix+'rtl.csv')
        folds=groups(test,'mode')
        assert set(k[0] for k in folds)==set(modes)
        routes=read('m1',prefix+'routes.csv')
        raw_reports=json.loads((OUT/'m1'/(prefix+'reports.json')).read_text())
        assert len(routes)==len(raw_reports)==len(modes)*3
        for r in routes:
            item=raw_reports[r['mode']+'-'+r['seed']]
            for field,value in measurements(item).items():
                assert math.isclose(float(r[field]),value,rel_tol=1e-8),field
        scores=read('m1','am-bank-quality.csv' if bank else 'am-quality.csv')
        if prefix=='am-pipe-':
            previous=read('m1','am-bank-rtl.csv')
            assert len(previous)==len(test)
            for x,y in zip(previous,test):
                assert all(x[k]==v for k,v in y.items() if k!='elapsed_to_last_pair')
                assert int(y['elapsed_to_last_pair'])-int(x['elapsed_to_last_pair'])==(1 if y['mode']=='dense4_pack' else 2)
        assert len(scores)==len(BANKS if bank else VARIANTS)*5
        assert {int(r['bytes_scored']) for r in scores}=={1291968}
        report=[]
        for name in modes:
            cases=folds[name,]
            assert all(int(x['errors'])==0 and len(x['outputs_sha256'])==64 for x in cases)
            if bank:
                assert [int(r['trial']) for r in cases]==[0,1,2]
                assert all(int(r['inputs'])==2048 and int(r['checked_lanes'])==896 for r in cases)
                assert {int(r['elapsed_to_last_pair'])-int(r['bubbles']) for r in cases}=={int(cases[0]['elapsed_to_last_pair'])}
                assert len({r['setup_cycles'] for r in cases})==1
                assert int(cases[2]['bubbles'])>0
                bits=bank_width(name)
            else:
                trial,=cases
                assert int(trial['trained'])==40 and int(trial['bubbles'])>0
                assert int(trial['frames'])==96+(8192 if name=='dense4_pack' else 0)
                assert int(trial['checked_lanes'])==16*int(trial['frames'])
                bits=accumulation_width(name)
            row=[r for r in routes if r['mode']==name]
            assert [int(r['seed']) for r in row]==[1,2,3]
            assert len({r['rtlil_sha256'] for r in row})==1
            assert all(int(r['accumulator_bits'])==bits and int(r['weight_bits'])==weight_width(name) for r in row)
            attrs={}
            for key in ('multipliers','comb','ff','ram'):
                vals={int(v[key]) for v in row}
                assert len(vals)==1
                attrs[key]=vals.pop()
            assert (attrs['ram']>0)==bank
            mhz=rates(row,'estimated_mhz')
            key='dense4' if name=='dense4_pack' and not bank else name
            cases_q=[r for r in scores if r['mode']==key]
            assert {r['seed'] for r in cases_q}==SEEDS
            if bank:
                assert all(1<=int(r['lowest_gain'])<=int(r['highest_gain'])<=65535 for r in cases_q)
            bpb=rates(cases_q,'bpb')
            orig=translation.get('dense4' if name=='dense4_pack' else name,'thales2_q8')
            diff=[float(r['bpb'])-originals[orig,r['seed']] for r in cases_q]
            info=dict(mode=name,lanes_checked_per_host=sum(int(r['checked_lanes']) for r in cases),**attrs,
                      target_passes=sum(v>=100 for v in mhz),est_mhz_median=median(mhz),
                      est_mhz_min=min(mhz),est_mhz_max=max(mhz),test_bpb=mean(bpb),test_bpb_sd=stdev(bpb),
                      delta_vs_float_activation=mean(diff),accuracy_pct=100*mean(rates(cases_q,'accuracy')))
            if bank:
                duration=int(cases[0]['elapsed_to_last_pair'])
                setup=int(cases[0]['setup_cycles'])
                scalars=4096 if name=='dense4_pack' else 896
                info.update(resident_bytes=2048*weight_width(name)//8+scalars*2,
                            setup_cycles=setup,uninterrupted_cycles=duration,
                            replay_us_at_estimate=duration/median(mhz),
                            setup_us_at_estimate=setup/median(mhz))
            else:
                info.update(delay_edges=int(trial['delay']),weight_bits=weight_width(name))
            report.append(info)
        save(prefix+'summary',report)


if __name__=='__main__':
    aj()
    cache_budget()
    ak()
    long_control()
    al()
    al_default()
    al_greedy()
    greedy_ranges()
    occupancy()
    an_scores()
    an_runtime()
    hardware()
    from batch_chart import plot
    plot()
    print('Verified the archived AJ, AK, AL, AN and AM records and regenerated their summaries.')
