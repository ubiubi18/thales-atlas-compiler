"""Aggregate independent test records. No model or dataset downloads are needed."""
from collections import defaultdict, Counter
import csv, math, statistics as st, itertools, re, struct, zlib, sys
from pathlib import Path
root=Path.cwd()
r=root/'results'
def tab(name):
    with (r/(name+'.tsv')).open() as f:return list(csv.reader(f,delimiter='\t'))
def rows(table,key):
    return [x for x in table if x[0]==key]
def save(name,fields,table):
    with (r/(name+'.csv')).open('w',newline='') as f:
        out=csv.writer(f,lineterminator="\n");out.writerow(fields.split())
        for row in table:out.writerow([round(x,7) if isinstance(x,float) else x for x in row])
def med(t,i):return st.median(float(u[i]) for u in t)
def avg(t,i):return st.mean(float(u[i]) for u in t)
def quality():
    results=[];pred={};lengths={}
    for m in ['arm','mix','pure','auto']:
        with (r/('T-mmlu.csv' if m=='auto' else f'S-{m}.csv')).open() as f:tests=list(csv.DictReader(f))
        keys=[(x['subject'],int(x['index'])) for x in tests]
        assert len(set(keys))==len(tests)==1140 and set(Counter(i for i,_ in keys).values())=={20}
        assert len(set(i for i,_ in keys))==57
        pred[m]={k:int(x['correct']) for k,x in zip(keys,tests)}
        assert set(pred[m].values())=={0,1}
        lengths[m]=[(x['query_tokens'],x['prefix_tokens']) for x in tests]
        assert keys==list(pred['arm']) and lengths[m]==lengths['arm']
        hits=sum(pred[m].values())
        ppl=(r/('T-auto-ppl.txt' if m=='auto' else f'S-{m}-ppl.txt')).read_text()
        assert '583 chunks, n_ctx=512' in ppl
        perplexity=float(re.search(r'PPL = ([\d.]+)',ppl)[1])
        results.append([m,hits,1140,100*hits/1140,st.mean(float(x['nll']) for x in tests),perplexity,583*255])
    save('quality','model correct questions accuracy_percent choice_loss_nats perplexity scored_targets',results)
    comparisons=[]
    for a,b in [('auto','arm'),('auto','mix'),('mix','arm'),('mix','pure'),('arm','pure')]:
        differences=[pred[a][k]-pred[b][k] for k in pred[a]]
        gains=differences.count(1);losses=differences.count(-1);discordant=gains+losses
        p=min(1.,2*sum(math.comb(discordant,k) for k in range(min(gains,losses)+1))/(2**discordant))
        # Equal-weight subjects with independent samples inside each stratum.
        groups=defaultdict(list)
        for k,d in zip(pred[a],differences):groups[k[0]].append(d)
        se=math.sqrt(sum(st.variance(g)/len(g) for g in groups.values()))/len(groups)
        mean=st.mean(differences)
        comparisons.append([a,b,gains,losses,100*mean,100*(mean-1.96*se),100*(mean+1.96*se),p])
    save('paired','model control gained lost delta_pp approx_lower_pp approx_upper_pp mcnemar_exact_p',comparisons)
    print('S/T: 4560 aligned question records and four 583-window reports verified.')

def swaps():
    tests=[s.split('\t') for s in (root/'test.tsv').read_text().splitlines()]
    train=[s.split('\t') for s in (root/'train.tsv').read_text().splitlines()]
    assert len({x[1] for x in tests+train})==96
    overview=[];candidate={};moves={};overlap=[]
    for tag in ['base','O','P','Q-cartesian','Q-thales','Q-lens','Q-cart-lens']:
        file={'base':'O-mix','O':'O-single','Q-cart-lens':'Q-lens'}.get(tag,tag)
        lines=tab(file)
        pi=rows(lines,'test')
        mac=rows(tab(('O-base' if tag=='base' else tag)+'-mac'),'test')
        assert [x[2:5] for x in pi]==[x[2:5] for x in mac]==tests
        assert lines[-1][0]=='end'
        backing=sum(int(x[2]) for x in rows(lines,'layer'))
        count=0;initial=final=0
        if tag!='base':
            assert len(rows(lines,'checked'))==4 and all(x[2]=='151936' for x in rows(lines,'checked'))
            buf=(root/'adapters'/(tag+'.pte')).read_bytes()
            assert len(buf)==44 and buf[:4]==b'OPQ1' and zlib.crc32(buf[:40])==struct.unpack('<I',buf[40:])[0]
            log=tab(tag+'-train')
            candidate[tag]={(int(t[1]),int(t[2]),int(t[3])) for t in rows(log,'pair')}
            assert len(candidate[tag])==(24 if tag=='O' else 72)
            moves[tag]=set();first=[];last=[]
            for t in rows(log,'fit'):
                task,layer,a,b=map(int,t[1:5]);loc=16+2*(4*[27,26,24].index(layer)+task)
                assert bytes([a,b])==buf[loc:loc+2]
                if a<48:
                    assert (layer,a,b) in candidate[tag]
                    moves[tag].add((layer,task,a,b))
                assert float(t[6])<=float(t[5])+1e-6
                if layer==27:first.append(float(t[5]))
                if layer==(27 if tag=='O' else 24):last.append(float(t[6]))
            count=len(moves[tag]);initial=st.mean(first);final=st.mean(last)
            rss=int(rows(lines,'timed')[0][1])/1024
        else:rss=int(lines[-1][-1])/1024
        overview.append([tag,count,44 if tag!='base' else 0,backing,rss,initial or '',final or '',
                         sum(int(x[7]) for x in pi),sum(x[4]==x[6] for x in pi),avg(pi,8),
                         sum(int(x[7]) for x in mac),avg(mac,8),med(pi,10)])
    assert moves['O'].issubset(moves['P'])
    for a,b in [('Q-cart-lens','Q-lens'),('Q-thales','Q-cartesian')]:
        assert (root/'adapters'/(a+'.pte')).read_bytes()==(root/'adapters'/(b+'.pte')).read_bytes()
    assert len(candidate['Q-cart-lens']&candidate['Q-lens'])==71
    for a,b in itertools.combinations(['P','Q-cartesian','Q-thales','Q-lens','Q-cart-lens'],2):
        overlap.append([a,b,len(candidate[a]&candidate[b]),len(moves[a]&moves[b])])
    save('swaps','method swaps stored_bytes backing_bytes peak_MiB train_before train_after pi_correct_of_32 pi_digits_of_32 pi_nll mac_correct_of_32 mac_nll first_answer_ms',overview)
    save('overlap','method control common_candidates_of_72 common_selected_moves',overlap)
    print('O, P, Q: splits, manifests, physical-copy checks and all candidate counts verified.')

def kernel():
    t=tab('R-micro');v=rows(t,'verify')
    assert len(v)==8 and all(int(x[4])==0 for x in v) and t[-1]==['end']
    timings=[]
    for name in ['gate','head']:
        a,b=[[float(x[5]) for x in rows(t,'time') if x[1]==name and int(x[4])==m] for m in [0,1]]
        assert len(a)==len(b)==16
        timings.append([name,len(a),st.median(a),st.median(b),st.median(a)/st.median(b),sum(x>y for x,y in zip(a,b))])
    save('kernels','matrix trials stock_ms neon_ms speedup neon_wins',timings)
    rotation('R-rotation','mixed','speed')
    print('R: dot products, full-model logits, 18 completions and execution orders verified.')

def transfer():
    rotation('R-transfer','ArmNEON','transfer')
    print('Arm transfer: full-model logits, 18 completions and execution orders verified.')

def rotation(filename,middle,output):
    t=tab(filename)
    assert ['identical',str(32*151936)] in t and t[-1]==['end']
    names=['Arm',middle,'NEON']
    data=[x for x in t if x[0] in names]
    assert len(data)==18
    for i,seq in enumerate(itertools.permutations(names)):
        assert [x[0] for x in data[3*i:3*i+3]]==list(seq)
    for arm in [True,False]:
        assert len(set(x[-1] for x in data if x[0].startswith('Arm')==arm))==1
    assert all(x[3:5]==['13','24'] for x in data)
    speed=[]
    for name in names:
        a=rows(data,name);rates=[float(u[8]) for u in a]
        speed.append([name,len(a),med(a,8),min(rates),max(rates),med(a,9),med(a,5),
                      sum(float(x[8])>float(y[8]) for x,y in zip(a,rows(data,'Arm'))),
                      sum(float(x[8])>float(y[8]) for x,y in zip(a,rows(data,middle)))])
    save(output,'model trials decode_tps minimum maximum inclusive_tps first_ms wins_vs_arm wins_vs_'+middle,speed)
if __name__=='__main__':
    for job in sys.argv[1:] or ['quality']:
        {'quality':quality,'swaps':swaps,'kernel':kernel,'transfer':transfer}[job]()
