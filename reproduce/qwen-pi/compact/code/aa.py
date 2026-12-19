"""Choose on validation, evaluate only the smallest-loss eligible model on test."""
import csv,hashlib,subprocess,re,sys
from pathlib import Path
from statistics import mean

def run(log,*cmd):
    print(log,flush=True)
    with open(log,'w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    return Path(log).read_text(errors='replace')

def ppl(name,split,windows=None):
    cmd=['lib/llama-perplexity','-m',name+'.gguf','-f',split+'.txt','-c','512','-b','512','-ub','512','-ngl','99','-t','4','--no-warmup']
    if windows:cmd+=['--chunks',str(windows)]
    log=run(name+'.'+split+'.log',*cmd)
    assert f'{windows or 583} chunks, n_ctx=512' in log
    return float(re.search(r'Final estimate: PPL = ([\d.]+)',log)[1])

def meta(name):
    with open(name+'.gguf','rb') as f:
        return Path(f.name).stat().st_size,hashlib.file_digest(f,'sha256').hexdigest()

def build(name,head,exclude,im='importance',score='estimated'):
    run(name+'.log','lib/llama-quantize','--imatrix',im+'.gguf','--target-size','349800000b',
        '--target-scoring',score,'--target-exclude',exclude,'--tensor-type','token_embd='+head,
        'original.gguf',name+'.gguf','Q4_K','6')
    size,digest=meta(name)
    return [name,head,size,ppl(name,'selection',24),digest]

base='q2_k,q3_k,q4_0,q4_1,q5_0,q5_1,iq1_s,iq1_m,iq2_xxs,iq2_xs,iq2_s,iq3_xxs,iq3_s,iq4_nl'
if __name__=='__main__':
    if sys.argv[1]=='select':
        with open('results/aa.csv','w') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['name','embedding','bytes','validation_ppl','sha256'])
            for item in [('aaK','q4_k',base+',iq4_xs'),('aaI','q4_k',base),('aaH','q5_k',base)]:
                row=build(*item)
                w.writerow(row);f.flush()
                print(row[:-1],flush=True)
    elif sys.argv[1]=='test':
        eligible=[r for r in csv.DictReader(open('results/aa.csv')) if int(r['bytes'])<350000000]
        row=min(eligible,key=lambda r:float(r['validation_ppl']))
        name=row['name']
        assert meta(name)==(int(row['bytes']),row['sha256'])
        print('Frozen',name,flush=True)
        loss=ppl(name,'wiki')
        with open('results/aa-mmlu.csv','w') as f,open('aa-mmlu.log','w') as log:
            subprocess.run(['./mmlu',name+'.gguf'],stdout=f,stderr=log,check=True)
        records=list(csv.DictReader(open('results/aa-mmlu.csv')))
        assert len(records)==1140
        with open('results/aa-test.csv','w') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['winner','bytes','test_ppl','mmlu_correct','questions','mean_choice_nll'])
            w.writerow([name,row['bytes'],loss,sum(int(r['correct']) for r in records),len(records),mean(float(r['nll']) for r in records)])
    else: raise SystemExit('aa.py select|test')
