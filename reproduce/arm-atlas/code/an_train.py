"""Train from scratch on pinned WikiText-2 raw. Only hashes and metrics leave the scratch directory."""
import csv, hashlib, math, sys, time, subprocess, os
from pathlib import Path
import pyarrow.parquet as pq
from an_model import *
assert __debug__
torch.set_num_threads(4)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
WIKI=Path("private/wiki")
MODELS=Path("private/models")
RAW=Path("raw")
for p in (WIKI,MODELS,RAW):p.mkdir(exist_ok=True,parents=True)
REV='b08601e04326c79dfdd32d625aee71d232d685c3'
HASHES={'train':'e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7',
        'validation':'204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c',
        'test':'5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'}
BATCH=16
STEPS=4096
def corpus(part):
    fn=WIKI/(part+'.parquet')
    if not fn.exists():
        url=f'https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REV}/wikitext-2-raw-v1/{part}-00000-of-00001.parquet'
        subprocess.run(['curl','-fsSL','--retry','2','-o',str(fn),url],check=True)
    assert hashlib.sha256(fn.read_bytes()).hexdigest()==HASHES[part]
    data='\n'.join(pq.read_table(fn,columns=['text'])['text'].to_pylist()).encode()
    return torch.from_numpy(np.frombuffer(data,dtype='u1').copy()).long()

@torch.no_grad()
def score(net,corpus):
    chunks=corpus.unfold(0,CTX+1,CTX)
    bits=hits=0
    for z in chunks.split(64):
        logits=net(z[:,:-1])
        target=z[:,1:]
        hits+=int((logits.argmax(-1)==target).sum())
        ce=F.cross_entropy(logits.flatten(0,1),target.flatten(),reduction='none')
        assert torch.isfinite(ce).all()
        bits+=ce.double().sum().item()/math.log(2)
    total=len(chunks)*CTX
    return dict(bytes_scored=total,bpb=bits/total,accuracy=hits/total,hits=hits)

def store(file,rows):
    tmp=file.with_suffix('.part')
    with tmp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
    os.replace(tmp,file)

def train(seed,mode,train_data,valid):
    name=f'{seed}-{mode}'
    result=RAW/('an-train-'+name+'.csv')
    final=MODELS/(name+'.atn')
    if result.exists():
        last=list(csv.DictReader(result.open()))[-1]
        assert int(last['step'])==STEPS and hashlib.sha256(final.read_bytes()).hexdigest()==last['sha256']
        print('already verified',name,flush=True)
        return
    torch.manual_seed(seed)
    net=Net(mode)
    gen=torch.Generator().manual_seed(seed+50000)
    starts=torch.randint(len(train_data)-CTX,(STEPS,BATCH),generator=gen)
    order=hashlib.sha256(starts.numpy().tobytes()).hexdigest()
    opt=torch.optim.AdamW(net.parameters(),lr=.003,betas=(.9,.98),weight_decay=.01,foreach=True)
    col=torch.arange(CTX+1)
    param_count=sum(p.numel() for p in net.parameters())
    records=[]
    begin=time.perf_counter();loss_sum=0.0
    for t in range(STEPS):
        rate=.003*min((t+1)/128,1)*(.1+.9*(1+math.cos(math.pi*t/STEPS))*.5)
        opt.param_groups[0]['lr']=rate
        z=train_data[starts[t,:,None]+col]
        opt.zero_grad(set_to_none=True)
        pred=net(z[:,:-1]);loss=F.cross_entropy(pred.flatten(0,1),z[:,1:].flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        loss_sum+=loss.item()
        if (t+1)%512==0:
            with torch.no_grad():
                bit=score(net,valid[:65537])['bpb']
            rec=dict(seed=seed,mode=mode,step=t+1,params=param_count,
                observations=(t+1)*BATCH*CTX,train_bpb=loss_sum/512/math.log(2),validation_bpb=bit,
                seconds=time.perf_counter()-begin,order_sha256=order,sha256='')
            records.append(rec);loss_sum=0.
            print(name,t+1,round(bit,5),'validation bits/byte',round(rec['seconds'],2),'s',flush=True)
    payload,_=encode(net)
    restored=unpack_model(payload)
    with torch.no_grad():
        assert torch.equal(net(valid[:CTX].reshape(1,-1)),restored(valid[:CTX].reshape(1,-1)))
        for original,decoded in zip(net.blocks,restored.blocks):
            for x,y in zip(original.matrices(),decoded.matrices()):assert torch.equal(x.weight(),y.weight())
    final.write_bytes(payload)
    records[-1]['sha256']=hashlib.sha256(payload).hexdigest()
    store(result,records)

def validate():
    torch.manual_seed(102)
    for mode in MODES:
        net=Net(mode)
        x=torch.randint(256,(2,CTX))
        y=x.clone();y[:,32:]=(y[:,32:]+1)%256
        pred=net(x)
        assert torch.equal(pred[:,:32],net(y)[:,:32]),'future byte affected prefix'
        F.cross_entropy(pred.flatten(0,1),y.flatten()).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        data,stat=encode(net)
        assert torch.equal(pred,unpack_model(data)(x))
        if mode.endswith('2'):assert stat['active']<=2*stat['tiles']
        print(mode,len(data),stat)
    print('causality, gradients, packing OK')

@torch.no_grad()
def evaluate():
    rows=[];hist=[]
    for seed in SEEDS:
        for mode in MODES:
            file=RAW/f'an-train-{seed}-{mode}.csv'
            entries=list(csv.DictReader(file.open()))
            assert len(entries)==8 and int(entries[-1]['step'])==STEPS
            assert entries[-1]['sha256']==hashlib.sha256((MODELS/f'{seed}-{mode}.atn').read_bytes()).hexdigest()
            hist.extend(entries)
    store(RAW/'an-training.csv',hist)
    test=corpus('test')
    # The first four test windows are also used for a small cross-host inference check.
    probes=test[:4*CTX].reshape(4,CTX)
    (MODELS/'inputs.bin').write_bytes(probes.byte().numpy().tobytes())
    for seed in SEEDS:
        for mode in MODES:
            name=f'{seed}-{mode}'
            data=(MODELS/(name+'.atn')).read_bytes()
            net=unpack_model(data)
            variants=[(mode,data)]
            if mode=='dense':
                for post in ('fp16','q8','thales8','even8'):
                    variants.append(('post_'+post,encode(net,post)[0]))
            for label,package in variants:
                m=unpack_model(package)
                info=score(m,test)
                rec=dict(seed=seed,mode=label,bytes=len(package),**info)
                rows.append(rec)
                if label==mode:
                    (MODELS/(name+'.logits')).write_bytes(floats(m(probes)))
                print(seed,label,len(package),round(rec['bpb'],5),round(rec['accuracy'],5),flush=True)
    store(RAW/'an-test.csv',rows)

if __name__=="__main__":
    if sys.argv[1]=='check':validate()
    elif sys.argv[1]=='train':
        training,valid=corpus('train'),corpus('validation')
        for i,seed in enumerate(SEEDS):
            choices=list(MODES[i:]+MODES[:i])
            for mode in choices:train(seed,mode,training,valid)
    elif sys.argv[1]=='score':evaluate()
    else:raise SystemExit('choose check, train or score')
