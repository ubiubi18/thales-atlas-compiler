"""Warm, interleaved, two-CPU-thread, single-stream inference on fixed Qwen3 weights."""
import csv, hashlib, itertools, os, platform, subprocess, sys
from pathlib import Path
from contextlib import ExitStack
from tempfile import TemporaryDirectory

assert __debug__
names=sys.argv[1:]
assert 1<=len(names)<=3 and names[0]=="stock" and len(set(names))==len(names)
def info():
    if platform.system()=="Darwin":return 0,0
    temp=int(Path('/sys/class/thermal/thermal_zone0/temp').read_text())
    free=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith("MemAvailable:")))
    if free<430000 or temp>=79000:raise RuntimeError('temperature or memory limit')
    return temp,free

def digest(data):
    return hashlib.sha256(data).hexdigest()

with TemporaryDirectory(dir=".") as scratch,ExitStack() as stack:
    tests={}
    gen={}
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('runner,round,prompt,tokens_in,first_ms,decode_ms,total_ms,rss_kib,temp_mC,free_kib,ids_sha256,logits_sha256'.split(','))
    for name in names:
        info()
        path=Path(scratch)/name
        p=stack.enter_context(subprocess.Popen(['./bin/'+name,str(path)],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE))
        tests[name]=p
        stack.callback(p.stdin.close)
        assert p.stdout.readline().strip()=='ready',name
        data=path.read_bytes()
        assert len(data)==32*151936*4
        if name=='stock': ref=data
        assert data==ref,'logits differ: '+name
        print(name,len(data)//4,digest(data),file=sys.stderr,flush=True)
    orders=list(itertools.permutations(names))
    for k in range(-1,6):
        for task in range(2):
            for name in orders[(k+task)%len(orders)]:
                p=tests[name]; info()
                run=2*(k+1)+task
                print(run,file=p.stdin,flush=True)
                row=p.stdout.readline().split()
                assert len(row)==30 and int(row[0])==run
                ids=digest(' '.join(row[6:]).encode())
                assert gen.setdefault(task,ids)==ids, 'completion changed'
                if k>=0:
                    writer.writerow([name,k,task,*row[1:6],*info(),ids,digest(ref)])
                    sys.stdout.flush()
    for p in tests.values():
        p.stdin.close()
        assert p.wait()==0
