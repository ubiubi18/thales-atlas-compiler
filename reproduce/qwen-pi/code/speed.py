"""Rotate three warm jobs. The optional second pass also optimizes Arm."""
import filecmp,itertools,subprocess,tempfile,time,sys
from pathlib import Path
from contextlib import ExitStack

def avail():
    return int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))
def run():
    transfer=sys.argv[1:]==['--transfer']
    if not transfer and len(sys.argv)>1:raise SystemExit('speed.py [--transfer]')
    source='arm.gguf' if transfer else 'mix.gguf'
    host='results/R-transfer-host.tsv' if transfer else 'results/R-host.tsv'
    middle=('ArmNEON','neon','arm') if transfer else ('mixed','stock','mix')
    if avail()<1750000:raise RuntimeError('insufficient available memory')
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        paths=[]
        for exe in ['stock','neon']:
            dest=Path(tmp)/exe
            subprocess.run(['./'+exe,source,str(dest)],check=True)
            if dest.stat().st_size!=32*151936*4:raise RuntimeError('incomplete file')
            paths.append(dest)
        if not filecmp.cmp(*paths,shallow=False):raise RuntimeError('logits disagree')
        print('identical',32*151936,sep='\t',flush=True)
    with ExitStack() as stack:
        jobs={}
        for name,exe,model in [('Arm','stock','arm'),middle,('NEON','neon','mix')]:
            p=stack.enter_context(subprocess.Popen(['./'+exe,model+'.gguf'],text=True,
                                                   stdin=subprocess.PIPE,stdout=subprocess.PIPE))
            if p.stdout.readline().strip()!='ready':raise RuntimeError(name)
            jobs[name]=p
        outputs={}
        for r,seq in enumerate(itertools.permutations(jobs)):
            for name in seq:
                if avail()<440000:raise RuntimeError('memory pressure')
                worker=jobs[name]
                worker.stdin.write(str(r)+'\n');worker.stdin.flush()
                line=worker.stdout.readline().rstrip('\n')
                if not line.startswith(f'gen\t{r}\t13\t24\t'):raise RuntimeError(line)
                text=line.split('\t')[-1]
                target='Arm' if name.startswith('Arm') else 'mixed'
                if outputs.setdefault(target,text)!=text:raise RuntimeError('generated text drift')
                print(name,line,sep='\t',flush=True)
                with open(host,'a') as log:
                    print(r,name,time.time(),avail(),Path('/sys/class/thermal/thermal_zone0/temp').read_text().strip(),
                          Path('/proc/pressure/cpu').read_text().splitlines()[0],sep='\t',file=log)
        for p in jobs.values():
            p.stdin.close()
            if p.wait()!=0:raise RuntimeError('shutdown error')
    print('end',flush=True)
if __name__=='__main__':run()
