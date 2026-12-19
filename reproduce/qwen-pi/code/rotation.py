"""Verify complete logits, then serialize all six orders for three warm runners."""
import argparse
import filecmp
import hashlib
import itertools
from contextlib import ExitStack
from pathlib import Path
import subprocess as sp
import tempfile

def available():
    return int(next(row.split()[1] for row in Path('/proc/meminfo').read_text().splitlines()
                    if row.startswith('MemAvailable:')))

def verify(specs):
    with tempfile.TemporaryDirectory(dir='.') as tmp:
        for model in sorted({m for m, _ in specs}):
            for exe in dict.fromkeys(['stock'] + [e for m,e in specs if m==model]):
                path = Path(tmp)/exe
                sp.run(['./'+exe,model+'.gguf',path],stdout=sp.DEVNULL,check=True)
                if path.stat().st_size != 32*151936*4 or not filecmp.cmp(Path(tmp)/'stock',path,shallow=False):
                    raise RuntimeError(f'{exe} disagrees with stock on {model}')
                with path.open('rb') as f:
                    print('verify',model,exe,32*151936,hashlib.file_digest(f,'sha256').hexdigest(),
                          sep='\t',flush=True)

def rotate(specs):
    if available()<1750000:
        raise RuntimeError('insufficient available memory')
    verify(specs)
    with ExitStack() as stack:
        jobs={}
        for model,exe in specs:
            proc=stack.enter_context(sp.Popen(['./'+exe,model+'.gguf'],text=True,
                     stdin=sp.PIPE,stdout=sp.PIPE))
            if proc.stdout.readline().strip()!='ready':
                raise RuntimeError(exe)
            jobs[model,exe]=proc
        outputs={}
        for r,seq in enumerate(itertools.permutations(jobs)):
            for model,exe in seq:
                if available()<440000:
                    raise RuntimeError('memory pressure')
                worker=jobs[model,exe]
                worker.stdin.write(str(r)+'\n')
                worker.stdin.flush()
                row=worker.stdout.readline().rstrip('\n').split('\t')
                if row[:4]!=['gen',str(r),'13','24'] or len(row)!=11:
                    raise RuntimeError('incomplete generation')
                digest=hashlib.sha256(row[-1].encode()).hexdigest()
                if outputs.setdefault(model,digest)!=digest:
                    raise RuntimeError('generation changed')
                temp=Path('/sys/class/thermal/thermal_zone0/temp').read_text().strip()
                print('trial',model,exe,*row[1:-1],digest,temp,available(),sep='\t',flush=True)
        for proc in jobs.values():
            proc.stdin.close()
            if proc.wait()!=0:
                raise RuntimeError('shutdown error')
    print('end',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('specs',metavar='MODEL/EXE',nargs=3)
    specs=[tuple(s.split('/')) for s in parser.parse_args().specs]
    if len(set(specs))!=3 or any(len(s)!=2 for s in specs):
        parser.error('specify three distinct model/executable pairs')
    rotate(specs)
