"""One longer fixed-budget prompt. Check the logits of all 96 steps before timing."""
from pathlib import Path
from contextlib import ExitStack
from tempfile import TemporaryDirectory
import hashlib, itertools, subprocess, sys, csv
assert __debug__
names=sys.argv[1:]
assert len(names)==3 and len(set(names))==3
def digest(p):
    z=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): z.update(b)
    return z.hexdigest()
with TemporaryDirectory(dir=".") as scratch,ExitStack() as stack:
    tests={}
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('runner,round,prompt_ids,first_ms,decode_ms,total_ms,ids_sha256,logits_sha256'.split(','))
    for i,name in enumerate(names):
        fn=Path(scratch)/name
        p=stack.enter_context(subprocess.Popen(['./bin/long-'+name,str(fn)],text=True,stdin=subprocess.PIPE,stdout=subprocess.PIPE))
        tests[name]=p;stack.callback(p.stdin.close)
        assert p.stdout.readline().strip()=='ready',name
        assert fn.stat().st_size==96*151936*4
        d=digest(fn)
        print(name,d,file=sys.stderr,flush=True)
        if i==0:reference=d
        assert reference==d
    expected=None
    for k,perm in enumerate(itertools.permutations(names)):
        for name in perm:
            p=tests[name];print(k,file=p.stdin,flush=True)
            row=p.stdout.readline().split()
            assert len(row)==100
            ids=hashlib.sha256(' '.join(row[4:]).encode()).hexdigest()
            if expected is None: expected=ids
            assert ids==expected
            writer.writerow([name,k,*row[:4],ids,reference]);sys.stdout.flush()
    for p in tests.values():
        p.stdin.close();assert p.wait()==0
